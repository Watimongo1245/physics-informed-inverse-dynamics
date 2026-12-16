import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from rnea_6dof import DifferentiableRNEA6DOF, run_phase1_validation

NOMINAL_MASSES = [3.7, 8.393, 2.275, 1.219, 1.219, 0.1879]


def make_plant_for_scenario(scenario: str, dtype=torch.float32) -> DifferentiableRNEA6DOF:
    """
    Construct ground-truth 6-DOF plant for Thesis Mismatch Scenarios 6D_*:
      - 6D_nominal   : Exact nominal masses, zero unmodeled friction
      - 6D_friction  : Nominal masses + unmodeled viscous & Coulomb joint friction
      - 6D_mass+20   : +20% link mass shift (parametric OOD mismatch)
      - 6D_mass+friction: +20% link mass shift + unmodeled joint friction
    """
    bv = [1.8, 2.2, 1.5, 0.8, 0.6, 0.3]
    fc = [1.2, 1.5, 1.0, 0.5, 0.4, 0.2]
    masses_20 = [m * 1.20 for m in NOMINAL_MASSES]

    if scenario == "6D_nominal":
        return DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, dtype=dtype)
    elif scenario == "6D_friction":
        return DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, viscous_friction=bv, coulomb_friction=fc, dtype=dtype)
    elif scenario == "6D_mass+20":
        return DifferentiableRNEA6DOF(masses=masses_20, dtype=dtype)
    elif scenario == "6D_mass+friction":
        return DifferentiableRNEA6DOF(masses=masses_20, viscous_friction=bv, coulomb_friction=fc, dtype=dtype)
    raise ValueError(f"Unknown scenario: {scenario}")


def reference_trajectory(t: torch.Tensor, seed: int, ood: bool = False):
    """Smooth multi-sine reference trajectory (q_d, qd_d, qdd_d) for training, OOD, and closed-loop tracking."""
    g = torch.Generator().manual_seed(seed)
    amp_scale = 1.45 if ood else 0.85
    freq_scale = 1.60 if ood else 1.00

    q_list, qd_list, qdd_list = [], [], []
    for j in range(6):
        q_j = torch.zeros_like(t)
        qd_j = torch.zeros_like(t)
        qdd_j = torch.zeros_like(t)
        for k in range(1, 4):
            w = (0.45 * k + 0.12 * j) * freq_scale
            A = (0.35 / k) * amp_scale
            phi = float(torch.rand(1, generator=g).item()) * 2.0 * math.pi
            q_j = q_j + A * torch.sin(w * t + phi)
            qd_j = qd_j + A * w * torch.cos(w * t + phi)
            qdd_j = qdd_j - A * (w ** 2) * torch.sin(w * t + phi)
        q_list.append(q_j)
        qd_list.append(qd_j)
        qdd_list.append(qdd_j)

    return torch.stack(q_list, dim=-1), torch.stack(qd_list, dim=-1), torch.stack(qdd_list, dim=-1)


def generate_dataset(plant: DifferentiableRNEA6DOF, n_samples: int, seed: int, ood: bool = False):
    t = torch.linspace(0.0, 10.0, n_samples, dtype=plant.dtype)
    q, qd, qdd = reference_trajectory(t, seed=seed, ood=ood)
    with torch.no_grad():
        tau = plant(q, qd, qdd)
    return q, qd, qdd, tau


def sample_collocation_points(n_col: int, seed: int, dtype=torch.float32):
    """Interior state-space collocation points (N_col = 2,000 default) for PINN physics loss."""
    g = torch.Generator().manual_seed(seed + 10_000)
    q_col = (torch.rand((n_col, 6), generator=g, dtype=dtype) * 2.0 - 1.0) * 1.6
    qd_col = (torch.rand((n_col, 6), generator=g, dtype=dtype) * 2.0 - 1.0) * 1.8
    qdd_col = (torch.rand((n_col, 6), generator=g, dtype=dtype) * 2.0 - 1.0) * 2.5
    return q_col, qd_col, qdd_col


class DynamicsMLP(nn.Module):
    """6-DOF Inverse Dynamics MLP with trigonometric encoding [sin(q), cos(q), qd, qdd] -> tau."""

    def __init__(self, hidden_dim: int = 128, depth: int = 3):
        super().__init__()
        layers = [nn.Linear(24, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 6))
        self.net = nn.Sequential(*layers)

    def forward(self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor) -> torch.Tensor:
        x = torch.cat([torch.sin(q), torch.cos(q), qd, qdd], dim=-1)
        return self.net(x)


@torch.no_grad()
def evaluate_closed_loop_rk4(
    true_plant: DifferentiableRNEA6DOF,
    inv_dyn_fn,
    seed: int,
    duration_s: float = 2.0,
    dt: float = 0.001,
    kp: float = 40.0,
    kd: float = 12.0,
) -> float:
    """
    Closed-loop Computed-Torque / Feedforward-PD tracking simulation via RK4 (dt = 1 ms):
      tau_cmd = inv_dyn_fn(q_d, qd_d, qdd_v) where qdd_v = qdd_d + Kp*(q_d - q) + Kd*(qd_d - qd)
    Returns joint position tracking RMSE (rad).
    """
    n_steps = int(duration_s / dt)
    t_grid = torch.linspace(0.0, duration_s, n_steps + 1, dtype=true_plant.dtype)
    q_ref, qd_ref, qdd_ref = reference_trajectory(t_grid, seed=seed + 303, ood=True)

    q = q_ref[0:1].clone()
    qd = qd_ref[0:1].clone()
    sq_err = 0.0

    for k in range(n_steps):
        e = q_ref[k:k + 1] - q
        ed = qd_ref[k:k + 1] - qd
        qdd_v = qdd_ref[k:k + 1] + kp * e + kd * ed
        tau_cmd = inv_dyn_fn(q, qd, qdd_v)
        q, qd = true_plant.rk4_step(q, qd, tau_cmd, dt=dt)
        sq_err += float(torch.mean((q_ref[k + 1:k + 2] - q) ** 2).item())

    return math.sqrt(sq_err / n_steps)


def run_single_experiment(
    scenario: str,
    n_train: int,
    seed: int,
    n_col: int = 2000,
    steps: int = 2500,
    lam_pinn: float = 0.25,
    run_closed_loop: bool = True,
):
    dtype = torch.float32
    torch.manual_seed(seed)

    true_plant = make_plant_for_scenario(scenario, dtype=dtype)
    nom_plant = DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, dtype=dtype)

    q_tr, qd_tr, qdd_tr, tau_tr = generate_dataset(true_plant, n_train, seed=seed, ood=False)
    q_id, qd_id, qdd_id, tau_id = generate_dataset(true_plant, 500, seed=seed + 101, ood=False)
    q_ood, qd_ood, qdd_ood, tau_ood = generate_dataset(true_plant, 500, seed=seed + 202, ood=True)
    q_col, qd_col, qdd_col = sample_collocation_points(n_col, seed=seed, dtype=dtype)

    with torch.no_grad():
        tau_nom_tr = nom_plant(q_tr, qd_tr, qdd_tr)
        tau_nom_id = nom_plant(q_id, qd_id, qdd_id)
        tau_nom_ood = nom_plant(q_ood, qd_ood, qdd_ood)
        tau_nom_col = nom_plant(q_col, qd_col, qdd_col)

    # Normalize per-joint loss so wrist joints (~0.5 Nm) get equal weight to base joints (~30 Nm)
    tau_scale = tau_tr.std(dim=0, keepdim=True).clamp_min(0.5)

    def rmse(pred, target):
        return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())

    models = {}

    # 1. Physics-only
    models["Physics-only"] = lambda q, qd, qdd: nom_plant(q, qd, qdd)

    # 2. Pure Data-Driven MLP (NN)
    nn_m = DynamicsMLP(128, 3).to(dtype)
    opt_nn = torch.optim.Adam(nn_m.parameters(), lr=3e-3)
    for _ in range(steps):
        opt_nn.zero_grad()
        loss = torch.mean(((nn_m(q_tr, qd_tr, qdd_tr) - tau_tr) / tau_scale) ** 2)
        loss.backward()
        opt_nn.step()
    models["NN"] = lambda q, qd, qdd: nn_m(q, qd, qdd)

    # 3. Raissi-style PINN (Data Loss + lambda * Physics Regularization)
    pinn_m = DynamicsMLP(128, 3).to(dtype)
    opt_pinn = torch.optim.Adam(pinn_m.parameters(), lr=3e-3)
    for _ in range(steps):
        opt_pinn.zero_grad()
        l_data = torch.mean(((pinn_m(q_tr, qd_tr, qdd_tr) - tau_tr) / tau_scale) ** 2)
        l_phys = torch.mean(((pinn_m(q_col, qd_col, qdd_col) - tau_nom_col) / tau_scale) ** 2)
        (l_data + lam_pinn * l_phys).backward()
        opt_pinn.step()
    models["PINN"] = lambda q, qd, qdd: pinn_m(q, qd, qdd)

    # 4. Physics-Guided Residual Network (Res: tau_hat = tau_nom + delta_tau_NN)
    res_m = DynamicsMLP(128, 3).to(dtype)
    opt_res = torch.optim.Adam(res_m.parameters(), lr=3e-3)
    for _ in range(steps):
        opt_res.zero_grad()
        pred = tau_nom_tr + res_m(q_tr, qd_tr, qdd_tr)
        loss = torch.mean(((pred - tau_tr) / tau_scale) ** 2)
        loss.backward()
        opt_res.step()
    models["Res"] = lambda q, qd, qdd: nom_plant(q, qd, qdd) + res_m(q, qd, qdd)

    # 5. Differentiable System Identification (Diff-SysID via L-BFGS on RNEA)
    sysid_m = DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, learnable_params=True, dtype=dtype)
    lbfgs = torch.optim.LBFGS(sysid_m.parameters(), lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = torch.mean(((sysid_m(q_tr, qd_tr, qdd_tr) - tau_tr) / tau_scale) ** 2)
        loss.backward()
        return loss

    lbfgs.step(closure)
    models["Diff-SysID"] = lambda q, qd, qdd: sysid_m(q, qd, qdd)

    rows = []
    with torch.no_grad():
        for name, fn in models.items():
            train_rmse = rmse(fn(q_tr, qd_tr, qdd_tr), tau_tr)
            id_rmse = rmse(fn(q_id, qd_id, qdd_id), tau_id)
            ood_rmse = rmse(fn(q_ood, qd_ood, qdd_ood), tau_ood)
            cl_rmse = (
                evaluate_closed_loop_rk4(true_plant, fn, seed=seed, duration_s=2.0, dt=0.001)
                if run_closed_loop
                else float("nan")
            )
            rows.append({
                "scenario": scenario,
                "N": n_train,
                "seed": seed,
                "model": name,
                "train_rmse_Nm": train_rmse,
                "id_rmse_Nm": id_rmse,
                "ood_rmse_Nm": ood_rmse,
                "closed_loop_pos_rmse_rad": cl_rmse,
            })
    return rows


if __name__ == "__main__":
    # 1. Verify 6-DOF physics engine first
    run_phase1_validation()

    # 2. Configure sweep (matches your 2R protocol: 5 seeds, N in [50..1000], S0-S3)
    scenarios = ["6D_nominal", "6D_friction", "6D_mass+20", "6D_mass+friction"]
    sample_sizes = [100, 500]      # expand to [50, 100, 200, 500, 1000] for full sweep
    seeds = [0, 1, 2, 3, 4]        # 5 seeds matching sweep_results_merged.csv

    all_rows = []
    t_start = time.perf_counter()
    for sc in scenarios:
        for N in sample_sizes:
            for sd in seeds:
                t0 = time.perf_counter()
                rows = run_single_experiment(
                    scenario=sc,
                    n_train=N,
                    seed=sd,
                    n_col=2000,
                    steps=2500,
                    lam_pinn=0.25,
                    run_closed_loop=True,
                )
                all_rows.extend(rows)
                print(f"Done: {sc:13s} | N={N:4d} | seed={sd} | {time.perf_counter() - t0:.1f}s")

    df = pd.DataFrame(all_rows)
    os.makedirs("sweeps", exist_ok=True)
    out_path = os.path.join("sweeps", "sweep_6dof_results_v2.csv")
    df.to_csv(out_path, index=False)

    print(f"\nSaved {len(df)} rows to {out_path} in {time.perf_counter() - t_start:.1f}s")
    summary = (
        df.groupby(["scenario", "N", "model"])[["train_rmse_Nm", "id_rmse_Nm", "ood_rmse_Nm", "closed_loop_pos_rmse_rad"]]
        .agg(["mean", "std"])
        .round(4)
    )
    print(summary)