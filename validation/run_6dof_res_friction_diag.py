"""Diagnostic: why does Residual not fix friction in 6D_friction?  (UNTESTED by the assistant on your machine)
Run:  python run_6dof_res_friction_diag.py        (needs rnea_6dof.py + run_6dof_experiments.py in same folder)
Output: sweeps/res_friction_diag.csv (training curve) and sweeps/res_friction_summary.csv (one row per variant x seed).
Variant 'orig' reproduces the original Res run exactly (same data, same init via dummy nets, 2500 steps, constant lr 3e-3).
Variants 'long' and 'long_zeroinit' test 'undertrained' vs 'cannot represent it'."""
import os, math, time
import numpy as np, pandas as pd, torch
from rnea_6dof import DifferentiableRNEA6DOF
from run_6dof_experiments import (make_plant_for_scenario, generate_dataset, DynamicsMLP, NOMINAL_MASSES)

SCEN, N, SEEDS = "6D_friction", 100, [0, 1, 2, 3, 4]
VARIANTS = {            # name: (steps, cosine_lr, zero_init_last_layer)
    "orig":          (2500,  False, False),
    "long":          (10000, True,  False),
    "long_zeroinit": (10000, True,  True),
}
dtype = torch.float32
rmse = lambda a, b: float(torch.sqrt(torch.mean((a - b) ** 2)))
os.makedirs("sweeps", exist_ok=True)
curve_rows, summ_rows = [], []

for seed in SEEDS:
    true_plant = make_plant_for_scenario(SCEN, dtype=dtype)
    nom_plant = DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, dtype=dtype)
    q_tr, qd_tr, qdd_tr, tau_tr = generate_dataset(true_plant, N, seed=seed, ood=False)
    q_id, qd_id, qdd_id, tau_id = generate_dataset(true_plant, 500, seed=seed + 101, ood=False)
    q_oo, qd_oo, qdd_oo, tau_oo = generate_dataset(true_plant, 500, seed=seed + 202, ood=True)
    with torch.no_grad():
        nom_tr, nom_id, nom_oo = nom_plant(q_tr, qd_tr, qdd_tr), nom_plant(q_id, qd_id, qdd_id), nom_plant(q_oo, qd_oo, qdd_oo)
    tau_scale = tau_tr.std(dim=0, keepdim=True).clamp_min(0.5)
    phys = dict(phys_train=rmse(nom_tr, tau_tr), phys_id=rmse(nom_id, tau_id), phys_ood=rmse(nom_oo, tau_oo))

    for vname, (steps, cosine, zinit) in VARIANTS.items():
        torch.manual_seed(seed)
        DynamicsMLP(128, 3); DynamicsMLP(128, 3)      # consume RNG like the original NN and PINN nets -> same Res init as original sweep
        net = DynamicsMLP(128, 3).to(dtype)
        if zinit:
            torch.nn.init.zeros_(net.net[-1].weight); torch.nn.init.zeros_(net.net[-1].bias)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5) if cosine else None
        ckpts = {0, 100, 500, 1000, 2500, 5000, 10000, steps - 1}
        t0 = time.time()
        for it in range(steps):
            opt.zero_grad()
            pred = nom_tr + net(q_tr, qd_tr, qdd_tr)
            loss = torch.mean(((pred - tau_tr) / tau_scale) ** 2)
            if it in ckpts:
                curve_rows.append(dict(seed=seed, variant=vname, step=it, train_loss_norm=float(loss), train_rmse_Nm=rmse(pred.detach(), tau_tr)))
            loss.backward(); opt.step()
            if sched: sched.step()
        with torch.no_grad():
            f = lambda q, qd, qdd, nom: nom + net(q, qd, qdd)
            r = dict(seed=seed, variant=vname, steps=steps, **phys,
                     res_train=rmse(f(q_tr, qd_tr, qdd_tr, nom_tr), tau_tr),
                     res_id=rmse(f(q_id, qd_id, qdd_id, nom_id), tau_id),
                     res_ood=rmse(f(q_oo, qd_oo, qdd_oo, nom_oo), tau_oo), secs=time.time() - t0)
        summ_rows.append(r)
        print(f"seed {seed} {vname:14s} train {r['phys_train']:.3f}->{r['res_train']:.3f} | id {r['phys_id']:.3f}->{r['res_id']:.3f} | ood {r['phys_ood']:.3f}->{r['res_ood']:.3f} | {r['secs']:.0f}s", flush=True)

pd.DataFrame(curve_rows).to_csv("sweeps/res_friction_diag.csv", index=False)
S = pd.DataFrame(summ_rows); S.to_csv("sweeps/res_friction_summary.csv", index=False)
print("\nMEDIANS over seeds (N m RMSE):")
print(S.groupby("variant")[["phys_train", "res_train", "phys_id", "res_id", "phys_ood", "res_ood"]].median().round(3).to_string())
