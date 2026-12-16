"""6-DOF sweep with iid-uniform training states + label noise (mirrors the 2R protocol). UNTESTED by the assistant.
Run:  python run_6dof_iid.py        (needs rnea_6dof.py + run_6dof_experiments.py in the same folder)
Resumable: appends one row per finished fit to sweeps/sweep_6dof_iid.csv. No closed loop (saves hours)."""
import os, time
import numpy as np, pandas as pd, torch
from rnea_6dof import DifferentiableRNEA6DOF
from run_6dof_experiments import (make_plant_for_scenario, generate_dataset, sample_collocation_points,
                                  DynamicsMLP, NOMINAL_MASSES)

SCENS, NS, SEEDS = ["6D_friction", "6D_mass+20"], [200, 1000], [0, 1, 2, 3, 4]
LAMS, STEPS, NOISE, dtype = [0.01, 0.1, 1.0], 2500, 0.1, torch.float32
OUT = "sweeps/sweep_6dof_iid.csv"
rmse = lambda a, b: float(torch.sqrt(torch.mean((a - b) ** 2)))

def iid_states(n, seed):   # same ranges as the PINN collocation box (q +-1.6, qd +-1.8, qdd +-2.5)
    g = torch.Generator().manual_seed(seed + 5000)
    r = lambda s: (torch.rand((n, 6), generator=g, dtype=dtype) * 2 - 1) * s
    return r(1.6), r(1.8), r(2.5)

def fit_net(kind, lam, q, qd, qdd, tau, nom, scale, qc, qdc, qddc, nomc):
    net = DynamicsMLP(128, 3).to(dtype); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-5)
    for _ in range(STEPS):
        opt.zero_grad()
        if kind == "res": loss = torch.mean(((nom + net(q, qd, qdd) - tau) / scale) ** 2)
        else:
            loss = torch.mean(((net(q, qd, qdd) - tau) / scale) ** 2)
            if kind == "pinn": loss = loss + lam * torch.mean(((net(qc, qdc, qddc) - nomc) / scale) ** 2)
        loss.backward(); opt.step(); sched.step()
    return net

done = set(zip(*[pd.read_csv(OUT)[c] for c in ("scenario", "N", "seed", "model")])) if os.path.exists(OUT) else set()
os.makedirs("sweeps", exist_ok=True); t0 = time.time()
for sc in SCENS:
    for N in NS:
        for seed in SEEDS:
            tp = make_plant_for_scenario(sc, dtype); nom = DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, dtype=dtype)
            torch.manual_seed(seed)
            q, qd, qdd = iid_states(N, seed)
            with torch.no_grad(): tau = tp(q, qd, qdd)
            g = torch.Generator().manual_seed(seed + 1)
            tau = tau + NOISE * torch.randn(tau.shape, generator=g, dtype=dtype)
            qc, qdc, qddc = sample_collocation_points(2000, seed, dtype)
            with torch.no_grad(): nom_tr, nomc = nom(q, qd, qdd), nom(qc, qdc, qddc)
            scale = tau.std(dim=0, keepdim=True).clamp_min(0.5)
            tests = {"id": generate_dataset(tp, 500, seed + 101, False), "ood": generate_dataset(tp, 500, seed + 202, True)}
            qi, qdi, qddi = iid_states(1000, seed + 999)
            with torch.no_grad(): tests["iid"] = (qi, qdi, qddi, tp(qi, qdi, qddi))
            models = {"Physics-only": lambda a, b, c: nom(a, b, c)}
            specs = [("NN", "nn", 0.0), ("Res", "res", 0.0)] + [(f"PINN_lam{l}", "pinn", l) for l in LAMS]
            for name, kind, lam in specs:
                if (sc, N, seed, name) in done: continue
                torch.manual_seed(seed); net = fit_net(kind, lam, q, qd, qdd, tau, nom_tr, scale, qc, qdc, qddc, nomc)
                models[name] = (lambda n: (lambda a, b, c: nom(a, b, c) + n(a, b, c)))(net) if kind == "res" else (lambda n: (lambda a, b, c: n(a, b, c)))(net)
            if ("Diff-SysID" not in [m for m in models]) and (sc, N, seed, "Diff-SysID") not in done:
                sm = DifferentiableRNEA6DOF(masses=NOMINAL_MASSES, learnable_params=True, dtype=dtype)
                opt = torch.optim.LBFGS(sm.parameters(), lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
                def clo():
                    opt.zero_grad(); l = torch.mean(((sm(q, qd, qdd) - tau) / scale) ** 2); l.backward(); return l
                opt.step(clo); opt.step(clo); models["Diff-SysID"] = lambda a, b, c: sm(a, b, c)
            rows = []
            with torch.no_grad():
                for name, fn in models.items():
                    if (sc, N, seed, name) in done: continue
                    rows.append(dict(scenario=sc, N=N, seed=seed, model=name, train_rmse=rmse(fn(q, qd, qdd), tau),
                                     **{f"{k}_rmse": rmse(fn(*v[:3]), v[3]) for k, v in tests.items()}))
            if rows:
                pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{sc} N={N} seed={seed} done | {(time.time()-t0)/60:.1f} min", flush=True)
