"""Classical baseline: least-squares system identification (needs sweep_run.py in the same folder).
Run:  python sweep_sysid.py        -> writes sweep_sysid.csv and sysid_params.csv (resumable)
Uses the SAME data, noise and test sets as the main sweep (paired by seed)."""
import os, sys
from sweep_run import *

OUT, OUT_P = "sweep_sysid.csv", "sysid_params.csv"
G = P2R['g']

def regressor(th, w, a, friction):
    """Y(th,w,a) of shape (B,2,P) so that tau = Y @ params.
    Base parameters: P1=m1L1^2+m2L1^2+m2L2^2, P2=m2L1L2, P3=m2L2^2, P4=(m1+m2)L1 g, P5=m2L2 g
    (+ [coul1, visc1, coul2, visc2] if friction=True)."""
    c1, c2, s2 = torch.cos(th[:,0]), torch.cos(th[:,1]), torch.sin(th[:,1])
    c12 = torch.cos(th[:,0] + th[:,1]); z = torch.zeros_like(c1)
    r1 = [a[:,0], 2*c2*a[:,0] + c2*a[:,1] - s2*(2*w[:,0]*w[:,1] + w[:,1]**2), a[:,1], c1, c12]
    r2 = [z,      c2*a[:,0] + s2*w[:,0]**2,                                   a[:,0] + a[:,1], z, c12]
    if friction:
        t = torch.tanh(w/0.05)
        r1 += [t[:,0], w[:,0], z, z]
        r2 += [z, z, t[:,1], w[:,1]]
    return torch.stack([torch.stack(r1, -1), torch.stack(r2, -1)], 1)

def true_params(p, coul=0.0):
    P = [p['m1']*p['L1']**2 + p['m2']*p['L1']**2 + p['m2']*p['L2']**2, p['m2']*p['L1']*p['L2'],
         p['m2']*p['L2']**2, (p['m1'] + p['m2'])*p['L1']*p['g'], p['m2']*p['L2']*p['g']]
    return torch.tensor(P + [coul, 0.0, coul, 0.0])

def unit_test():
    """Regressor must reproduce tau_phys_t exactly. Do not skip this."""
    rng = np.random.default_rng(1); th, w, a = sample_states(500, rng)
    for coul in (0.0, 2.0):
        Y = regressor(th, w, a, True)
        pred = (Y @ true_params(P2R, coul).reshape(-1, 1)).squeeze(-1)
        err = (pred - tau_phys_t(th, w, a, P2R, 0.0, coul)).abs().max().item()
        print(f"unit test (coul={coul}): max |Y@P - tau_phys| = {err:.2e}"); assert err < 1e-9

def fit_sysid(N, sc, seed, friction, tau_noise=0.1):
    set_seed(seed); rng = np.random.default_rng(seed)
    th, w, a = sample_states(N, rng)                                   # identical to fit() in sweep_run
    tau = tau_phys_t(th, w, a, sc['p_true'], 0.0, sc['coul']) + tau_noise*torch.randn(N, 2)
    Y = regressor(th, w, a, friction)
    sol = np.linalg.lstsq(Y.reshape(2*N, -1).numpy(), tau.reshape(2*N).numpy(), rcond=None)[0]
    pi = torch.tensor(sol).reshape(-1, 1)
    pred = lambda th, w, a: (regressor(th, w, a, friction) @ pi).squeeze(-1)
    fit_mse = float(((Y @ pi).squeeze(-1) - tau).pow(2).mean())
    return pred, fit_mse, sol

def done_s():
    if not os.path.exists(OUT): return set()
    d = pd.read_csv(OUT); return set(zip(d.scenario, d.kind, d.N, d.seed))

def append_to(path, fields, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        if new: wr.writeheader()
        wr.writerow(row)

if __name__ == "__main__":
    unit_test()
    done = done_s(); sets_cache = {s: make_sets(sc) for s, sc in SCEN.items()}; t0 = time.time()
    pfields = ["scenario", "kind", "N", "seed"] + [f"p{i}" for i in range(9)]
    for seed in range(5):
        for s, sc in SCEN.items():
            for N in (50, 200, 1000):
                for kind, fr in [("sysid5", False), ("sysid5f", True)]:
                    if (s, kind, N, seed) in done: continue
                    t1 = time.time(); pred, mse, sol = fit_sysid(N, sc, seed, fr)
                    row = dict(scenario=s, kind=kind, lam=0.0, N=N, seed=seed, loss_data=mse, loss_phys=np.nan,
                               **evaluate(pred, sc, sets_cache[s])); row['secs'] = time.time() - t1
                    append_to(OUT, FIELDS, row)
                    append_to(OUT_P, pfields, dict(scenario=s, kind=kind, N=N, seed=seed,
                              **{f"p{i}": (sol[i] if i < len(sol) else np.nan) for i in range(9)}))
                    print(f"seed {seed} | {s} | N={N} | {kind} | traj={row['traj']:.3f} ood={row['ood']:.3f} "
                          f"cl_low={row['cl_low']:.4f} | {(time.time()-t0)/60:.1f} min", flush=True)
    print("DONE")
