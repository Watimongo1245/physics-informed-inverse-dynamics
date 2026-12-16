"""Standalone sweep runner. Usage (Anaconda Prompt, env active):
    python sweep_run.py 3          # seed 3 -> sweep_seed3.csv
    python sweep_run.py 4          # seed 4 -> sweep_seed4.csv
Optional: set NT=2 to limit torch threads (set NT=2  on Windows cmd)."""
import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # avoids the Windows OpenMP crash (libiomp5md.dll)
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("NT", "4"))
import time, csv
import numpy as np
import pandas as pd
import torch, torch.nn as nn
torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("NT", "4")))

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
RESULTS = f"sweep_seed{SEED}.csv"

def set_seed(s): np.random.seed(s); torch.manual_seed(s)

# ---------------- plant (numpy) ----------------
P2R = dict(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)

def M_mat(th, p):
    c2 = np.cos(th[1])
    m11 = p['m1']*p['L1']**2 + p['m2']*(p['L1']**2 + 2*p['L1']*p['L2']*c2 + p['L2']**2)
    m12 = p['m2']*(p['L1']*p['L2']*c2 + p['L2']**2)
    m22 = p['m2']*p['L2']**2
    return np.array([[m11, m12], [m12, m22]])

def c_vec(th, w, p):
    s2 = np.sin(th[1]); k = p['m2']*p['L1']*p['L2']*s2
    return np.array([-k*(2*w[0]*w[1] + w[1]**2), k*w[0]**2])

def g_vec(th, p):
    g, m1, m2, L1, L2 = p['g'], p['m1'], p['m2'], p['L1'], p['L2']
    g1 = (m1 + m2)*L1*g*np.cos(th[0]) + m2*g*L2*np.cos(th[0] + th[1])
    g2 = m2*g*L2*np.cos(th[0] + th[1])
    return np.array([g1, g2])

def friction(w, visc=0.0, coul=0.0):
    return visc*w + coul*np.tanh(w/0.05)

def inv_dyn(th, w, a, p, visc=0.0, coul=0.0):
    return M_mat(th, p)@a + c_vec(th, w, p) + g_vec(th, p) + friction(w, visc, coul)

def fwd_dyn(th, w, tau, p, visc=0.0, coul=0.0):
    rhs = tau - c_vec(th, w, p) - g_vec(th, p) - friction(w, visc, coul)
    return np.linalg.solve(M_mat(th, p), rhs)

def rk4_step(x, tau, dt, p, visc=0.0, coul=0.0):
    def f(x):
        return np.r_[x[2:], fwd_dyn(x[:2], x[2:], tau, p, visc, coul)]
    k1 = f(x); k2 = f(x + dt/2*k1); k3 = f(x + dt/2*k2); k4 = f(x + dt*k3)
    return x + dt/6*(k1 + 2*k2 + 2*k3 + k4)

def quintic(t, T, q0, q1):
    r = np.clip(t/T, 0, 1)
    s   = 10*r**3 - 15*r**4 + 6*r**5
    sd  = (30*r**2 - 60*r**3 + 30*r**4)/T
    sdd = (60*r - 180*r**2 + 120*r**3)/T**2
    d = q1 - q0
    return q0 + s*d, sd*d, sdd*d

# ---------------- learning pieces (torch) ----------------
TSC = 20.0

def tau_phys_t(th, w, a, p, visc=0.0, coul=0.0):
    c2, s2 = torch.cos(th[:,1]), torch.sin(th[:,1])
    m11 = p['m1']*p['L1']**2 + p['m2']*(p['L1']**2 + 2*p['L1']*p['L2']*c2 + p['L2']**2)
    m12 = p['m2']*(p['L1']*p['L2']*c2 + p['L2']**2); m22 = p['m2']*p['L2']**2
    k = p['m2']*p['L1']*p['L2']*s2
    t1 = m11*a[:,0] + m12*a[:,1] - k*(2*w[:,0]*w[:,1] + w[:,1]**2)
    t2 = m12*a[:,0] + m22*a[:,1] + k*w[:,0]**2
    g1 = (p['m1']+p['m2'])*p['L1']*p['g']*torch.cos(th[:,0]) + p['m2']*p['g']*p['L2']*torch.cos(th[:,0]+th[:,1])
    g2 = p['m2']*p['g']*p['L2']*torch.cos(th[:,0]+th[:,1])
    return torch.stack([t1+g1, t2+g2], -1) + visc*w + coul*torch.tanh(w/0.05)

def feats2(th, w, a):
    return torch.cat([torch.sin(th), torch.cos(th), w/3, a/8], -1)

def sample_states(n, rng):
    th = rng.uniform(-np.pi, np.pi, (n,2)); w = rng.uniform(-3, 3, (n,2)); a = rng.uniform(-8, 8, (n,2))
    return [torch.tensor(z) for z in (th, w, a)]

def mlp(inp, out, width=128, depth=3):
    L, d = [], inp
    for _ in range(depth): L += [nn.Linear(d, width), nn.Tanh()]; d = width
    return nn.Sequential(*L, nn.Linear(d, out))

def traj_test_set(p_true, coul=0.0, visc=0.0):
    q0, q1 = np.array([-np.pi/2, 0.0]), np.array([0.0, -np.pi/2]); rows = []
    for t in np.linspace(0, 2, 400):
        qd, qdd, qddd = quintic(t, 2.0, q0, q1)
        rows.append([*qd, *qdd, *qddd, *inv_dyn(qd, qdd, qddd, p_true, visc, coul)])
    R = np.array(rows); return [torch.tensor(R[:, i:i+2]) for i in (0, 2, 4, 6)]

# ---------------- sweep configuration ----------------
STEPS = 5000
SCEN = {"S1 exact":      dict(p_true=P2R, p_model=P2R, coul=0.0),
        "S2 mass+20%":   dict(p_true=P2R, p_model=dict(P2R, m1=1.2, m2=1.2), coul=0.0),
        "S3 coulomb2.0": dict(p_true=P2R, p_model=P2R, coul=2.0)}
LAMS = [0.01, 0.1, 1.0, 10.0]
FIELDS = ["scenario","kind","lam","N","seed","traj","iid","ood","val",
          "cl_nom","cl_low","loss_data","loss_phys","secs"]

def make_sets(sc):
    pt, coul = sc['p_true'], sc['coul']
    sets = {'traj': traj_test_set(pt, coul=coul)}
    for name, wm, am, n, noise in [('iid',3,8,2000,0.0), ('ood',5,14,2000,0.0), ('val',3,8,300,0.1)]:
        rng = np.random.default_rng({'iid':12345,'ood':23456,'val':777}[name])
        th = torch.tensor(rng.uniform(-np.pi, np.pi, (n,2)))
        w  = torch.tensor(rng.uniform(-wm, wm, (n,2)))
        a  = torch.tensor(rng.uniform(-am, am, (n,2)))
        tau = tau_phys_t(th, w, a, pt, 0.0, coul) + noise*torch.randn(n, 2)
        sets[name] = [th, w, a, tau]
    return sets

def fit(kind, N, sc, lam, seed, steps=STEPS, n_col=2000, tau_noise=0.1):
    pm = sc['p_model']
    set_seed(seed); rng = np.random.default_rng(seed)
    th, w, a = sample_states(N, rng)
    tau = tau_phys_t(th, w, a, sc['p_true'], 0.0, sc['coul']) + tau_noise*torch.randn(N, 2)
    thc, wc, ac = sample_states(n_col, rng)
    tau_c = tau_phys_t(thc, wc, ac, pm)
    base = tau_phys_t(th, w, a, pm) if kind == 'res' else torch.zeros_like(tau)
    net = mlp(8, 2)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    X = feats2(th, w, a); Xc = feats2(thc, wc, ac)
    for _ in range(steps):
        opt.zero_grad()
        ld = ((TSC*net(X) - (tau - base))**2).mean()
        lp = ((TSC*net(Xc) - tau_c)**2).mean() if kind == 'pinn' else torch.zeros(())
        (ld + (lam*lp if kind == 'pinn' else 0.0)).backward()
        opt.step(); sched.step()
    ld_f, lp_f = ld.item(), lp.item()
    if kind == 'res':
        pred = lambda th, w, a: tau_phys_t(th, w, a, pm) + TSC*net(feats2(th, w, a))
    else:
        pred = lambda th, w, a: TSC*net(feats2(th, w, a))
    return pred, ld_f, lp_f

def rmse(pred, S):
    th, w, a, tau = S
    with torch.no_grad():
        return float(((pred(th, w, a) - tau)**2).mean().sqrt())

def closed_loop(pred, sc, kp, kd, T=2.0, Tend=3.0, dt=0.002):
    q0, q1 = np.array([-np.pi/2, 0.0]), np.array([0.0, -np.pi/2])
    x = np.r_[q0, 0, 0]; err = []
    for k in range(int(Tend/dt)):
        qd, qdd, qddd = quintic(k*dt, T, q0, q1); e, ed = qd - x[:2], qdd - x[2:]
        u = qddd + kp*e + kd*ed
        with torch.no_grad():
            tau = pred(*[torch.tensor(z[None]) for z in (x[:2], x[2:], u)]).numpy()[0]
        if not np.all(np.isfinite(tau)): return 10.0
        x = rk4_step(x, np.clip(tau, -100, 100), dt, sc['p_true'], 0.0, sc['coul'])
        err.append(e)
    return min(float(np.sqrt(np.mean(np.array(err)**2))), 10.0)

def evaluate(pred, sc, sets):
    out = {k: rmse(pred, sets[k]) for k in ['traj','iid','ood','val']}
    out['cl_nom'] = closed_loop(pred, sc, 100., 20.)
    out['cl_low'] = closed_loop(pred, sc, 25., 10.)
    return out

def append_row(row):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, 'a', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        wr.writerow(row)

def done_keys():
    if not os.path.exists(RESULTS): return set()
    d = pd.read_csv(RESULTS)
    return set(zip(d.scenario, d.kind, d.lam, d.N, d.seed))

def run_seed(seed, Ns=(50, 200, 1000), scen=SCEN):
    done = done_keys(); sets_cache = {s: make_sets(sc) for s, sc in scen.items()}
    t0 = time.time()
    for s, sc in scen.items():
        for N in Ns:
            for kind, lam in [('nn',0.0), ('res',0.0)] + [('pinn', l) for l in LAMS]:
                if (s, kind, lam, N, seed) in done: continue
                t1 = time.time()
                pred, ld, lp = fit(kind, N, sc, lam, seed)
                row = dict(scenario=s, kind=kind, lam=lam, N=N, seed=seed,
                           loss_data=ld, loss_phys=lp, **evaluate(pred, sc, sets_cache[s]))
                row['secs'] = time.time() - t1
                append_row(row)
                print(f"seed {seed} | {s} | N={N} | {kind} lam={lam} | traj={row['traj']:.3f} "
                      f"cl_low={row['cl_low']:.4f} | {row['secs']:.0f}s | total {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    print("starting seed", SEED, "->", RESULTS, flush=True)
    run_seed(SEED)
    print("DONE seed", SEED, flush=True)