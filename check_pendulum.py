"""New seed-level reproduction of pendulum inverse dynamics from the archived notebook. Original aggregates stay separate."""
# Import necessary libraries
import numpy as np, torch, torch.nn as nn, matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)   # float64 avoids precision noise in physics residuals


# Function to set seeds
def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


P_TRUE = dict(m=1.0, l=1.0, g=9.81, b=0.1)


def accel(x, tau, p, coulomb=0.0):
    """theta_ddot from  m l^2 th'' + b th' + coulomb*tanh(th'/0.05) + m g l sin(th) = tau"""
    th, w = x[..., 0], x[..., 1]
    return (tau - p['b']*w - coulomb*np.tanh(w/0.05)
            - p['m']*p['g']*p['l']*np.sin(th)) / (p['m']*p['l']**2)

def f(x, tau, p, coulomb=0.0):
    return np.array([x[1], accel(x, tau, p, coulomb)])

#Euler Solver
def euler(x, tau, dt, p, coulomb=0.0):
    return x + dt*f(x, tau, p, coulomb)

# Fourth-order Runge–Kutta
def rk4(x, tau, dt, p, coulomb=0.0):
    k1 = f(x, tau, p, coulomb)
    k2 = f(x + dt/2*k1, tau, p, coulomb)
    k3 = f(x + dt/2*k2, tau, p, coulomb)
    k4 = f(x + dt*k3,  tau, p, coulomb)
    return x + dt/6*(k1 + 2*k2 + 2*k3 + k4)

#Function to Simulate
def simulate(x0, tau_fn, T, dt, p, coulomb=0.0, step=rk4):
    n = int(round(T/dt))
    X = np.zeros((n+1, 2)); X[0] = x0
    for k in range(n):
        X[k+1] = step(X[k], tau_fn(k*dt), dt, p, coulomb)   # torque held constant over a step
    return np.arange(n+1)*dt, X

#MLP function
def mlp(inp, out, width=64, depth=3):
    layers, d = [], inp
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]; d = width
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)

# Relevant Functions
def tau_phys(th, w, a, p, lib, coulomb=0.0):
    return (p['m']*p['l']**2*a + p['b']*w + coulomb*lib.tanh(w/0.05)
            + p['m']*p['g']*p['l']*lib.sin(th))

def make_data(n_traj, seed, p=P_TRUE, coulomb=0.0, T=10.0, dt=0.01, amp=2.0):
    """Trajectories under random smooth torques. Returns columns [theta, theta_dot, theta_ddot, tau]."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n_traj):
        a, fr, ph = rng.uniform(0.5, amp, 3), rng.uniform(0.2, 1.5, 3), rng.uniform(0, 2*np.pi, 3)
        tau_fn = lambda t: float(np.sum(a*np.sin(fr*t + ph)))
        t, X = simulate(rng.uniform(-1, 1, 2), tau_fn, T, dt, p, coulomb)
        taus = np.array([tau_fn(tk) for tk in t])
        out.append(np.c_[X[:, 0], X[:, 1], accel(X, taus, p, coulomb), taus])
    return np.concatenate(out)

def feats(th, w, a):    # sin/cos handle the angle wrap-around (topology lesson from Ch. 2)
    return torch.stack([torch.sin(th), torch.cos(th), w/4, a/10], -1)

def train_inv(D, p_model, lam, seed, steps=3000, n_col=2000, tau_noise=0.1):
    set_seed(seed)
    th, w, a, tau = [torch.tensor(D[:, i]) for i in range(4)]
    tau = tau + tau_noise*torch.randn_like(tau)            # noisy labels
    net = mlp(4, 1, width=64, depth=2)
    thc = torch.rand(n_col)*2*np.pi - np.pi; wc = torch.rand(n_col)*8 - 4; ac = torch.rand(n_col)*20 - 10
    tau_c = tau_phys(thc, wc, ac, p_model, torch)          # physics-model "labels" at free collocation states
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((5*net(feats(th, w, a)).squeeze(-1) - tau)**2).mean()
        if lam > 0:
            loss = loss + lam*((5*net(feats(thc, wc, ac)).squeeze(-1) - tau_c)**2).mean()
        loss.backward(); opt.step()
    return net

def rmse_test(net, Dte, p_model=None):
    th, w, a, tau = [torch.tensor(Dte[:, i]) for i in range(4)]
    with torch.no_grad():
        pred = 5*net(feats(th, w, a)).squeeze(-1) if net is not None \
               else tau_phys(th, w, a, p_model, torch)
    return float(((pred - tau)**2).mean().sqrt())

scen = {"S1 exact":          (0.0, P_TRUE),
        "S2 mass +30%":      (0.0, dict(P_TRUE, m=1.3)),
        "S3 missing Coulomb": (0.3, P_TRUE)}
Ns, lams, seeds = [20, 100, 500], [0.0, 1.0], range(5)
results = {}
from pathlib import Path
import pandas as pd, os
out=Path(os.environ.get('RESULTS','rerun'))
out.mkdir(exist_ok=True,parents=True)
rows=pd.read_csv(out/'pendulum.csv').to_dict('records') if (out/'pendulum.csv').exists() else []
already={(i['scenario'],int(i['N']),i['lam'],i['seed']):i['test_rmse'] for i in rows}
torch.set_num_threads(1)
for sname, (coul, pm) in scen.items():
    D_pool = make_data(30, seed=1, coulomb=coul)
    D_test = make_data(20, seed=999, coulomb=coul)
    results[sname, 'physics-only'] = rmse_test(None, D_test, pm)
    for N in Ns:
        for lam in lams:
            r = []
            for s in seeds:
                if (sname,N,lam,s) in already:
                    r.append(already[sname,N,lam,s])
                    continue
                idx = np.random.default_rng(s).choice(len(D_pool), N, replace=False)
                r.append(rmse_test(train_inv(D_pool[idx], pm, lam, s), D_test))
                rows.append(dict(scenario=sname,N=N,lam=lam,seed=s,test_rmse=r[-1],analytical=results[sname,'physics-only']))
                pd.DataFrame(rows).to_csv(out/'pendulum.csv',index=False)
            results[sname, N, lam] = (np.mean(r), np.std(r))
            print(sname, N, 'lam', lam, f"RMSE {np.mean(r):.3f} +- {np.std(r):.3f}")
    print(sname, "physics-only RMSE:", round(results[sname, 'physics-only'], 3))
