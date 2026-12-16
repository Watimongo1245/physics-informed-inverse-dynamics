"""Small controlled probes. Times are elapsed wall times on a shared machine, never hardware benchmarks."""
import os,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import sweep_run as r,sweep_sysid as s
R=Path(__file__).resolve().parent
out=R/os.environ.get('RESULTS','rerun');out.mkdir(parents=True,exist_ok=True)
# Preserve the archived full batch equations. Losses and cosines are measured before updates.
sc=list(r.SCEN.values())[2]
torch.set_num_threads(1)
timings=[];log=[]
for kind in ['nn','res','pinn']:
    r.set_seed(0);rng=np.random.default_rng(0)
    x=r.sample_states(50,rng);y=r.tau_phys_t(*x,sc['p_true'],0.,2.)+.1*torch.randn(50,2)
    xc=r.sample_states(2000,rng);yc=r.tau_phys_t(*xc,sc['p_model'])
    base=r.tau_phys_t(*x,sc['p_model']) if kind=='res' else torch.zeros_like(y)
    net=r.mlp(8,2);opt=torch.optim.Adam(net.parameters(),lr=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,5000,eta_min=.00001)
    X=r.feats2(*x);Xc=r.feats2(*xc)
    t=time.perf_counter()
    for step in range(1,5001):
        opt.zero_grad();ld=((r.TSC*net(X)-(y-base))**2).mean()
        lp=((r.TSC*net(Xc)-yc)**2).mean() if kind=='pinn' else torch.zeros(())
        if step in [1,10,25,50] or step%100==0:
            co=np.nan
            if kind=='pinn':
                g,h=[torch.cat([z.reshape(-1) for z in torch.autograd.grad(loss,tuple(net.parameters()),retain_graph=True)]) for loss in (ld,lp)]
                co=float(g@h/(g.norm()*h.norm()))
            log.append(dict(kind=kind,step=step,data_mse=ld.item(),nominal_mse=lp.item() if kind=='pinn' else np.nan,gradient_cosine=co))
        (ld+ (10.*lp if kind=='pinn' else 0.)).backward();opt.step();sch.step()
    timings.append(dict(kind=kind,seconds_instrumented_updates=time.perf_counter()-t))
    pd.DataFrame(log).to_csv(out/'training_trace.csv',index=False)
    pd.DataFrame(timings).to_csv(out/'training_clock.csv',index=False)
# Synthetic errors in fitted regressors, paired X, y, noise draw, unbiased Gaussian input perturbations.
rows=[]
for name,conf in r.SCEN.items():
    for seed in range(5):
        N=1000;r.set_seed(seed);rng=np.random.default_rng(seed);x=r.sample_states(N,rng)
        y=r.tau_phys_t(*x,conf['p_true'],0.,conf['coul'])+.1*torch.randn(N,2)
        z=r.make_sets(conf)['iid'];g=torch.Generator().manual_seed(31415+seed)
        e=[std*torch.randn(v.shape,generator=g) for v,std in zip(x,[.01,.03,.08])]
        for fr in [False,True]:
            for flag in [0,1]:
                X=s.regressor(*[v+flag*d for v,d in zip(x,e)],fr).reshape(2*N,-1)
                b=torch.tensor(np.linalg.lstsq(X.numpy(),y.reshape(-1).numpy(),rcond=None)[0])
                pred=s.regressor(*z[:3],fr)@b
                rows.append(dict(scenario=name,N=N,seed=seed,kind='SysID5f' if fr else 'SysID5',input_noise=flag,iid_rmse=float(((pred-z[3])**2).mean().sqrt())))
pd.DataFrame(rows).to_csv(out/'kinematic_noise.csv',index=False)
