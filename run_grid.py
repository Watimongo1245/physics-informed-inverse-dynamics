"""Independent fixed-validation replays of the original 2R fits. Run from package root.
Set JOBS to number of workers. A fresh RESULTS folder starts a new run."""
import os,sys,time,json,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ['NT']='1'
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,torch
import sweep_run as r
R=Path(__file__).resolve().parent
OUT=R/os.environ.get("RESULTS","rerun")
D=OUT/'fits'
VSEED=20261215
def jobkey(i,N,kind,lam,seed,ncol):
    return f"S{i}_{N}_{kind}_{lam}_{seed}_{ncol}"
def netstate(pred):
    return next(x.cell_contents for x in pred.__closure__ if isinstance(x.cell_contents,torch.nn.Module))
def fit(x):
    i,N,kind,lam,seed,ncol=x
    name=jobkey(*x)
    dest=D/(name+'.json')
    if dest.exists():return
    sc=list(r.SCEN)[i-1];conf=r.SCEN[sc]
    ss=r.make_sets(conf)
    with np.load(OUT/f'S{i}_validation.npz') as dat:
        ss['val']=[torch.tensor(dat[k]) for k in ('q','w','a','tau')]
    t=time.perf_counter()
    pred,ld,lp=r.fit(kind,N,conf,lam,seed,n_col=ncol)
    fit_time=time.perf_counter()-t
    met={k:r.rmse(pred,s) for k,s in ss.items()}
    q,w,a,tau=ss['ood']
    mask=((w.abs()>3)|(a.abs()>8)).any(1)
    with torch.no_grad():
        e=(pred(q,w,a)-tau)**2
    np.savez(D/(name+'.npz'),**{k:v.detach().numpy() for k,v in netstate(pred).state_dict().items()})
    rec=dict(scenario=sc,N=N,kind=kind,lam=lam,seed=seed,ncol=ncol,fit_s=fit_time,loss_data=ld,loss_phys=lp,
        strict=float(e[mask].mean().sqrt()),overlap=float(e[~mask].mean().sqrt()),**met)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(dest)
    print(name,round(fit_time,2),round(met['iid'],6),flush=True)
def prepare():
    D.mkdir(exist_ok=True,parents=True)
    for i,sc in enumerate(r.SCEN.values(),1):
        q,w,a,_=r.make_sets(sc)['val']
        g=torch.Generator().manual_seed(VSEED)
        tau=r.tau_phys_t(q,w,a,sc['p_true'],0.,sc['coul'])+.1*torch.randn(300,2,generator=g,dtype=torch.float64)
        dst=OUT/f'S{i}_validation.npz'
        data=dict(q=q.numpy(),w=w.numpy(),a=a.numpy(),tau=tau.numpy(),noise_seed=VSEED)
        if not dst.exists():np.savez(dst,**data)
        else:
            with np.load(dst) as old:
                assert all(np.array_equal(v,old[k]) for k,v in data.items() if k!='tau')
                assert np.allclose(tau.numpy(),old['tau'],rtol=0,atol=1e-12), 'Validation target mismatch'
    (OUT/'system.json').write_text(json.dumps(dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.system(),jobs=os.environ.get('JOBS','2')),indent=2))
if __name__=='__main__':
    prepare()
    sel=pd.read_csv(R/'derived/selected_weights.csv')
    orders=[(3,50),(1,50),(2,50),(1,200),(3,200),(2,200),(1,1000),(3,1000),(2,1000)]
    if os.environ.get('ONLY_50')=='1':orders=orders[:3]
    jobs=[]
    for i,N in orders:
        lam=float(sel.loc[(sel.scenario.str.startswith('S'+str(i)))&(sel.N==N),'lam'].iloc[0])
        jobs.extend((i,N,k,l,s,2000) for s in range(5) for k,l in [('nn',0.),('res',0.),('pinn',lam)])
        jobs.extend((i,N,'pinn',l,s,2000) for s in range(5) for l in r.LAMS if l!=lam)
        if N==50 and i in (1,3):jobs.extend((i,N,'pinn',lam,s,500) for s in range(5))
    with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS','2'))) as ex:
        list(ex.map(fit,jobs))
