"""Post hoc, equal coefficient count check. No modification to primary benchmark."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sweep_sysid as s
R=Path(__file__).resolve().parent
def basis(x,kind):
    q,w,a=x
    y=s.regressor(q,w,a,kind=='sysid5f').numpy()
    if kind!='cubic':return y
    u=w.numpy()/3.
    extra=np.zeros((len(q),2,4))
    for j in range(2):
        extra[:,j,2*j]=u[:,j]
        extra[:,j,2*j+1]=u[:,j]**3
    return np.concatenate([y,extra],axis=2)
def rmse(e):return float(np.sqrt((e**2).mean()))
def main():
    hist=pd.read_csv(R/'sweep_sysid.csv')
    rows=[]
    for name,sc in s.SCEN.items():
        data=s.make_sets(sc)
        for n in (50,200,1000):
            for seed in range(5):
                s.set_seed(seed)
                x=s.sample_states(n,np.random.default_rng(seed))
                tau=s.tau_phys_t(*x,sc['p_true'],0.,sc['coul'])+0.1*torch.randn(n,2)
                for kind in ('sysid5','cubic','sysid5f'):
                    y=basis(x,kind).reshape(2*n,-1)
                    coef,_,rank,sv=np.linalg.lstsq(y,tau.numpy().ravel(),rcond=None)
                    assert rank==len(coef)
                    row=dict(scenario=name,N=n,seed=seed,model=kind,n_coef=len(coef),rank=rank,
                             condition_number=sv[0]/sv[-1],train=rmse(y@coef-tau.numpy().ravel()))
                    for k in ('iid','traj','ood'):
                        q,w,a,truth=data[k]
                        err=basis((q,w,a),kind)@coef-truth.numpy()
                        row[k]=rmse(err)
                        if k=='ood':
                            out=((w.abs()>3)|(a.abs()>8)).any(1).numpy()
                            row.update(strict=rmse(err[out]),overlap=rmse(err[~out]))
                    if kind!='cubic':
                        old=hist[(hist.scenario==name)&(hist.N==n)&(hist.seed==seed)&(hist.kind==kind)].iloc[0]
                        assert max(abs(old[k]-row[k]) for k in ('iid','traj','ood'))<1e-10
                    rows.append({**row,**{f'c{j}':v for j,v in enumerate(coef)}})
    z=pd.DataFrame(rows)
    assert len(z)==135
    d=R/'derived';d.mkdir(exist_ok=True)
    z.to_csv(d/'basis_by_seed.csv',index=False)
    med=z.groupby(['scenario','N','model'],as_index=False)[['train','iid','traj','ood','strict','overlap']].median()
    med.to_csv(d/'basis_medians.csv',index=False)
    print('All 90 historical SysID fits matched to 1e-10 N m on three tests.')
    print(med[med.scenario.str.startswith('S3')].to_string(index=False))
if __name__=='__main__':main()
