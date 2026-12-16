"""Reconstruct controller telemetry from the stored coefficients and NEW neural fits.
For each gain and seed, preserve the pre-limit command peak, maximum error and uncapped error.
Historical scalar scores are only used for comparison."""
from pathlib import Path
import os,json
import pandas as pd,numpy as np,torch
import sweep_run as r, sweep_sysid as s
from verify_control import instrument
R=Path(__file__).resolve().parent
out=R/os.environ.get('RESULTS','rerun');out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
def load_model(file,kind,c):
    net=r.mlp(8,2)
    with np.load(file) as z:net.load_state_dict({k:torch.tensor(z[k]) for k in z.files})
    def predict(*x):
        val=r.TSC*net(r.feats2(*x))
        if kind=='res':val+=r.tau_phys_t(*x,c['p_model'])
        return val
    return predict
def run():
    par=pd.read_csv(R/'sysid_params.csv')
    old=pd.concat([pd.read_csv(R/x) for x in ['sweep_results_merged.csv','sweep_sysid.csv']])
    target=out/'control_by_fit.csv'
    done=set(pd.read_csv(target).key) if target.exists() else set()
    def measure(info,pred):
        sc,kind,N,seed,l=info
        key=f'{sc[:2]}_{kind}_{N}_{seed}_{l}'
        if key in done:return
        a=old[(old.scenario==sc)&(old.kind==kind)&(old.N==N)&(old.seed==seed)&(old.lam==l)]
        assert len(a)==1
        rows=[]
        for name,kp,kd in [('nom',100.,20.),('low',25.,10.)]:
            z=instrument(pred,r.SCEN[sc],kp,kd,.002)
            rows.append(dict(key=key,scenario=sc,kind=kind,N=N,seed=seed,lam=l,gain=name,archived=a['cl_'+name].iloc[0],**z))
        pd.DataFrame(rows).to_csv(target,mode='a',header=not target.exists(),index=False)
        done.add(key)
    for sc,c in r.SCEN.items():
        measure((sc,'phys',0,0,0.),lambda *x:r.tau_phys_t(*x,c['p_model']))
    for v in par.itertuples():
        fr=v.kind=='sysid5f'; b=torch.tensor([getattr(v,'p'+str(k)) for k in range(9 if fr else 5)])
        measure((v.scenario,v.kind,v.N,v.seed,0.),lambda *x:s.regressor(*x,fr)@b)
    for f in sorted((out/'fits').glob('*_2000.json')):
        a=json.loads(f.read_text())
        key=f"{a['scenario'][:2]}_{a['kind']}_{a['N']}_{a['seed']}_{a['lam']}"
        if key in done:continue
        measure(tuple(a[k] for k in ['scenario','kind','N','seed','lam']),load_model(f.with_suffix('.npz'),a['kind'],r.SCEN[a['scenario']]))
    print('Paired gain settings completed for',len(done),'fits or baselines.')
if __name__=='__main__':run()
