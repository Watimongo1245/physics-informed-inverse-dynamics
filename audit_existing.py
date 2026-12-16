"""Read-only post-processing of original thesis CSVs; no model training.
Run from archive root: python audit_existing.py
Outputs go to derived/; original files remain unchanged.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
import sweep_run as r
import sweep_sysid as s
ROOT=Path(__file__).resolve().parent
O=ROOT/'derived'; O.mkdir(exist_ok=True)
def save(d,name): d.to_csv(O/name,index=False)
x=pd.read_csv(ROOT/'sweep_results_merged.csv'); si=pd.read_csv(ROOT/'sweep_sysid.csv'); p=pd.read_csv(ROOT/'sysid_params.csv'); z=pd.read_csv(ROOT/'sweep_6dof_iid.csv')
keys=['scenario','kind','lam','N','seed']; assert not x.duplicated(keys).any() and not si.duplicated(keys).any(); assert len(x)==273 and len(si)==90 and len(z)==140
assert not z.duplicated(['scenario','N','seed','model']).any()
assert x.loc[x.kind!='phys'].groupby(['scenario','kind','lam','N']).seed.nunique().eq(5).all()
assert si.groupby(['scenario','kind','N']).seed.nunique().eq(5).all()
assert z.groupby(['scenario','N','model']).seed.nunique().eq(5).all()
sel=x[x.kind=='pinn'].groupby(['scenario','N','lam'],as_index=False).val.median(); sel=sel.loc[sel.groupby(['scenario','N']).val.idxmin()]; save(sel,'selected_weights.csv')
pin=x[x.kind=='pinn'].merge(sel[['scenario','N','lam']]); mlp=x[x.kind=='nn']; residual=x[x.kind=='res']; a=pd.concat([mlp,residual,pin,si],ignore_index=True)
def quartiles(df,group,metrics,name):
    q=df.groupby(group)[metrics].quantile([.25,.5,.75]).unstack(-1);q.columns=[f'{c}_{ {0.25:"q1",0.5:"median",0.75:"q3"}[v]}' for c,v in q.columns];save(q.reset_index(),name)
quartiles(a,['scenario','N','kind','lam'],['iid','ood','traj','cl_nom','cl_low'],'2r_selected_summary.csv')
quartiles(z,['scenario','N','model'],['iid_rmse','id_rmse','ood_rmse','train_rmse'],'6dof_summary.csv')
quartiles(p,['scenario','N','kind'],[f'p{i}' for i in range(9)],'sysid_coefficient_quartiles.csv')
quartiles(pd.concat([x[x.kind!='phys'],si]),['kind','N'],['secs'],'logged_fit_plus_evaluation_seconds.csv')
for model,d in [('pinn',pin),('res',residual)]:
    pair=d.merge(mlp,on=['scenario','N','seed'],suffixes=('_model','_mlp'))
    for metric in ['iid','ood','traj','cl_nom','cl_low']:
        pair[f'{metric}_improvement']=pair[f'{metric}_mlp']-pair[f'{metric}_model']
    for metric in ['cl_nom','cl_low']:
        pair[f'iid_vs_{metric}_reversal']=(pair.iid_improvement>0)&(pair[f'{metric}_improvement']<0)
        pair[f'traj_vs_{metric}_reversal']=(pair.traj_improvement>0)&(pair[f'{metric}_improvement']<0)
    pair['iid_reduction_pct']=100*(1-pair.iid_model/pair.iid_mlp)
    save(pair,'2r_paired_'+model+'_vs_mlp.csv')
    summary=pair.groupby(['scenario','N']).agg(iid_wins=('iid_improvement',lambda v:(v>0).sum()),ood_wins=('ood_improvement',lambda v:(v>0).sum()),nom_reversals=('iid_vs_cl_nom_reversal','sum'),low_reversals=('iid_vs_cl_low_reversal','sum'),median_paired_iid_improvement=('iid_improvement','median')).reset_index();save(summary,'2r_paired_summary_'+model+'.csv')
# State-box coverage: exactly reproduce 2R OOD state draws in make_sets.
rng=np.random.default_rng(23456); q=rng.uniform(-np.pi,np.pi,(2000,2)); w=rng.uniform(-5,5,(2000,2)); acc=rng.uniform(-14,14,(2000,2)); b=(abs(w)>3).any(1); c=(abs(acc)>8).any(1)
save(pd.DataFrame([dict(test='2R expanded uniform',n=2000,position_outside=0,velocity_outside=int(b.sum()),acceleration_outside=int(c.sum()),any_outside=int((b|c).sum()),overlap_inside=int((~(b|c)).sum()))]),'2r_ood_coverage.csv')
# Fresh numerical identity checks, no neural fitting.
th,w,a0=r.sample_states(500,np.random.default_rng(20261215)); rows=[]
for label,params,coul in [('exact',r.P2R,0.),('mass+20',dict(r.P2R,m1=1.2,m2=1.2),0.),('friction',r.P2R,2.)]:
    Y=s.regressor(th,w,a0,True); t=(Y@s.true_params(params,coul).reshape(-1,1)).squeeze(-1); tt=r.tau_phys_t(th,w,a0,params,0,coul); tn=np.array([r.inv_dyn(q,v,acc,params,0,coul) for q,v,acc in zip(th.numpy(),w.numpy(),a0.numpy())]); rows.append(dict(scenario=label,states=500,max_regressor_vs_torch=float((t-tt).abs().max()),max_numpy_vs_torch=float(np.max(abs(tn-tt.numpy())))))
save(pd.DataFrame(rows),'2r_dynamics_identity.csv')
rows=[]
for n in [50,200,1000]:
    for seed in range(5):
        th,w,a0=r.sample_states(n,np.random.default_rng(seed))
        for fr in [False,True]:
            Y=s.regressor(th,w,a0,fr).reshape(2*n,-1).numpy(); sv=np.linalg.svd(Y,compute_uv=False);rows.append(dict(N=n,seed=seed,model='SysID5f' if fr else 'SysID5',rank=np.linalg.matrix_rank(Y),condition_number=sv[0]/sv[-1],singular_values=';'.join(f'{v:.12g}' for v in sv)))
save(pd.DataFrame(rows),'2r_regressor_conditioning.csv')
# Execute only reviewed simulator definition cells, not training or plotting cells.
nb=json.loads((ROOT/'phase1[M_Simulator-validation].ipynb').read_text(encoding='utf-8')); ns={}
for i in [3,5,6,7,8,9,10]: exec(''.join(nb['cells'][i]['source']),ns)
params=dict(ns['P_TRUE'],b=0.); rows=[]
for dt in [.02,.01,.005,.0025]:
    t,X=ns['simulate']([2.,0.],lambda t:0.,20.,dt,params,step=ns['rk4']); E=.5*params['m']*params['l']**2*X[:,1]**2+params['m']*params['g']*params['l']*(1-np.cos(X[:,0]));rows.append(dict(dt=dt,steps=len(t)-1,final_time=t[-1],max_drift_J=np.max(abs(E-E[0]))))
save(pd.DataFrame(rows),'pendulum_energy_convergence.csv')
# Archived six-axis verification: check stored source hashes, do not rerun tests.
v=ROOT/'validation'; meta=json.loads((v/'my_validation_results/metadata.json').read_text(encoding='utf-8')); checks=pd.read_csv(v/'my_validation_results/checks.csv'); rows=[dict(file=k,expected_sha256=h,actual_sha256=hashlib.sha256((v/k).read_bytes()).hexdigest()) for k,h in meta['source_sha256'].items()]; save(pd.DataFrame(rows),'6dof_validation_hashes.csv'); print('Archived validation:',checks.status.value_counts().to_dict()); print('Source hashes match:',all(row['expected_sha256']==row['actual_sha256'] for row in rows)); print('2R cap maximum:',pd.concat([x,si])[['cl_nom','cl_low']].max().to_dict()); print('Audit complete:',O)
