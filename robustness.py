"""Descriptive selection stability and the original uncapped score register. No training."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
at=R/'derived'
at.mkdir(exist_ok=True)
a=pd.read_csv(R/'sweep_results_merged.csv');b=pd.read_csv(R/'sweep_sysid.csv')
all_runs=pd.concat([a,b],ignore_index=True)
control=all_runs.melt(id_vars=['scenario','N','kind','lam','seed'],value_vars=['cl_nom','cl_low'],var_name='gain',value_name='logged_rmse')
control['at_cap']=control.logged_rmse.eq(10.)
control['nonfinite_score']=~np.isfinite(control.logged_rmse)
control['uncapped_rmse']=control.logged_rmse.where(control.logged_rmse.lt(10.))
assert len(control)==726 and control.uncapped_rmse.notna().all()
control['historical_clip_fraction']='unrecorded'
control.to_csv(at/'original_controls.csv',index=False)
held=[];summary=[]
for (sc,n),d in a[a.kind=='pinn'].groupby(['scenario','N']):
    assert len(d)==20
    scores=d.groupby('lam').val.median().sort_values()
    for seed in range(5):
        z=d[d.seed!=seed].groupby('lam').val.median().sort_values()
        l=z.index[0]
        t=d[(d.seed==seed)&(d.lam==l)].iloc[0]
        held.append(dict(scenario=sc,N=n,omitted_seed=seed,all_seeds_weight=scores.index[0],four_seed_weight=l,same=l==scores.index[0],four_seed_gap=z.iloc[1]-z.iloc[0],held_iid=t.iid,held_expanded=t.ood))
    h=pd.DataFrame(held[-5:])
    summary.append(dict(scenario=sc,N=n,selected=scores.index[0],full_gap=scores.iloc[1]-scores.iloc[0],matching_folds=int(h.same.sum()),folds=5,heldout_median_iid=h.held_iid.median(),heldout_median_expanded=h.held_expanded.median()))
pd.DataFrame(held).to_csv(at/'omit_one_seed.csv',index=False)
pd.DataFrame(summary).to_csv(at/'selection_stability.csv',index=False)
print(pd.DataFrame(summary)[['scenario','N','selected','matching_folds']].to_string(index=False))
# Recreate the expanded uniform draw in sweep_run.make_sets, with separate lower and upper counts.
rng=np.random.default_rng(23456)
bounds=[];mask=np.zeros(2000,dtype=bool)
for name,box,lim in [('position',np.pi,np.pi),('velocity',3.,5.),('acceleration',8.,14.)]:
    samples=rng.uniform(-lim,lim,(2000,2))
    mask|=(np.abs(samples)>box).any(axis=1)
    for j,col in enumerate(samples.T,1):
        low=int((col< -box).sum());high=int((col>box).sum())
        bounds.append(dict(quantity=name,joint=j,training_lower=-box,training_upper=box,minimum=col.min(),maximum=col.max(),below=low,above=high,outside=low+high,total=len(col)))
assert mask.sum()==1766
pd.DataFrame(bounds).to_csv(at/'2r_joint_bounds.csv',index=False)
