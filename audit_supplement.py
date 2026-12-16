"""Read-only supplementary evidence; no model training."""
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sweep_run as r, sweep_sysid as s
R=Path(__file__).resolve().parent; O=R/'derived'; O.mkdir(exist_ok=True)
x=pd.read_csv(R/'sweep_results_merged.csv'); si=pd.read_csv(R/'sweep_sysid.csv'); p=pd.read_csv(R/'sysid_params.csv'); sel=pd.read_csv(O/'selected_weights.csv')
q=p.copy(); q['p1_minus_p2']=q.p1-q.p2; q['p0_minus_p3_over_g_minus_p2']=q.p0-q.p3/9.81-q.p2; q['p4_minus_g_p2']=q.p4-9.81*q.p2
q['negative_friction']=q[['p5','p6','p7','p8']].lt(0).any(axis=1)
q=q.merge(si[['scenario','kind','N','seed','loss_data']],on=['scenario','kind','N','seed'],validate='one_to_one');q['training_residual_rmse']=np.sqrt(q.loss_data);q.to_csv(O/'2r_identification_consistency.csv',index=False)
D=pd.concat([x[x.kind.isin(['nn','res'])],x[x.kind=='pinn'].merge(sel[['scenario','N','lam']])]); labels={'nn':'MLP','pinn':'PINN','res':'ResNN'}
for scenario in D.scenario.unique():
 for N in sorted(D.N.unique()):
  z=D[(D.scenario==scenario)&(D.N==N)];fig,axs=plt.subplots(2,2,figsize=(8,6))
  for i,m in enumerate(['iid','traj']):
   for j,c in enumerate(['cl_nom','cl_low']):
    ax=axs[j,i]
    for seed,g in z.groupby('seed'):ax.plot(g[m],g[c],color='0.75',linewidth=.7,zorder=1)
    for kind,g in z.groupby('kind'):
     ax.scatter(g[m],g[c],label=labels[kind],s=24,zorder=2)
     for _,row in g.iterrows():ax.annotate(str(int(row.seed)),(row[m],row[c]),fontsize=7,xytext=(3,2),textcoords='offset points')
    ax.set(xlabel=m+' torque RMSE (N m)',ylabel=c+' position RMSE (rad)',xscale='log',yscale='log');ax.grid(alpha=.25)
  axs[0,0].legend();fig.suptitle(f'{scenario}, N={N}; lines join matched seeds');fig.tight_layout();fig.savefig(O/f'paired_tracking_{scenario[:2]}_N{N}.png',dpi=130);plt.close(fig)
pd.concat([x[x.kind!='phys'],si]).groupby('kind').secs.agg(['count','median','min','max']).to_csv(O/'2r_recorded_durations.csv')
rows=[]
for sc,config in r.SCEN.items():
 for N in [50,200,1000]:
  for seed in range(5):
   r.set_seed(seed); th,w,a=r.sample_states(N,np.random.default_rng(seed)); tau=r.tau_phys_t(th,w,a,config['p_true'],0,config['coul'])+.1*torch.randn(N,2)
   for j in range(2):
    v=tau[:,j].numpy();rows.append(dict(scenario=sc,N=N,seed=seed,joint=j+1,min=v.min(),q1=np.quantile(v,.25),median=np.median(v),q3=np.quantile(v,.75),max=v.max(),std=v.std(ddof=1)))
pd.DataFrame(rows).to_csv(O/'2r_reconstructed_torque_distributions.csv',index=False)
x[['scenario','kind','lam','N','seed','loss_data','loss_phys']].to_csv(O/'2r_saved_terminal_losses.csv',index=False)
rows=[]
for sc,config in r.SCEN.items():
 th,w,a,tau=r.make_sets(config)['ood']; outside=((w.abs()>3)|(a.abs()>8)).any(1)
 def eval_one(pred,kind,N,seed):
  with torch.no_grad():er=(pred(th,w,a)-tau)**2
  rows.append(dict(scenario=sc,model=kind,N=N,seed=seed,outside_count=int(outside.sum()),inside_count=int((~outside).sum()),outside_rmse=float(er[outside].mean().sqrt()),inside_rmse=float(er[~outside].mean().sqrt()),aggregate_rmse=float(er.mean().sqrt())))
 eval_one(lambda th,w,a:r.tau_phys_t(th,w,a,config['p_model']),'physics',0,-1)
 for _,row in p[p.scenario==sc].iterrows():
  fr=row.kind=='sysid5f';beta=torch.tensor(row[[f'p{i}' for i in range(9 if fr else 5)]].to_numpy(dtype=float)).reshape(-1,1)
  eval_one(lambda th,w,a:(s.regressor(th,w,a,fr)@beta).squeeze(-1),row.kind,int(row.N),int(row.seed))
pd.DataFrame(rows).to_csv(O/'2r_strict_ood_analytic_sysid.csv',index=False)
print('Supplement complete:',O)
