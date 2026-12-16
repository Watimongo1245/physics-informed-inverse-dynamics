"""Regenerate thesis figures and summary CSVs from saved results only.
Usage: python plot_thesis_results.py [directory containing original CSVs/notebook]
No model training. Requires numpy, pandas, matplotlib.
"""
from pathlib import Path
import sys, json, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
OUT = ROOT/'thesis_figures'; OUT.mkdir(exist_ok=True)
A=pd.read_csv(ROOT/'sweep_results_merged.csv'); B=pd.read_csv(ROOT/'sweep_sysid.csv')
D=pd.concat([A,B],ignore_index=True)
KEY=['scenario','kind','lam','N','seed']; MET=['iid','ood','traj','val','cl_nom','cl_low']
assert not D.duplicated(KEY).any() and np.isfinite(D[MET]).all().all()
assert len(A)==273 and len(B)==90
assert (D[D.kind!='phys'].groupby(KEY[:-1]).seed.nunique()==5).all()
SC=['S1 exact','S2 mass+20%','S3 coulomb2.0']; TITLES=['Exact physics','Mass mismatch','Missing friction']; NS=[50,200,1000]
V=A[A.kind=='pinn'].groupby(['scenario','N','lam'],as_index=False).val.median()
L=V.loc[V.groupby(['scenario','N']).val.idxmin()].sort_values(['scenario','N'])
SEL=pd.concat([D[D.kind!='pinn'],A[A.kind=='pinn'].merge(L[['scenario','N','lam']],on=['scenario','N','lam'])],ignore_index=True)
F=SEL[SEL.kind!='phys']; P=SEL[SEL.kind=='phys'].set_index('scenario')
S=F.groupby(['scenario','kind','N'])[MET].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75)])
S.columns=[f'{m}_{stat}' for m in MET for stat in ['median','q1','q3']]; S=S.reset_index()
L.to_csv(OUT/'selected_lambda.csv',index=False); S.to_csv(OUT/'2R_summary.csv',index=False); P.to_csv(OUT/'2R_physics_baselines.csv')
S6raw=pd.read_csv(ROOT/'sweep_6dof_iid.csv'); assert len(S6raw)==140 and not S6raw.duplicated(['scenario','N','model','seed']).any()
S6=S6raw.groupby(['scenario','N','model'])[['train_rmse','iid_rmse','id_rmse','ood_rmse']].median(); S6.to_csv(OUT/'6DOF_medians.csv')
DR=pd.read_csv(ROOT/'res_friction_summary.csv'); DG=DR.groupby('variant')[['res_train','res_id','res_ood','phys_train','phys_id','phys_ood']].median(); DG.to_csv(OUT/'diagnostic_medians.csv')
# Recover rounded preliminary results from the notebook's saved outputs.
nb=json.loads((ROOT/'phase1[M_Simulator-validation].ipynb').read_text(encoding='utf-8')); txt=''.join(''.join(o.get('text',[])) for c in nb['cells'] if c.get('cell_type')=='code' for o in c.get('outputs',[]) if o.get('output_type')=='stream')
pend={}; pb={}
for line in txt.splitlines():
    m=re.fullmatch(r'(S[123].*?) (20|100|500) lam (0\.0|1\.0) RMSE ([\d.]+) \+- ([\d.]+)',line.strip())
    if m: pend[m[1][:2],int(m[2]),float(m[3])]=(float(m[4]),float(m[5]))
    m=re.fullmatch(r'(S[123].*?) physics-only RMSE: ([\d.eE+-]+)',line.strip())
    if m: pb[m[1][:2]]=float(m[2])
assert len(pend)==18 and len(pb)==3
plt.style.use('default'); plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.titlesize':10,'axes.labelsize':10,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','pdf.fonttype':42,'svg.fonttype':'none'})
styles={'nn':('Plain MLP','#0072B2','o','-'),'pinn':('PINN','#D55E00','s','--'),'res':('ResNN','#009E73','^','-'),'sysid5':('SysID5','#CC79A7','D','-.'),'sysid5f':('SysID5f','#9467BD','X','-')}
def save(fig,name):
    for ext in ('png','svg','pdf'): fig.savefig(OUT/f'{name}.{ext}',dpi=400,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def fmt(ax,ns=NS):
    ax.set_xscale('log'); ax.set_xticks(ns,labels=[str(n) for n in ns]); ax.minorticks_off(); ax.grid(axis='y',alpha=.25); ax.set_axisbelow(True)
def legend(fig,ax,ncol=3):
    h,l=ax.get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=ncol,frameon=False,fontsize=9)
def plot2(ax,sc,metric,baseline=True):
    for k,(label,c,m,ls) in styles.items():
        g=S[(S.scenario==sc)&(S.kind==k)].set_index('N').loc[NS]; med=g[f'{metric}_median']; lo=g[f'{metric}_q1']; hi=g[f'{metric}_q3']; ax.errorbar(NS,med,yerr=[med-lo,hi-med],color=c,marker=m,ls=ls,capsize=2.5,lw=1.4,ms=4,label=label)
    val=P.loc[sc,metric]
    if baseline and val>0: ax.axhline(val,color='#555555',ls=':',lw=1.4,label='Physics-only')
    fmt(ax); ax.set_yscale('log'); ax.set_xlabel('Training samples (N)')
fig,axs=plt.subplots(1,3,figsize=(8.8,3.0),sharey=True)
for j,ax in enumerate(axs):
    sc=f'S{j+1}'; ns=[20,100,500]
    for lam,k in [(0.,'nn'),(1.,'pinn')]:
        label,c,m,ls=styles[k]; vals=np.array([pend[sc,n,lam] for n in ns]); ax.errorbar(ns,vals[:,0],yerr=vals[:,1],label=label,color=c,marker=m,ls=ls,lw=1.4,ms=4,capsize=3)
    ax.axhline(pb[sc],color='#555555',ls=':',label='Physics-only'); fmt(ax,ns); ax.set_ylim(-.015,.65); ax.set_title(f'({chr(97+j)}) {TITLES[j]}'); ax.set_xlabel('Training samples (N)')
axs[0].set_ylabel('Test torque RMSE (Nm)'); legend(fig,axs[0]); fig.subplots_adjust(left=.10,right=.98,bottom=.29,top=.89,wspace=.14); save(fig,'Figure_4_1_Pendulum')
fig,axs=plt.subplots(1,2,figsize=(8.4,3.5),sharey=True)
for ax,metric,title in zip(axs,['iid','ood'],['(a) IID','(b) Expanded-domain OOD']): plot2(ax,SC[0],metric); ax.set_title(title); ax.set_ylim(.001,30)
axs[0].set_ylabel('Torque RMSE (Nm)'); legend(fig,axs[0]); fig.subplots_adjust(left=.12,right=.98,bottom=.29,top=.89,wspace=.13); save(fig,'Figure_4_2_2R_Exact_Physics')
fig,axs=plt.subplots(2,2,figsize=(8.4,5.8),sharey=True)
for i,sc in enumerate(SC[1:]):
    for j,metric in enumerate(['iid','ood']):
        ax=axs[i,j]; plot2(ax,sc,metric); ax.set_title(f'{TITLES[i+1]} – {metric.upper()}'); ax.set_ylim(.001,30)
    axs[i,0].set_ylabel('Torque RMSE (Nm)')
legend(fig,axs[0,0]); fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.92,hspace=.48,wspace=.13); save(fig,'Figure_4_3_2R_Mismatch')
fig,axs=plt.subplots(1,3,figsize=(8.8,3.2),sharey=True)
for sc,ax,title in zip(SC,axs,TITLES):
    for n,c,m in zip(NS,['#0072B2','#009E73','#D55E00'],['o','^','s']):
        g=A[(A.scenario==sc)&(A.kind=='pinn')&(A.N==n)].groupby('lam').iid.median(); ax.plot(g.index,g.values,marker=m,color=c,label=f'N = {n}',lw=1.4,ms=4)
        lam=L[(L.scenario==sc)&(L.N==n)].lam.iloc[0]; ax.scatter(lam,g.loc[lam],s=80,facecolors='none',edgecolors=c,lw=1.2)
    fmt(ax,[.01,.1,1,10]); ax.set_yscale('log'); ax.set_ylim(.15,6); ax.set_title(title); ax.set_xlabel('Physics-loss weight')
axs[0].set_ylabel('Median IID RMSE (Nm)'); legend(fig,axs[0]); fig.subplots_adjust(left=.11,right=.98,bottom=.29,top=.88,wspace=.14); save(fig,'Figure_4_4_Lambda_Sensitivity')
fig,axs=plt.subplots(2,3,figsize=(9.1,5.5),sharey=True)
for j,sc in enumerate(SC):
    for i,metric in enumerate(['cl_nom','cl_low']):
        ax=axs[i,j]; plot2(ax,sc,metric); ax.set_title(f'{TITLES[j]} – '+('nominal' if i==0 else 'reduced')); ax.set_ylim(.00007,.5)
    
for ax in axs[:,0]: ax.set_ylabel('Position RMSE (rad)')
legend(fig,axs[0,0]); fig.subplots_adjust(left=.11,right=.98,bottom=.18,top=.92,hspace=.5,wspace=.17); save(fig,'Figure_4_5_Closed_Loop')
# 6-DOF and diagnostic tables are retained rather than generating redundant figures.
print('Saved plots and summary CSVs to',OUT)
