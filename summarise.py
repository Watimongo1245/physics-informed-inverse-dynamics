"""Rebuild tables and figures from the separate replays, retaining originals unchanged."""
from pathlib import Path
import os,json,re
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
out=R/os.environ.get('RESULTS','rerun')
out.mkdir(exist_ok=True,parents=True)
C=['#28567E','#B54A21','#06786B','#965C90','#484550','#9B7414']
def save(fig,f):
    fig.tight_layout(pad=1.5)
    fig.savefig(out/f,bbox_inches='tight',dpi=170)
    plt.close(fig)
def tab(df,f): df.to_csv(out/f,index=False,float_format='%.12g')
def pendulum():
    if not (out/'pendulum.csv').exists():return
    df=pd.read_csv(out/'pendulum.csv')
    if len(df)!=90 or df.duplicated(['scenario','N','lam','seed']).any():
        print('Pending pendulum replays',len(df),'/ 90');return
    z=json.loads(next(R.glob('phase1*.ipynb')).read_text(encoding='utf-8'))
    txt=''.join(''.join(o.get('text',[])) for c in z['cells'] for o in c.get('outputs',[]) if o.get('output_type')=='stream')
    stats=[]
    fig,axs=plt.subplots(1,3,figsize=(11.5,4.1))
    for ax,(sc,g) in zip(axs,df.groupby('scenario')):
        for (n,l),b in g.groupby(['N','lam']):
            assert sorted(b.seed)==list(range(5))
            b=b.sort_values('seed')
            y=b.test_rmse.values
            x=[20,100,500].index(n)
            u=0 if l==0 else 1
            xx=x-.16+.32*u
            ax.scatter(xx+np.linspace(-.071,.071,5),y,color=C[u],s=20,label=['MLP','PINN'][u] if x==0 else None,alpha=.86)
            ax.hlines(y.mean(),xx-.115,xx+.115,color=C[u],linewidth=2)
            m=re.search(re.escape(sc)+r'\s+'+str(n)+r'\s+lam\s+'+str(float(l))+r'\s+RMSE\s+([.\d]+)\s+\+-\s+([.\d]+)',txt)
            assert m,(sc,n,l)
            stats.append(dict(scenario=sc,N=n,lam=l,archived_mean=float(m[1]),archived_sd=float(m[2]),rerun_mean=y.mean(),rerun_sd=y.std(),rerun_median=np.median(y)))
        ax.set(xticks=[0,1,2],xticklabels=['20','100','500'],xlabel='Empirical observations',title=sc)
        ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0)
    axs[0].set_ylabel('Test torque RMSE (N·m)')
    axs[0].legend(frameon=False);fig.suptitle('Pendulum rerun  |  Five seeds per model and sample size, with means shown by bars')
    save(fig,'pendulum_seeds.png');tab(pd.DataFrame(stats),'pendulum_comparison.csv')
def spatial():
    if not (out/'spatial_scores.csv').exists():return
    z=pd.read_csv(out/'spatial_scores.csv')
    if (out/'spatial_networks.csv').exists():z=pd.concat([z,pd.read_csv(out/'spatial_networks.csv')])
    ks=['scenario','N','seed','model']
    old=pd.read_csv(R/'sweep_6dof_iid.csv')
    g=z.merge(old[ks+['iid_rmse','ood_rmse']],on=ks,suffixes=('','_archive'),validate='1:1')
    assert len(g)==len(z)
    assert np.allclose(g.ood_rmse**2,(g.strict**2*g.strict_n+g.overlap**2*(500-g.strict_n))/500,rtol=1e-5)
    g['iid_abs_difference']=(g.iid_rmse-g.iid_rmse_archive).abs()
    g['ood_abs_difference']=(g.ood_rmse-g.ood_rmse_archive).abs()
    tab(g.sort_values(ks),'spatial_comparison.csv')
    b=g.groupby(['scenario','N','model']).agg(seeds=('seed','size'),strict_median=('strict','median'),overlap_median=('overlap','median'),expanded_median=('ood_rmse','median'),original_expanded_median=('ood_rmse_archive','median')).reset_index()
    tab(b[b.seeds==5],'spatial_domains.csv')
    coef=pd.read_csv(out/'spatial_coefficients.csv')
    z=[]
    for (sc,n,j),d in coef.groupby(['scenario','N','joint']):
        for k in ['masses','viscous_friction','coulomb_friction']:
            a=d[k+'_fit'];tr=d[k+'_true'].iloc[0]
            z.append(dict(scenario=sc,N=n,joint=j,parameter=k,true=tr,q1=a.quantile(.25),median=a.median(),q3=a.quantile(.75),max_abs_error=(a-tr).abs().max(),negative_fits=(a<0).sum()))
    tab(pd.DataFrame(z),'spatial_parameters.csv')
def plots():
    if not (out/'training_trace.csv').exists():return
    data=pd.read_csv(out/'training_trace.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.9))
    for i,(k,label) in enumerate([('nn','MLP'),('pinn','PINN'),('res','ResNN')]):
        g=data[data.kind==k]
        ax[0].semilogy(g.step,g.data_mse,color=C[i],label=label)
        if k=='pinn':
            ax[0].semilogy(g.step,g.nominal_mse,ls='--',color=C[1],label='PINN nominal')
            ax[1].plot(g.step,g.gradient_cosine,color=C[1])
    ax[1].axhline(0,color='grey',lw=.8)
    ax[0].legend(fontsize=8,frameon=False)
    ax[0].set_ylabel('Mean squared torque error (N·m)²')
    ax[1].set_ylabel('Cosine of data and nominal gradients')
    for a in ax:a.set_xlabel('Update (before step)');a.grid(alpha=.17);a.spines[['top','right']].set_visible(False)
    fig.suptitle('Omitted friction  |  2R, N = 50, seed 0, PINN weight 10')
    save(fig,'training_trace.png')
def neural():
    tracks=out/'control_by_fit.csv'
    est=[json.loads(f.read_text(encoding='utf-8')) for f in sorted((out/'fits').glob('*.json'))]
    if not est:return
    d=pd.DataFrame(est)
    ks=['scenario','N','kind','seed','lam']
    old=pd.read_csv(R/'sweep_results_merged.csv')
    original=pd.read_csv(R/'derived/selected_weights.csv')
    assert not d.duplicated(ks+['ncol']).any()
    assert np.allclose(d.ood**2,(d.strict**2*1766+d.overlap**2*234)/2000)
    a=d[d.ncol==2000].merge(old[ks+['iid','ood','traj','val']],on=ks,suffixes=('','_archive'),validate='1:1')
    for k in ['iid','ood','traj']:a[k+'_delta']=a[k]-a[k+'_archive']
    tab(a,'neural_comparison.csv')
    small=d[d.ncol==500]
    if len(small):
        m=small.merge(a[ks+['iid','ood','val','strict','overlap']],on=ks,suffixes=('_500','_2000'),validate='1:1')
        tab(m,'target_count.csv')
    sweeps=[];decisions=[]
    for (sc,n),g in a[a.kind=='pinn'].groupby(['scenario','N']):
        if len(g)!=20:continue
        assert all(sorted(b.seed)==list(range(5)) for k,b in g.groupby('lam'))
        b=g.groupby('lam')[['val','iid','ood','traj','strict','overlap']].median().sort_values('val')
        assert sorted(b.index)==[.01,.1,1.,10.]
        prev=float(original[(original.scenario==sc)&(original.N==n)].lam.iloc[0])
        chosen=b.index[0]
        for k,v in b.iterrows():sweeps.append(dict(scenario=sc,N=n,lam=k,chosen=k==chosen,**v.to_dict()))
        h=old[(old.kind=='pinn')&(old.scenario==sc)&(old.N==n)&(old.lam==prev)]
        decisions.append(dict(scenario=sc,N=n,archived_weight=prev,fixed_weight=chosen,weight_changed=prev!=chosen,validation_gap=b.val.iloc[1]-b.val.iloc[0],original_iid=h.iid.median(),fixed_iid=b.iid.iloc[0],original_expanded=h.ood.median(),fixed_expanded=b.ood.iloc[0],original_trajectory=h.traj.median(),fixed_trajectory=b.traj.iloc[0]))
    if not decisions:return
    tab(pd.DataFrame(sweeps),'fixed_validation.csv')
    dec=pd.DataFrame(decisions);tab(dec,'table_impact.csv')
    print(dec[['scenario','N','archived_weight','fixed_weight','validation_gap']].to_string(index=False))
    if not tracks.exists():return
    ct=pd.read_csv(tracks)
    assert not ct.duplicated(['key','gain']).any()
    ct['clipped']=ct.saturation_step_fraction.gt(0)
    ct['abs_delta']=(ct.uncapped_rmse_rad-ct.archived).abs()
    ct=ct.merge(dec[['scenario','N','fixed_weight','archived_weight']],how='left',on=['scenario','N'])
    ct['original_primary']=(ct.kind!='pinn')|(ct.lam==ct.archived_weight)
    ct['fixed_primary']=(ct.kind!='pinn')|(ct.lam==ct.fixed_weight)
    tab(ct,'control_comparison.csv')
    agg=ct.groupby(['scenario','N','kind','lam','gain']).agg(runs=('kind','size'),nonfinite=('nonfinite','sum'),clipped_runs=('clipped','sum'),largest_fraction=('saturation_step_fraction','max'),peak_command=('peak_command_nm','max'),peak_error=('peak_abs_position_error_rad','max'),rmse_median=('uncapped_rmse_rad','median'),max_abs_delta=('abs_delta','max')).reset_index()
    tab(agg,'control_summary.csv')
    z=ct[ct.fixed_primary & ct.nonfinite.eq(False)]
    if not len(z):return
    fig,axs=plt.subplots(1,3,figsize=(12,4.1),sharey=True)
    order=['phys','nn','pinn','res','sysid5','sysid5f']
    for ax,(sc,g) in zip(axs,z.groupby('scenario')):
        for i,k in enumerate(order):
            b=g[g.kind==k]
            if not len(b):continue
            xx=np.linspace(i-.18,i+.18,len(b))
            ax.scatter(xx,b.peak_command_nm,s=9,color=C[i])
        ax.axhline(100,ls='--',color='#9F3737',lw=1)
        ax.set(title=sc,xticks=range(6),xticklabels=['Physics','MLP','PINN','ResNN','SysID5','SysID5f'])
        ax.tick_params(axis='x',rotation=35,labelsize=8);ax.grid(axis='y',alpha=.23);ax.set_ylim(bottom=0)
    axs[0].set_ylabel('Maximum absolute raw command (N·m)')
    fig.suptitle('2R tracking checks  |  One point per rollout, with the 100 N·m limit dashed')
    save(fig,'peak_torque.png')
    fig,axs=plt.subplots(1,3,figsize=(12,4.1))
    for a,k,yl in zip(axs,['peak_abs_position_error_rad','saturation_step_fraction','uncapped_rmse_rad'],['Peak error (rad)','Fraction of clipped steps','Uncapped tracking RMSE (rad)']):
        for i,kind in enumerate(order):
            b=z[z.kind==kind]
            if len(b):a.scatter(np.linspace(i-.18,i+.18,len(b)),b[k],s=9,color=C[i])
        a.set(ylabel=yl,xticks=range(6),xticklabels=['Physics','MLP','PINN','ResNN','SysID5','SysID5f'])
        a.tick_params(axis='x',rotation=35,labelsize=8);a.grid(axis='y',alpha=.23)
    fig.suptitle('2R tracking checks  |  Both gains, finite rollouts, fixed-validation choices')
    save(fig,'tracking_checks.png')
if __name__=='__main__':
    pendulum();spatial();plots();neural()
