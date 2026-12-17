"""Check the combined Linux and Windows results against the archived logs. No model fitting.
Run python audit_completion.py. Add --export to recreate the supplementary tables in rebuilt/.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
def read(name, folder='completed'):
    return pd.read_csv(root/folder/(name+'.csv'))
def same(a,b,rtol=2e-9,atol=2e-10):
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,equal_nan=True)
def check(test,msg):
    if not test: raise ValueError(msg)
def compare(a,b,key,fields=None):
    u,v=(t.set_index(key,verify_integrity=True).sort_index() for t in (a,b))
    check(u.index.equals(v.index),'Mismatched record keys: '+str(key))
    for k in fields or u.columns:
        if u[k].dtype=='object':check(u[k].equals(v[k]),k)
        else:same(u[k],v[k])
def preserved(new,old,key):
    check(len(old)==len(new),'Baseline count')
    compare(new,old,key)
def export(df,name):
    if '--export' in sys.argv:
        base=root/'rebuilt'
        base.mkdir(exist_ok=True)
        df.to_csv(base/(name+'.csv'),index=False,float_format='%.12g')

for i in [1,2,3]:
    name='S%d_validation.npz'%i
    check((root/'completed'/name).read_bytes()==(root/'recheck'/name).read_bytes(),name)
    with np.load(root/'completed'/name,allow_pickle=False) as ar:
        check(int(ar['noise_seed'])==20261215,'noise seed')
        for k in ['q','w','a','tau']:
            check(ar[k].shape==(300,2) and np.isfinite(ar[k]).all(),'validation array')
print('All three validation files match their respective originals. Each contains 300 states with two torque components per state.')
K=['scenario','N','kind','seed','lam']
hist=pd.concat([read('sweep_results_merged','.'),read('sweep_sysid','.')],ignore_index=True)
net=read('neural_comparison')
check(len(net)==270 and (net.ncol==2000).all(),'2R fit coverage')
check(np.isfinite(net[['val','iid','traj','ood','overlap','strict']]).all().all(),'Non-finite score')
base=hist[hist.kind.isin(['nn','pinn','res'])]
fields=['iid','traj','val','ood']
compare(base[K+fields],net[K+[k+'_archive' for k in fields]].rename(columns={k+'_archive':k for k in fields}),K)
preserved(net[net.N==50],read('neural_comparison','recheck'),K)
same(net.ood**2,(1766*net.strict**2+234*net.overlap**2)/2000)
for k in ['iid','traj','ood']:same(net[k+'_delta'],net[k]-net[k+'_archive'])
P=net[net.kind=='pinn']
G=['scenario','N']
L=G+['lam']
scores=P.groupby(L,as_index=False)[fields+['strict','overlap']].median()
check(len(scores)==36 and P.groupby(L).seed.apply(lambda x: sorted(x)==list(range(5))).all(),'Missing weight or seed')
scores['chosen']=scores.val==scores.groupby(G).val.transform('min')
compare(scores,read('fixed_validation'),L)
decisions=[]
for (sc,n),g in scores.groupby(G):
    check(set(g.lam)=={.01,.1,1.,10.},'weight grid')
    b=g.sort_values('val').iloc[0]
    a=base[(base.scenario==sc)&(base.N==n)&(base.kind=='pinn')].groupby('lam')[fields].median().sort_values('val')
    d=dict(scenario=sc,N=n,archived_weight=a.index[0],fixed_weight=b.lam,weight_changed=a.index[0]!=b.lam,validation_gap=np.diff(sorted(g.val))[0])
    for k,m in [('iid','iid'),('ood','expanded'),('traj','trajectory')]:
        d['original_'+m]=a[k].iloc[0];d['fixed_'+m]=b[k]
    decisions.append(d)
impact=pd.DataFrame(decisions)
compare(impact,read('table_impact'),G)
compare(read('selected_weights','derived')[L],impact.rename(columns={'archived_weight':'lam'}),L)
check(len(impact)==9 and not impact.weight_changed.any(),'Changed validation choices')
print('2R validation: all 180 PINN scores accounted for. Original choices retained in 9 of 9 cells.')
for k in ['iid','expanded','trajectory']:
    print('Largest absolute change in selected median',k,'RMSE (N m):',abs(impact['fixed_'+k]-impact['original_'+k]).max())
old=read('2r_strict_ood_analytic_sysid','derived').rename(columns={'model':'kind','outside_rmse':'strict','inside_rmse':'overlap','aggregate_rmse':'ood'})
old['lam']=0.;old.loc[old.kind=='physics',['kind','seed']]=['phys',0]
compare(hist[~hist.kind.isin(['nn','res','pinn'])][K+['ood']],old,K)
both=pd.concat([old,net],ignore_index=True)[K+['strict','overlap','ood']]
check(len(both)==363 and not both.duplicated(K).any(),'2R strict domain coverage')
same(both.ood**2,(1766*both.strict**2+234*both.overlap**2)/2000)
both=both.merge(impact[G+['fixed_weight']],how='left',on=G)
both['primary']=(both.kind!='pinn')|(both.lam==both.fixed_weight)
d2=both.groupby(G+['kind','lam','primary'],as_index=False).agg(fits=('seed','size'),outside_median=('strict','median'),inside_median=('overlap','median'),expanded_median=('ood','median'))
export(d2,'domains_2r')
print('2R expanded test: 363/363 splits reconciled with their aggregate scores.')
C=read('control_by_fit')
ck=K+['gain']
original=hist.melt(id_vars=K,value_vars=['cl_nom','cl_low'],var_name='gain',value_name='archived')
original.gain=original.gain.str[3:]
compare(original,C,ck)
preserved(C[(C.N<=50)|C.kind.str.startswith('sysid')],read('control_by_fit','recheck'),ck)
check(len(C)==726 and (C.dt==.002).all() and (C.steps==1500).all() and (C.completed_steps==1500).all(),'rollouts')
check(not C.nonfinite.any() and (C.saturation_step_fraction==0).all() and (C.peak_command_nm<100).all(),'saturation or nonfinite')
check((C.archived<10).all() and (C.uncapped_rmse_rad<10).all() and (C.peak_abs_position_error_rad>=C.uncapped_rmse_rad).all(),'tracking cap or peak')
C=C.merge(impact[G+['archived_weight','fixed_weight']],how='left',on=G)
C['abs_delta']=abs(C.archived-C.uncapped_rmse_rad)
C['clipped']=C.saturation_step_fraction>0
for tag,w in [('fixed','fixed_weight'),('original','archived_weight')]:
    C[tag+'_primary']=(C.kind!='pinn')|(C.lam==C[w])
compare(C,read('control_comparison'),ck)
group=G+['kind','lam','gain']
agg=C.groupby(group,as_index=False).agg(runs=('seed','size'),nonfinite=('nonfinite','sum'),clipped_runs=('clipped','sum'),largest_fraction=('saturation_step_fraction','max'),peak_command=('peak_command_nm','max'),peak_error=('peak_abs_position_error_rad','max'),rmse_median=('uncapped_rmse_rad','median'),max_abs_delta=('abs_delta','max'))
compare(agg,read('control_summary'),group)
print('Tracking: all 726 rollouts complete, zero clipping. Peak raw magnitude (N m):',C.peak_command_nm.max(),'Maximum absolute RMSE difference (rad):',C.abs_delta.max())
pair=C[C.fixed_primary & C.kind.isin(['pinn','nn'])].merge(net[K+['iid','traj']],on=K,validate='many_to_one')
pair=pair.pivot(index=G+['gain','seed'],columns='kind',values=['iid','traj','uncapped_rmse_rad'])
reversal=(pair.iid.pinn<pair.iid.nn)&(pair.uncapped_rmse_rad.pinn>pair.uncapped_rmse_rad.nn)
print('S3 N=50 paired IID/position reversals',reversal.loc['S3 coulomb2.0',50].groupby('gain').sum().to_dict())
S=read('spatial_comparison')
key=G+['model','seed']
check(len(S)==140 and len(read('spatial_networks'))==100,'6-DOF coverage')
compare(pd.concat([read('spatial_networks'),read('spatial_scores')]),S,key)
compare(read('sweep_6dof_iid','.')[key+['iid_rmse','ood_rmse']].rename(columns={'iid_rmse':'iid_rmse_archive','ood_rmse':'ood_rmse_archive'}),S,key)
preserved(S[(S.model.isin(['Diff-SysID','Physics-only']))|((S.scenario=='6D_friction')&(S.N==200))],read('spatial_comparison','recheck'),key)
cover=read('state_coverage','validation/supplementary_analysis').query("test=='OOD'").set_index('seed')
same(S.strict_n,S.seed.map(cover.any_outside))
check(cover.any_outside.sum()==866 and cover.states.sum()==2500,'spatial coverage')
same(S.ood_rmse**2,(S.strict_n*S.strict**2+(500-S.strict_n)*S.overlap**2)/500,rtol=1e-5)
for k in ('iid','ood'):same(S[k+'_abs_difference'],abs(S[k+'_rmse']-S[k+'_rmse_archive']))
sp=S.groupby(G+['model'],as_index=False).agg(seeds=('seed','size'),strict_median=('strict','median'),overlap_median=('overlap','median'),expanded_median=('ood_rmse','median'),original_expanded_median=('ood_rmse_archive','median'))
compare(sp,read('spatial_domains'),G+['model'])
check(len(sp)==28 and sp.seeds.eq(5).all(),'6-DOF groups')
print('6-DOF: 140/140 matched, all 28 median comparisons verified, 866/2500 outside states.')
print('Reported checks passed for the supplied numerical records. No model training was repeated by this audit.')

# Check the five paired subsets in Section 5.5, without selecting on test scores.
z=P[(P.scenario=='S3 coulomb2.0')&(P.N==1000)].pivot(index='seed',columns='lam',values=['strict','overlap'])
check(((z.overlap[.01]<z.overlap[10.]) & (z.strict[.01]>z.strict[10.])).sum()==5,'paired subsets')
print('S3 at N = 1000: reversal between the two subsets for all five paired seeds.')
if '--regenerate' in sys.argv:
    import torch
    sys.argv=sys.argv[:1] # The original sweep module reads a positional seed at import.
    import sweep_run as arm
    for i,cfg in enumerate(arm.SCEN.values(),1):
        q,w,a,_=arm.make_sets(cfg)['val']
        y=arm.tau_phys_t(q,w,a,cfg['p_true'],0.,cfg['coul'])+.1*torch.randn(300,2,generator=torch.Generator().manual_seed(20261215),dtype=torch.float64)
        with np.load(root/'completed'/f'S{i}_validation.npz',allow_pickle=False) as v:
            for name,b in [('q',q),('w',w),('a',a),('tau',y)]:same(v[name],b.numpy(),rtol=0,atol=1e-12)
    print('Regenerated all validation states and torques to an absolute tolerance of 1e-12.')
