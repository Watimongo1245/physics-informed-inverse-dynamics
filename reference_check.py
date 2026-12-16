"""Sensitivity of 2R tracking to movement duration and initial error. S3, N=50.
The held position remains unchanged after the move. 3 s total, 2 ms integration."""
from control_checks import *
def check(pred,c,kp,kd,duration,offset):
    x0=np.array([-np.pi/2,0.]);goal=np.array([0.,-np.pi/2])
    state=np.r_[x0+np.array([offset,-offset]),0.,0.]
    err=[];peak=0.;clipped=0
    for j in range(1500):
        q,w,a=r.quintic(j*.002,duration,x0,goal)
        e=q-state[:2];u=a+kp*e+kd*(w-state[2:])
        with torch.no_grad():raw=pred(*[torch.tensor(v[None]) for v in (state[:2],state[2:],u)]).numpy()[0]
        if not np.isfinite(raw).all():break
        peak=max(peak,float(np.abs(raw).max()));clipped+=int((np.abs(raw)>100).any())
        state=r.rk4_step(state,np.clip(raw,-100,100),.002,c['p_true'],0.,c['coul'])
        if not np.isfinite(state).all():break
        err.append(e)
    ok=len(err)==1500
    return dict(completed=len(err),nonfinite=not ok,peak_command_nm=peak,clipped_steps=clipped,
       rmse_rad=float(np.sqrt(np.mean(np.array(err)**2))) if ok else np.nan)
def run_checks():
    sc=list(r.SCEN)[2];c=r.SCEN[sc]
    rows=[]
    for k,l in [('nn',0.),('res',0.),('pinn',10.)]:
        for seed in range(5):
            model=load_model(out/'fits'/f'S3_50_{k}_{l}_{seed}_2000.npz',k,c)
            for gain,kp,kd in [('nom',100.,20.),('low',25.,10.)]:
                for name,t,b in [('standard',2.,0.),('faster',1.25,0.),('displaced',2.,.05)]:
                    rows.append(dict(kind=k,seed=seed,gain=gain,setting=name,duration_s=t,initial_offset_rad=b,**check(model,c,kp,kd,t,b)))
    df=pd.DataFrame(rows)
    ref=pd.read_csv(out/'control_by_fit.csv')
    ref=ref[(ref.scenario==sc)&(ref.N==50)&((ref.kind.isin(['nn','res']))|((ref.kind=='pinn')&(ref.lam==10.)))]
    a=df[df.setting=='standard'].merge(ref,on=['kind','gain','seed'],validate='1:1')
    assert len(a)==30 and np.allclose(a.rmse_rad,a.uncapped_rmse_rad)
    df.to_csv(out/'reference_sensitivity.csv',index=False)
    s=df.groupby(['gain','setting','kind']).agg(median=('rmse_rad','median'),peak=('peak_command_nm','max'),max_clipped_steps=('clipped_steps','max'),failures=('nonfinite','sum')).reset_index()
    s.to_csv(out/'reference_medians.csv',index=False)
    print(s.to_string(index=False))
if __name__=='__main__':run_checks()
