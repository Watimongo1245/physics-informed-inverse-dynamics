"""Supplementary controller instrumentation, using archived 2R physics and stored SysID coefficients.
Optional neural replay is intentionally separate. Original CSVs never overwritten."""
from pathlib import Path
import numpy as np, pandas as pd, torch
import sweep_run as r, sweep_sysid as s
ROOT=Path(__file__).resolve().parent

def instrument(pred,sc,kp,kd,dt):
    q0=np.array([-np.pi/2,0.]);q1=np.array([0.,-np.pi/2]);state=np.r_[q0,0,0];err=[];peak=0.;sat=0;nonfinite=False;steps=round(3/dt)
    for k in range(steps):
        qd,qd1,qd2=r.quintic(k*dt,2.,q0,q1);e=qd-state[:2];u=qd2+kp*e+kd*(qd1-state[2:]);err.append(e)
        with torch.no_grad():tau=pred(*[torch.tensor(v[None]) for v in (state[:2],state[2:],u)]).numpy()[0]
        if not np.isfinite(tau).all() or not np.isfinite(state).all():nonfinite=True;break
        peak=max(peak,float(np.max(abs(tau))));sat+=int((abs(tau)>100).any());state=r.rk4_step(state,np.clip(tau,-100,100),dt,sc['p_true'],0,sc['coul'])
    nonfinite=nonfinite or not np.isfinite(state).all();completed=len(err) if not nonfinite else len(err)-1
    return dict(dt=dt,steps=steps,completed_steps=completed,nonfinite=nonfinite,saturation_step_fraction=sat/steps if not nonfinite else np.nan,peak_command_nm=peak,peak_abs_position_error_rad=float(np.max(np.abs(err))),uncapped_rmse_rad=float(np.sqrt(np.mean(np.array(err)**2))) if not nonfinite else np.nan)

if __name__=='__main__':
    p=pd.read_csv(ROOT/'sysid_params.csv');old=pd.read_csv(ROOT/'sweep_sysid.csv');base=pd.read_csv(ROOT/'sweep_results_merged.csv');rows=[]
    for sc,config in r.SCEN.items():
        preds=[('physics',0,-1,lambda th,w,a:r.tau_phys_t(th,w,a,config['p_model']))]
        for _,row in p[(p.scenario==sc)&(p.N==50)&(p.seed==0)].iterrows():
            fr=row.kind=='sysid5f';beta=torch.tensor(row[[f'p{i}' for i in range(9 if fr else 5)]].to_numpy(dtype=float)).reshape(-1,1)
            preds.append((row.kind,50,0,lambda th,w,a,fr=fr,beta=beta:(s.regressor(th,w,a,fr)@beta).squeeze(-1)))
        for kind,N,seed,pred in preds:
            for gain,kp,kd in [('nom',100.,20.),('low',25.,10.)]:
                for dt in [.001,.002,.004]:
                    a=instrument(pred,config,kp,kd,dt)
                    orig=base[(base.scenario==sc)&(base.kind=='phys')] if kind=='physics' else old[(old.scenario==sc)&(old.kind==kind)&(old.N==N)&(old.seed==seed)]
                    rows.append(dict(scenario=sc,model=kind,N=N,seed=seed,gain=gain,archived_2ms_rmse=float(orig['cl_'+gain].iloc[0]),**a))
    out=pd.DataFrame(rows);out.to_csv(ROOT/'derived/2r_control_analytic_sysid_timestep.csv',index=False)
    v=out[out.dt==.002];print('2 ms agreement max abs:',(v.uncapped_rmse_rad-v.archived_2ms_rmse).abs().max());print('Maximum command:',out.peak_command_nm.max(),'saturation:',out.saturation_step_fraction.max(),'nonfinite:',out.nonfinite.sum())
