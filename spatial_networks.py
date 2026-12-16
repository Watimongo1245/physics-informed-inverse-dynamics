"""Instrument the archived 6-axis neural fitting loop and compute strict outside-domain scores.
Calls the original function definition without executing the batch runner or writing in sweeps/."""
import os,sys,ast,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from check_spatial import R,iid,out,dtype,generate_dataset,make_plant_for_scenario,NOMINAL_MASSES,DifferentiableRNEA6DOF
from run_6dof_experiments import sample_collocation_points,DynamicsMLP
STEPS=2500
src=ast.parse((R/'validation/run_6dof_iid.py').read_text(encoding='utf-8'))
fn=next(node for node in src.body if isinstance(node,ast.FunctionDef) and node.name=='fit_net')
exec(compile(ast.Module(body=[fn],type_ignores=[]),'run_6dof_iid.py','exec'))
def run():
    dest=out/'spatial_networks.csv'
    done=set()
    if dest.exists():
        df=pd.read_csv(dest);done=set(zip(df.scenario,df.N,df.seed,df.model))
    for sc in ['6D_friction','6D_mass+20']:
        for N in [200,1000]:
            if os.environ.get("FIRST_SPATIAL")=="1" and (N!=200 or sc!="6D_friction"):continue
            for seed in range(5):
                tp=make_plant_for_scenario(sc,dtype)
                nom=DifferentiableRNEA6DOF(masses=NOMINAL_MASSES,dtype=dtype)
                torch.manual_seed(seed)
                x=iid(N,seed);xc=sample_collocation_points(2000,seed,dtype)
                with torch.no_grad():
                    y=tp(*x)+.1*torch.randn((N,6),generator=torch.Generator().manual_seed(seed+1),dtype=dtype)
                    z=nom(*x);zc=nom(*xc);scale=y.std(0,keepdim=True).clamp_min(.5)
                    xi=iid(1000,seed+999);q,w,a,tau=generate_dataset(tp,500,seed+202,True)
                    mask=((q.abs()>1.6)|(w.abs()>1.8)|(a.abs()>2.5)).any(1)
                for name,k,l in [('NN','nn',0.),('Res','res',0.)]+[(f'PINN_lam{l}','pinn',l) for l in [.01,.1,1.]]:
                    if (sc,N,seed,name) in done:continue
                    torch.manual_seed(seed)
                    net=fit_net(k,l,*x,y,z,scale,*xc,zc)
                    def pred(*v):
                        return net(*v)+nom(*v) if k=='res' else net(*v)
                    with torch.no_grad():
                        err=(pred(q,w,a)-tau).square()
                        rec=dict(scenario=sc,N=N,seed=seed,model=name,iid_rmse=float((pred(*xi)-tp(*xi)).square().mean().sqrt()),ood_rmse=float(err.mean().sqrt()),strict_n=int(mask.sum()),strict=float(err[mask].mean().sqrt()),overlap=float(err[~mask].mean().sqrt()))
                    pd.DataFrame([rec]).to_csv(dest,mode='a',header=not dest.exists(),index=False)
                    print(sc,N,seed,name,rec['iid_rmse'],flush=True)
if __name__=='__main__':run()
