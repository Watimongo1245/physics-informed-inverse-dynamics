"""Separate 6-axis identification replay. Uses the archived runner's data generation and objective.
Record each optimisation call, its final gradient and a separate extrapolation assessment."""
from pathlib import Path
import sys,os,time
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'validation'))
from run_6dof_experiments import (make_plant_for_scenario,generate_dataset,NOMINAL_MASSES)
from rnea_6dof import DifferentiableRNEA6DOF
import torch,numpy as np,pandas as pd
torch.set_num_threads(1)
out=R/os.environ.get('RESULTS','rerun')
out.mkdir(parents=True,exist_ok=True)
dtype=torch.float32
def iid(n,seed):
    g=torch.Generator().manual_seed(seed+5000)
    return tuple((torch.rand((n,6),generator=g,dtype=dtype)*2-1)*s for s in [1.6,1.8,2.5])
def run():
    results=[];perf=[];pars=[]
    for sc in ['6D_friction','6D_mass+20']:
        for N in [200,1000]:
            for seed in range(5):
                rep=dict(scenario=sc,N=N,seed=seed)
                tp=make_plant_for_scenario(sc,dtype)
                nom=DifferentiableRNEA6DOF(masses=NOMINAL_MASSES,dtype=dtype)
                torch.manual_seed(seed)
                X=iid(N,seed)
                with torch.no_grad():y=tp(*X)
                y+=0.1*torch.randn(y.shape,generator=torch.Generator().manual_seed(seed+1),dtype=dtype)
                scale=y.std(0,keepdim=True).clamp_min(.5)
                mod=DifferentiableRNEA6DOF(masses=NOMINAL_MASSES,learnable_params=True,dtype=dtype)
                opt=torch.optim.LBFGS(mod.parameters(),lr=1.,max_iter=200,line_search_fn='strong_wolfe')
                def closure():
                    opt.zero_grad()
                    loss=(((mod(*X)-y)/scale)**2).mean()
                    loss.backward()
                    return loss
                for call in (1,2):
                    t=time.perf_counter()
                    initial=opt.step(closure)
                    secs=time.perf_counter()-t
                    loss=float(closure().detach())
                    grad=float(torch.cat([p.grad.reshape(-1) for p in mod.parameters()]).abs().max())
                    st=opt.state[next(mod.parameters())]
                    results.append(dict(**rep,call=call,initial=float(initial.detach()),final=loss,grad_inf=grad,grad_met=grad<=1e-7,
                        total_iterations=st['n_iter'],total_func_evals=st['func_evals'],wall_s=secs))
                with torch.no_grad():
                    for j in range(6):
                        pars.append(dict(**rep,joint=j+1,**{k+label:float(getattr(obj,k)[j]) for k in ('masses','viscous_friction','coulomb_friction') for label,obj in [('_true',tp),('_fit',mod)]}))
                    z=iid(1000,seed+999)
                    q,w,a,tau=generate_dataset(tp,500,seed+202,True)
                    mask=((q.abs()>1.6)|(w.abs()>1.8)|(a.abs()>2.5)).any(dim=1)
                    for label,m in [('Physics-only',nom),('Diff-SysID',mod)]:
                        err=(m(q,w,a)-tau).square()
                        perf.append(dict(**rep,model=label,iid_rmse=float((m(*z)-tp(*z)).square().mean().sqrt()),ood_rmse=float(err.mean().sqrt()),
                            strict_n=int(mask.sum()),strict=float(err[mask].mean().sqrt()),overlap=float(err[~mask].mean().sqrt())))
                print(rep,loss,grad,flush=True)
                for file,rows in [('optimiser',results),('coefficients',pars),('scores',perf)]:
                    pd.DataFrame(rows).to_csv(out/f'spatial_{file}.csv',index=False)
if __name__=='__main__':run()
