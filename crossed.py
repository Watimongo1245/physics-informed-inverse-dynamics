"""Separate training- and test-draw variation for the replayed spatial identification models.
At each draw of one factor, vary the other factor over all five seeds."""
from check_spatial import *
from run_6dof_experiments import generate_dataset
def variability():
    co=pd.read_csv(out/'spatial_coefficients.csv')
    vals=[];spread=[]
    with torch.no_grad():
        for (sc,n),frame in co.groupby(['scenario','N']):
            tp=make_plant_for_scenario(sc,dtype)
            for s,cf in frame.groupby('seed'):
                cf=cf.sort_values('joint')
                mod=DifferentiableRNEA6DOF(masses=cf.masses_fit.tolist(),viscous_friction=cf.viscous_friction_fit.tolist(),coulomb_friction=cf.coulomb_friction_fit.tolist(),dtype=dtype)
                for test in range(5):
                    xi=iid(1000,test+999)
                    measurements={'iid':(*xi,tp(*xi)),'standard':generate_dataset(tp,500,test+101,False),'expanded':generate_dataset(tp,500,test+202,True)}
                    for k,x in measurements.items():
                        rmse=float((mod(*x[:3])-x[3]).square().mean().sqrt())
                        vals.append(dict(scenario=sc,N=n,train_seed=s,test_seed=test,dataset=k,rmse=rmse))
    f=pd.DataFrame(vals)
    f.to_csv(out/'crossed_scores.csv',index=False)
    for (sc,n,k),g in f.groupby(['scenario','N','dataset']):
        for vary,fixed in [('train_seed','test_seed'),('test_seed','train_seed')]:
            sd=g.groupby(fixed).rmse.std(ddof=0)
            spread.append(dict(scenario=sc,N=n,dataset=k,varied=vary,median_conditional_sd=sd.median(),min_conditional_sd=sd.min(),max_conditional_sd=sd.max()))
    pd.DataFrame(spread).to_csv(out/'crossed_spread.csv',index=False)
    print(pd.DataFrame(spread).query("scenario=='6D_friction' and N==1000 and dataset=='iid'"))
if __name__=='__main__':variability()
