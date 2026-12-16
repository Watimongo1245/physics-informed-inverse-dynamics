"""Independent verification of the archived UR5-inspired model (no training).
Run: python validate_6dof.py [--require-modern-robotics]
Reference: world-frame COM Jacobians, kinetic-energy mass matrix, potential
energy gradient and finite-difference Christoffel terms. No RNEA calls in
reference torque calculation. Optional independent Modern Robotics library.
"""
import argparse, csv, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import torch
from rnea_6dof import DifferentiableRNEA6DOF
from run_6dof_experiments import reference_trajectory

P = argparse.ArgumentParser()
P.add_argument('--require-modern-robotics', action='store_true')
P.add_argument('--out', default='validation_results')
args = P.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
RNG = np.random.default_rng(20261213)
Q = np.vstack([np.zeros(6), [.3,-.8,.6,-.4,.5,-.2], RNG.uniform(-1.6,1.6,(40,6))])
V = RNG.uniform(-1.8,1.8,Q.shape); A = RNG.uniform(-2.5,2.5,Q.shape)
zero = np.zeros_like(Q)
checks=[]; torque_rows=[]; inertia_rows=[]; ranges=[]; energy_rows=[]

def npv(x): return x.detach().cpu().numpy()
def t(x,dtype=torch.float64): return torch.as_tensor(x,dtype=dtype)
def check(name, value, limit, direction='<='):
    value=float(value); limit=float(limit)
    ok=np.isfinite(value) and (value<=limit if direction=='<=' else value>limit)
    checks.append(dict(test=name,value=value,criterion=direction,threshold=limit,status='PASS' if ok else 'FAIL'))
    print(f'{checks[-1]["status"]:4s} {name}: {value:.6g} ({direction} {limit:g})')
def skipped(name):
    checks.append(dict(test=name,value='',criterion='',threshold='',status='NOT RUN')); print('NOT RUN',name)
def save(name, rows):
    if rows:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def rot(axis,theta):
    c,s=np.cos(theta),np.sin(theta)
    R=np.array([[1,0,0],[0,c,-s],[0,s,c]]) if axis=='x' else np.array([[c,-s,0],[s,c,0],[0,0,1]])
    T=np.eye(4);T[:3,:3]=R;return T
def trans(axis,d):
    T=np.eye(4);T['xyz'.index(axis),3]=d;return T
def crossmat(x):
    a,b,c=x;return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])

class Reference:
    def __init__(self,plant):
        # Read model data only; do not call its transformation/dynamics functions.
        self.a,self.alpha,self.d,self.off,self.g,self.c,self.m,self.I,self.b,self.f = [npv(x).astype(float) for x in (plant.a,plant.alpha,plant.d,plant.theta_offset,plant.gravity,plant.coms,plant.masses,plant.unit_inertias,plant.viscous_friction,plant.coulomb_friction)]
        self.I=self.I*self.m[:,None,None]
    def local(self,q):
        # Craig MDH: Tx(a_{i-1}) Rx(alpha_{i-1}) Rz(theta_i) Tz(d_i)
        return [trans('x',a)@rot('x',al)@rot('z',qi+o)@trans('z',d) for a,al,qi,o,d in zip(self.a,self.alpha,q,self.off,self.d)]
    def fk(self,q):
        T=np.eye(4); frames=[]
        for H in self.local(q): T=T@H;frames.append(T.copy())
        return np.array(frames)
    def mass_potential_gravity(self,q):
        frames=self.fk(q); M=np.zeros((6,6)); U=0.; G=np.zeros(6)
        origins=frames[:,:3,3]; axes=frames[:,:3,2]
        for i,Ti in enumerate(frames):
            R=Ti[:3,:3]; p=origins[i]+R@self.c[i]
            Jv=np.zeros((3,6)); Jw=np.zeros((3,6))
            Jw[:,:i+1]=axes[:i+1].T
            Jv[:,:i+1]=np.cross(axes[:i+1],p-origins[:i+1]).T
            M+=self.m[i]*Jv.T@Jv+Jw.T@R@self.I[i]@R.T@Jw
            U-=self.m[i]*self.g@p
            G-=Jv.T@(self.m[i]*self.g)
        return M,U,G
    def tau(self,q,v,a,h=1e-5):
        M,_,G=self.mass_potential_gravity(q)
        # D[i,j,k] = derivative of M[i,j] with respect to q[k].
        D=np.empty((6,6,6))
        for k,e in enumerate(np.eye(6)):
            D[:,:,k]=(self.mass_potential_gravity(q+h*e)[0]-self.mass_potential_gravity(q-h*e)[0])/(2*h)
        C=np.einsum('ijk,j,k->i',D,v,v)-.5*np.einsum('jki,j,k->i',D,v,v)
        return M@a+C+G+self.b*v+self.f*np.tanh(v/.05)
    def mr_data(self):
        # Home frames, world screw axes and spatial inertia, built independently.
        frames=self.fk(np.zeros(6)); S=[]; G=[]
        for i,T in enumerate(frames):
            w=T[:3,2]; p=T[:3,3];S.append(np.r_[w,-np.cross(w,p)])
            C=crossmat(self.c[i]); m=self.m[i]
            G.append(np.block([[self.I[i]+m*C.T@C,m*C],[-m*C,m*np.eye(3)]]))
        return np.array(self.local(np.zeros(6))+[np.eye(4)]),np.array(G),np.array(S).T

# Match manufacturer STANDARD DH geometry, not an external physical calibration.
def ur5_standard(q):
    T=np.eye(4)
    for qi,a,al,d in zip(q,[0,-.425,-.39225,0,0,0],[np.pi/2,0,0,np.pi/2,-np.pi/2,0],[.089159,0,0,.10915,.09465,.0823]):
        T=T@rot('z',qi)@trans('z',d)@trans('x',a)@rot('x',al)
    return T

try: import modern_robotics as mr
except ImportError: mr=None
nom= DifferentiableRNEA6DOF(dtype=torch.float64)
ref=Reference(nom)
print('Nominal zero-pose flange transform:\n',ref.fk(np.zeros(6))[-1])
check('FK: MDH flange vs manufacturer standard DH (max element error)',max(np.max(np.abs(ref.fk(q)[-1]-ur5_standard(q))) for q in Q),1e-10)
X=npv(nom._joint_transforms(t(Q)))
xerr=[]; powerr=[]
for n,q in enumerate(Q):
    for i,H in enumerate(ref.local(q)):
        R=H[:3,:3];p=H[:3,3];w=RNG.normal(size=3);v=RNG.normal(size=3);tw=np.r_[w,v]
        explicit=np.r_[R.T@w,R.T@(v+np.cross(w,p))]
        xerr.append(np.max(np.abs(X[n,i]@tw-explicit)))
        # Independent parent wrench: rotate force/moment and shift moment arm.
        f=RNG.normal(size=6); fparent=np.r_[R@f[:3]+np.cross(p,R@f[3:]),R@f[3:]]
        powerr.append(max(np.max(np.abs(X[n,i].T@f-fparent)),abs(tw@fparent-explicit@f)))
check('Motion transform vs explicit rotation/origin shift',max(xerr),1e-10)
check('Force transform and power invariance',max(powerr),1e-10)

bv=[1.8,2.2,1.5,.8,.6,.3];fc=[1.2,1.5,1,.5,.4,.2]
for sc,mult,b,c in [('nominal',1,None,None),('mass+20',1.2,None,None),('friction',1,bv,fc)]:
    plant=DifferentiableRNEA6DOF(masses=(ref.m*mult).tolist(),viscous_friction=b,coulomb_friction=c,dtype=torch.float64)
    r=Reference(plant)
    for i,I in enumerate(r.I):
        ev=np.linalg.eigvalsh(I);margin=ev[0]+ev[1]-ev[2]
        inertia_rows.append(dict(scenario=sc,link=i+1,mass_kg=r.m[i],com_x_m=r.c[i,0],com_y_m=r.c[i,1],com_z_m=r.c[i,2],Ixx=I[0,0],Iyy=I[1,1],Izz=I[2,2],min_eig=ev[0],triangle_margin=margin))
    check(sc+' COM inertia minimum eigenvalue',min(np.linalg.eigvalsh(I).min() for I in r.I),0,'>')
    check(sc+' inertia triangle minimum margin',min(np.linalg.eigvalsh(I)[:2].sum()-np.linalg.eigvalsh(I)[2] for I in r.I),-1e-12,'>')
    M,h=plant.mass_matrix_and_bias(t(Q),t(V));M=npv(M)
    check(sc+' mass matrix symmetry',np.max(abs(M-M.transpose(0,2,1))),1e-10)
    check(sc+' mass matrix minimum eigenvalue',np.linalg.eigvalsh(M).min(),0,'>')
    check(sc+' independent mass matrix max error',np.max(abs(M-np.array([r.mass_potential_gravity(q)[0] for q in Q]))),1e-10)
    static=npv(plant(t(Q),t(zero),t(zero))); gs=np.array([r.mass_potential_gravity(q)[2] for q in Q]);
    fd=np.array([[(r.mass_potential_gravity(q+1e-5*e)[1]-r.mass_potential_gravity(q-1e-5*e)[1])/2e-5 for e in np.eye(6)] for q in Q])
    check(sc+' static gravity vs COM Jacobian',np.max(abs(static-gs)),1e-9)
    check(sc+' static gravity vs potential gradient',np.max(abs(static-fd)),1e-6)
    pred=npv(plant(t(Q),t(V),t(A))); target=np.array([r.tau(q,v,a) for q,v,a in zip(Q,V,A)])
    check(sc+' full dynamics vs independent Lagrange method (Nm)',np.max(abs(pred-target)),1e-6)
    check(sc+' full dynamics reference step-halving (Nm)',np.max(abs(target-np.array([r.tau(q,v,a,5e-6) for q,v,a in zip(Q,V,A)]))),1e-6)
    plant32=DifferentiableRNEA6DOF(masses=r.m.tolist(),viscous_friction=b,coulomb_friction=c,dtype=torch.float32)
    pred32=npv(plant32(t(Q,torch.float32),t(V,torch.float32),t(A,torch.float32)))
    check(sc+' float32 full dynamics vs float64 reference (Nm)',np.max(abs(pred32-target)),1e-3)
    if mr is not None:
        ml,gl,sl=r.mr_data(); ext=np.array([mr.InverseDynamics(q,v,a,r.g,np.zeros(6),ml,gl,sl)+r.b*v+r.f*np.tanh(v/.05) for q,v,a in zip(Q,V,A)])
        check(sc+' Modern Robotics independent library torque (Nm)',np.max(abs(pred-ext)),1e-9)
        check(sc+' Modern Robotics FK vs MDH',max(np.max(abs(mr.FKinSpace(r.fk(np.zeros(6))[-1],sl,q)-r.fk(q)[-1])) for q in Q),1e-9)
    else: skipped(sc+' Modern Robotics external-library comparison')
    for k in range(len(Q)):
        for j in range(6):
            torque_rows.append(dict(scenario=sc,state=k,joint=j+1,q_rad=Q[k,j],qd_rad_s=V[k,j],qdd_rad_s2=A[k,j],rnea_Nm=pred[k,j],reference_Nm=target[k,j],error_Nm=pred[k,j]-target[k,j],rnea32_Nm=pred32[k,j],gravity_rnea_Nm=static[k,j],gravity_reference_Nm=gs[k,j]))
    print(sc,'home gravity torques (Nm):',static[0])
# Direct energy check: frictionless, no applied torque, short trajectory.
for dt in [.004,.002,.001]:
    q=t(Q[1:2]); v=t([[.4,-.3,.5,-.2,.3,.1]]); E0=float(nom.total_energy(q,v)); peak=0.
    for _ in range(round(.2/dt)):
        q,v=nom.rk4_step(q,v,torch.zeros_like(q),dt=dt)
        peak=max(peak,abs(float(nom.total_energy(q,v))-E0))
    energy_rows.append(dict(dt_s=dt,duration_s=.2,initial_energy_J=E0,max_absolute_drift_J=peak))
    print('energy',dt,peak)
check('RK4 energy drift at dt=0.001 s (J)',energy_rows[-1]['max_absolute_drift_J'],1e-5)
# Evaluation-domain audit: reproduce exact reference trajectory and IID sampler.
# Do not import run_6dof_iid.py: it starts its sweep on import.
bounds=np.array([1.6,1.8,2.5]); grid=torch.linspace(0,10,500,dtype=torch.float32)
for seed in range(5):
    for label,offset,ood in [('ID trajectory',101,False),('OOD trajectory',202,True)]:
        states=np.array([npv(x) for x in reference_trajectory(grid,seed+offset,ood)])
        outside=np.abs(states)>bounds[:,None,None];anyout=outside.any(axis=(0,2))
        for k,name in enumerate(['q','qd','qdd']):
            for j in range(6): ranges.append(dict(seed=seed,test=label,trajectory_seed=seed+offset,quantity=name,joint=j+1,lower_train_bound=-bounds[k],upper_train_bound=bounds[k],minimum=float(states[k,:,j].min()),maximum=float(states[k,:,j].max()),outside_count=int(outside[k,:,j].sum()),total_states=500,any_coordinate_outside_count=int(anyout.sum())))
        print('domain',seed,label,int(anyout.sum()),'/500 outside at least one bound')
save('checks.csv',checks);save('torque_comparison.csv',torque_rows);save('inertias.csv',inertia_rows);save('energy_convergence.csv',energy_rows);save('trajectory_domain_ranges.csv',ranges)
meta=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,modern_robotics=getattr(mr,'__version__','installed; version unavailable') if mr else None,random_seed=20261213,states_per_scenario=len(Q),source_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ['rnea_6dof.py','run_6dof_experiments.py','validate_6dof.py']},notes='Engineering tolerances chosen for this test; not universal. Independent dynamics reference uses same stated inertial model. FK only validates flange geometry, not COM/inertia provenance.')
(out/'metadata.json').write_text(json.dumps(meta,indent=2))
# Save readable FK illustration of origins and COM positions, independent geometry.
try:
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(7,5)); ax=fig.add_subplot(projection='3d')
    T=ref.fk(Q[1]);p=np.vstack([np.zeros(3),T[:,:3,3]]);c=T[:,:3,3]+np.einsum('nij,nj->ni',T[:,:3,:3],ref.c)
    ax.plot(*p.T,'o-',label='Frame origins');ax.scatter(*c.T,marker='x',label='Assigned COM positions')
    for i,pt in enumerate(p[1:]):ax.text(*pt,str(i+1))
    ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)');ax.set_box_aspect(np.maximum(np.ptp(np.vstack([p,c]),axis=0),.1));ax.legend();fig.tight_layout();fig.savefig(out/'fk_com_check.png',dpi=220);plt.close(fig)
except ImportError: pass
fails=sum(x['status']=='FAIL' for x in checks);skip=sum(x['status']=='NOT RUN' for x in checks)
print(f'\n{len(checks)-fails-skip} passed; {fails} failed; {skip} not run. Outputs: {out.resolve()}')
if fails or (args.require_modern_robotics and skip):sys.exit(1)
