"""Regenerate per-state and per-joint coverage of the primary IID benchmark trajectories."""
import torch
import csv
from pathlib import Path
from run_6dof_experiments import reference_trajectory
out = Path("coverage_reproduced"); out.mkdir(exist_ok=True)
t = torch.linspace(0, 10, 500, dtype=torch.float32)
rows=[]; detail=[]
for seed in range(5):
    for label, offset, ood in [("ID",101,False),("OOD",202,True)]:
        states = reference_trajectory(t, seed+offset, ood)
        masks = [(x.abs()>bound) for x,bound in zip(states,[1.6,1.8,2.5])]
        per_state = [x.any(dim=1) for x in masks]
        rows.append(dict(seed=seed,test=label,trajectory_seed=seed+offset,states=500,
                         position_outside=int(per_state[0].sum()),velocity_outside=int(per_state[1].sum()),
                         acceleration_outside=int(per_state[2].sum()),
                         any_outside=int(torch.stack(per_state).any(dim=0).sum())))
        for name, x, mask in zip(["q","qd","qdd"],states,masks):
            for j in range(6):
                detail.append(dict(seed=seed,test=label,quantity=name,joint=j+1,
                    minimum=float(x[:,j].min()),maximum=float(x[:,j].max()),outside=int(mask[:,j].sum()),states=500))
for name,data in [("state_coverage.csv",rows),("joint_coverage.csv",detail)]:
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print("Coverage outputs:",out)
