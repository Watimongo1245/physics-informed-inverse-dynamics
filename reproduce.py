"""Recreate the main summaries, independent numerical tests and figures in a separate folder."""
import subprocess,sys,os,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
env=dict(os.environ,PYTHONUTF8="1",NT="1",MPLBACKEND="Agg",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
def call(p,*args):
    subprocess.run([sys.executable,p.name,*args],check=True,cwd=p.parent,env=env)
if __name__=='__main__':
    call(R/'verify.py')
    out=R/'rebuilt';out.mkdir(exist_ok=True)
    for ext in ('*.py','*.csv','*.ipynb'):
        for src in R.glob(ext):shutil.copy2(src,out/src.name)
    shutil.copytree(R/'validation',out/'validation',dirs_exist_ok=True)
    for name in ('audit_existing.py','audit_supplement.py','robustness.py','compare_basis.py','verify_control.py','regenerate_figures.py'):
        call(out/name)
    val=out/'validation'
    call(val/'validate_6dof.py','--require-modern-robotics','--out','reproduced_results')
    call(val/'audit_trajectory_coverage.py')
    print('Rebuilt files in',out)
