"""Run from an extracted copy with Anaconda Prompt. Resume partial runs from rerun/."""
import sys,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
os.chdir(R)
os.environ.update(PYTHONUTF8="1",MPLBACKEND="Agg",RESULTS='rerun',NT='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for script in ['run_grid.py','control_checks.py','summarise.py']:
    subprocess.run([sys.executable,'-u',script],check=True)
import pandas as pd
t=pd.read_csv('rerun/table_impact.csv');c=pd.read_csv('rerun/control_comparison.csv')
assert len(t)==9 and len(c)==726
print('Complete. Inspect rerun/table_impact.csv and rerun/control_summary.csv.')
