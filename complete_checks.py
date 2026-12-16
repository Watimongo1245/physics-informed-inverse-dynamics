"""Optional full replays from scratch, or resume a previous run made in this local environment."""
import os,sys,subprocess,platform,json
from pathlib import Path
R=Path(__file__).resolve().parent
def main():
    os.chdir(R)
    os.environ.update(PYTHONUTF8="1",MPLBACKEND="Agg",RESULTS='rerun',NT='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',ONLY_50='0',FIRST_SPATIAL='0')
    import torch,pandas as pd,numpy as np
    d=R/'rerun';d.mkdir(exist_ok=True)
    meta=d/'runtime.json'
    versions=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform())
    if meta.exists() and json.loads(meta.read_text())!=versions:raise SystemExit('Changed environment. Rename the rerun folder before starting again.')
    meta.write_text(json.dumps(versions,indent=2))
    for script in ['finish_selection.py','reference_check.py','check_pendulum.py','check_spatial.py','spatial_networks.py','crossed.py','diagnostics.py','summarise.py']:
        print('Running',script,flush=True)
        subprocess.run([sys.executable,'-u',script],check=True)
    for file,count in [('table_impact',9),('control_comparison',726),('pendulum',90),('spatial_comparison',140)]:
        assert len(pd.read_csv(d/(file+'.csv')))==count
    print('Complete. Rerun results are in rerun/. The supplied evidence is unchanged.')
if __name__=='__main__':main()
