"""Resume only the missing checks from the supervisor-review evidence. Originals are read-only."""
from pathlib import Path
import os,sys,json,subprocess,shutil,platform,zipfile
R=Path(__file__).resolve().parent
def main():
    os.chdir(R)
    os.environ.update(RESULTS='extension',PYTHONUTF8='1',MPLBACKEND='Agg',NT='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ONLY_50='0',FIRST_SPATIAL='0')
    def run(script):subprocess.run([sys.executable,'-u',script+'.py'],check=True)
    run('verify')
    import numpy as np,pandas as pd,torch
    d=R/'extension';src=R/'recheck'
    d.mkdir(exist_ok=True)
    meta=d/'local_runtime.json'
    versions=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform())
    if meta.exists() and json.loads(meta.read_text())!=versions:
        raise SystemExit('Different runtime. Retain the original environment or rename the extension folder before restarting.')
    meta.write_text(json.dumps(versions,indent=2))
    (d/'fits').mkdir(exist_ok=True)
    for f in list((src/'fits').glob('*.json'))+list(src.glob('S?_validation.npz'))+[src/k for k in ['control_by_fit.csv','spatial_networks.csv','spatial_scores.csv','spatial_coefficients.csv']]:
        dest=d/f.relative_to(src)
        if not dest.exists():shutil.copy2(f,dest)
    if '--prepare-only' in sys.argv:
        print('Verified archive and prepared extension directory. No training requested.')
        return
    for script in ['run_grid','control_checks','summarise','spatial_networks','summarise']:
        print('Running',script,flush=True)
        run(script)
    for k,n in [('table_impact',9),('control_comparison',726),('spatial_comparison',140)]:
        if len(pd.read_csv(d/(k+'.csv')))!=n:raise RuntimeError('Incomplete '+k)
    archive=d/'extension_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            if f.suffix in ('.json','.csv','.png','.npz'):z.write(f,arcname=f.name)
    print('Complete. The new evidence is saved in extension/extension_results.zip')
if __name__=='__main__':main()
