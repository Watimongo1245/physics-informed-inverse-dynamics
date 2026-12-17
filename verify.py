"""Read-only integrity and consistency checks. Run with Python 3.10+."""
from pathlib import Path
import csv,hashlib,json,statistics,math
R=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(file):
    with (R/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(z,msg):
    if not z:raise SystemExit('CHECK FAILED: '+msg)
def med(z,k):return statistics.median(float(q[k]) for q in z)
def main():
    lines=(R/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in lines:
        dig,file=line.split('  ',1)
        check((R/file).is_file() and sha(R/file)==dig,file)
    print('File checksums match:',len(lines))
    for t in ('validation/my_validation_results','recheck/validation'):
        a=rows(t+'/checks.csv');check(len(a)==40 and all(v['status']=='PASS' for v in a),t)
        meta=json.loads((R/t/'metadata.json').read_text(encoding='utf-8'))
        for k,v in meta['source_sha256'].items():check(sha(R/'validation'/k)==v,k)
        print(t,'40/40 PASS, source hashes match')
    a=rows('sweep_results_merged.csv');s=rows('sweep_sysid.csv')
    check([len(a),len(s),len(rows('sweep_6dof_iid.csv')),len(rows('res_friction_summary.csv'))]==[273,90,140,15],'historical row counts')
    print('Historical 2R and 6-DOF row counts:',len(a+s),140)
    for k in ['cl_nom','cl_low']:
        z=[float(j[k]) for j in a+s]
        check(all(math.isfinite(w) and 0<=w<10 for w in z),k)
        print(k,'maximum',max(z),'capped',sum(v>=10 for v in z))
    hist=rows('derived/selected_weights.csv');check(len(hist)==9,'archive choices')
    for v in hist:
        b=[r for r in a if r['scenario']==v['scenario'] and r['N']==v['N'] and r['kind']=='pinn']
        check(len(b)==20,'historical grid')
        best=min([.01,.1,1.,10.],key=lambda l:med([r for r in b if float(r['lam'])==l],'val'))
        check(best==float(v['lam']),'original validation choice')
    print('Original selections from logged validation scores: 9/9')
    log=rows('derived/manuscript_tables.csv')
    check(len(log)==306 and all(q['within_rounding']=='True' for q in log),'manuscript numbers')
    stability=rows('derived/omit_one_seed.csv')
    check(len(stability)==45 and all(q['same']=='True' for q in stability),'weight sensitivity')
    check(len(rows('derived/basis_by_seed.csv'))==135,'equal count comparison')
    check(len(rows('completed/spatial_comparison.csv'))==140,'spatial breakdown')
    for i in range(1,4):
        k=f'S{i}_validation.npz'
        check(sha(R/'completed'/k)==sha(R/'recheck'/k),k)
    print('Spatial evaluations: 140. Original validation files retained: 3/3')
    grid=rows('completed/neural_comparison.csv')
    fixed=rows('completed/table_impact.csv')
    check(len(fixed)==9 and {v['N'] for v in fixed}=={'50','200','1000'} and len(grid)==270,'fixed-noise scope')
    for v in fixed:
        b=[r for r in grid if r['scenario']==v['scenario'] and r['N']==v['N'] and r['kind']=='pinn']
        check(len(b)==20,'fixed grid')
        def sub(l):
            y=[q for q in b if float(q['lam'])==l]
            check(sorted(int(q['seed']) for q in y)==list(range(5)),'seeds')
            return y
        best=min([.01,.1,1.,10.],key=lambda l:med(sub(l),'val'))
        check(best==float(v['fixed_weight']),'fixed validation choice')
        check(abs(float(v['fixed_iid'])-med(sub(best),'iid'))<1e-8,'replay IID')
    print('Complete fixed-validation cells:',len(fixed),'/ 9. Changed choices:',sum(q['weight_changed']=='True' for q in fixed))
    ct=rows('completed/control_comparison.csv')
    check(len(ct)==2*(len(grid)+93),'replay tracking count')
    check(len({(x['key'],x['gain']) for x in ct})==len(ct),'duplicate control records')
    for v in ct:
        if v['nonfinite']=='False':check(int(v['completed_steps'])==1500 and math.isfinite(float(v['uncapped_rmse_rad'])),'finite rollout')
    print('2R control checks:',len(ct),'non-finite',sum(q['nonfinite']=='True' for q in ct),'clipped',sum(q['clipped']=='True' for q in ct))
    check(len(rows('recheck/pendulum.csv'))==90,'pendulum')
    check(len(rows('recheck/spatial_optimiser.csv'))==40,'optimiser calls')
    check(len(rows('recheck/reference_sensitivity.csv'))==90,'duration and offset controls')
    check(sum(q['nonfinite']=='True' or q['clipped']=='True' for q in ct)==0,'instrumented control flags')
    print('Maximum absolute command (N m):',max(float(q['peak_command_nm']) for q in ct))
    print('All checks passed for the supplied scope.')
if __name__=='__main__':main()
