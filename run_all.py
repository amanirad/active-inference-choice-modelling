#!/usr/bin/env python3
"""Reproduce the integrated manuscript in a separate working directory.
Default offline mode recomputes all non-participant analyses and redraws figures
from archived participant outputs. Full mode requires verified original records.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FAMILIES=('Individual_and_Design','Aggregate_and_Theory','Synthetic_Designs')
ENV={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['offline','full','choices','horizon'],default='offline')
    p.add_argument('--work-dir',type=Path,required=True,help='New directory for output, outside the source package')
    p.add_argument('--choices',type=Path,help='Original Gershman data2.csv')
    p.add_argument('--horizon',type=Path,help='Directory with lifespan.csv, age.csv, wang.csv and TMS.tab')
    p.add_argument('--download',action='store_true',help='Retrieve missing raw files and check pinned digests')
    args=p.parse_args(); work=args.work_dir.resolve()
    if work.exists(): p.error('Choose a new work directory (existing outputs are never overwritten).')
    if work.is_relative_to(ROOT): p.error('Work directory must be outside source package.')
    if args.download and args.mode=='offline': p.error('--download requires full, choices or horizon mode.')
    work.mkdir(parents=True); logs=work/'logs'; logs.mkdir(); records=[]
    def step(label, cwd, *cmd):
        t=time.monotonic(); log=logs/(label+'.log'); print(label,flush=True)
        with log.open('w') as f:
            result=subprocess.run([sys.executable,'-B',*map(str,cmd)],cwd=cwd,env=ENV,stdout=f,stderr=subprocess.STDOUT)
        records.append({'step':label,'returncode':result.returncode,'seconds':round(time.monotonic()-t,3),'log':str(log.relative_to(work))})
        (work/'RUN_STATUS.json').write_text(json.dumps({'mode':args.mode,'steps':records},indent=2)+'\n')
        if result.returncode: raise SystemExit(f'FAILED: {label}; see {log}')
    # Check the reference files before copying them.
    step('01_source_checks',ROOT,'verify_all.py','--integrity')
    for fam in FAMILIES: shutil.copytree(ROOT/fam,work/fam,ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('theory_check.py','verify_all.py','fetch_inputs.py','RAW_SOURCES.json'): shutil.copy2(ROOT/f,work/f)
    c=work/FAMILIES[0]; a=work/FAMILIES[1]; s=work/FAMILIES[2]
    # Clear the results to be regenerated in the working copy.
    from verify_all import expected_outputs
    expected=expected_outputs(args.mode)
    for rel in expected: (work/rel).unlink()
    step('02_theory',work,'theory_check.py')
    step('03_aggregate',a,'reproduce.py')
    step('04_aggregate_artwork',a,'figure.py')
    step('05_synthetic',s,'run_cases.py')
    step('06_synthetic_checks',s,'validate_results.py')
    step('07_reflection_and_transport',c/'choices','checks.py')
    if args.mode=='offline':
        step('08_individual_artwork_archived',c,'run.py','--mode','artwork')
    else:
        raw=work/'raw'; raw.mkdir(); sourceargs=['--mode',args.mode,'--raw-dir',raw]
        if args.choices: sourceargs+=['--choices',args.choices.resolve()]
        if args.horizon: sourceargs+=['--horizon',args.horizon.resolve()]
        if args.download: sourceargs+=['--download']
        step('07b_raw_input_preflight',work,'fetch_inputs.py',*sourceargs)
        step('08_individual_'+args.mode,c,'run.py','--mode',{'full':'all'}.get(args.mode,args.mode),'--choices',raw/'data2.csv','--horizon',raw)
        if args.mode!='full': step('09_mixed_artwork',c,'run.py','--mode','artwork')
    step('10_reported_value_checks',work,'verify_all.py','--values-only','--output',work/'REPORTED_CHECKS.csv')
    step('11_compare_to_archive',ROOT,'verify_all.py','--compare',work,'--mode',args.mode,'--output',work/'CSV_COMPARISON.csv')
    print('Completed',args.mode,'in',work)
    if args.mode=='offline': print('Participant fits used archived outputs. No individual-level analyses were rerun.')
    elif args.mode!='full': print('Only the selected participant analysis family was rerun. Other participant outputs remain archived.')

if __name__=='__main__': main()
