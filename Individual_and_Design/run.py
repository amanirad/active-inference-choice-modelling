"""Run the choice analyses and rebuild the manuscript figures. See README.md."""
import sys,os,subprocess,argparse
from pathlib import Path
base=Path(__file__).resolve().parent
def run(where,*args):
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    print(where,*args,flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=base/where,check=True,env=env)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true',help='Download missing public source files with integrity checks')
    p.add_argument('--choices',type=Path,default=base/'choices/data2.csv',help='Gershman data2.csv location')
    p.add_argument('--horizon',type=Path,default=base/'horizon/raw',help='Folder with the four Horizon downloads')
    p.add_argument('--mode',choices=['all','choices','horizon','artwork'],default='all')
    a=p.parse_args()
    add=['--download'] if a.download else []
    f=a.choices.resolve()
    h=['--raw',a.horizon.resolve()]
    run('.','design.py')
    run('.','transport.py')
    if a.mode in ('all','choices'):
        def step(*args):run('choices',*args)
        step('checks.py')
        step('bandit.py','--file',f,*add)
        step('validate.py',f)
        step('fit_variances.py',f)
        step('continuation.py',f)
        step('predictions.py','--file',f)
        step('terminal_inertia.py','--file',f)
        step('trial_uncertainty.py',f)
        step('uncertainty.py',f)
        step('endcheck.py','--file',f)
        step('scaled_bonus.py',f)
        step('personal.py','--file',f,'--verify')
        step('dynamic.py',f)
        step('sensitivity.py',f)
        step('recovery.py','--file',f,'--out','q10')
    if a.mode in ('all','horizon'):
        run('horizon','study.py',*h,*add)
        for file in ['scale.py','refit.py','conflict.py','horizon_sign_jackknife.py']:run('horizon',file,*h)
    if a.mode in ('all','artwork'):
        run('.','figures.py')
        run('.','verify.py')
    print('Completed',a.mode)
