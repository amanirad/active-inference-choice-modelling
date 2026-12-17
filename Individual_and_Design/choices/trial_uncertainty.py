"""Trialwise paired prediction differences with a fully refitted participant jackknife.

Place beside bandit.py. Run python trial_uncertainty.py data2.csv
The main regression includes a side constant and the posterior mean difference.
Compare the separate additions of information about the means and an indicator
of the untried arm. Both bonus coefficients are constrained to be nonnegative.
The models are fit to all stages jointly, then scored for each stage.
Pointwise SEs condition on this exploratory choice of specifications.
"""
import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse, csv
from pathlib import Path
from itertools import combinations
import numpy as np
from bandit import read_source, histories, fit, MODELS, N, T

def run(path):
    pid,block,t,c,r=read_source(path,False)
    y=(c==1).astype(float)
    cols=histories(c,r,t,10.)
    labels=['M','M+I','M+U']
    X=[]
    for lab in labels:
        names,pos=MODELS[lab]
        X.append(np.stack([cols[k] for k in names],axis=1))
    def evaluate(ids):
        tr=~np.isin(pid,ids)
        estimates=[fit(z[tr],y[tr],MODELS[l][1]) for l,z in zip(labels,X)]
        for i in ids:
            test=pid==i
            eta=np.stack([z[test]@b for z,b in zip(X,estimates)])
            yield np.logaddexp(0,(1-2*y[test])*eta).reshape(len(X),-1,T).mean(axis=1)
    groups=np.arange(1,N+1)
    full=np.array([next(evaluate([k])) for k in groups])
    leave=np.zeros_like(full)
    for i,j in combinations(groups,2):
        li,lj=evaluate([i,j])
        leave[i-1]+=lj
        leave[j-1]+=li
    leave/=(N-1)
    rows=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        d=full[:,i]-full[:,j]
        jk=leave[:,i]-leave[:,j]
        for t0 in list(range(T))+['all','3-10']:
            def collapse(v):
                if t0=='all': return v.mean(axis=1)
                if t0=='3-10': return v[:,2:].mean(axis=1)
                return v[:,t0]
            a=collapse(d)
            s=collapse(jk)
            rows.append(dict(baseline=labels[i],extension=labels[j],trial=t0+1 if isinstance(t0,int) else t0,
                gain=a.mean(),refit_se=np.sqrt(N-1)*s.std(ddof=0),
                records_per_stage=len(y)//T,improved=int((a>1e-12).sum()),
                equal=int((abs(a)<=1e-12).sum()),worse=int((a< -1e-12).sum())))
    with Path(__file__).with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path,nargs='?',default=Path(__file__).with_name('data2.csv'))
    run(p.parse_args().path)
