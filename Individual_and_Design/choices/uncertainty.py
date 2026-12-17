"""Delete one participant at a time, then refit each participant-held-out comparison.
These sensitivity measures use the same retrospective choices of specifications.
"""
from itertools import combinations
import sys
from pathlib import Path
import numpy as np
from bandit import read_source, histories, fit, MODELS, N
from continuation import write

def main(path):
    sid,block,t,choice,reward=read_source(path,False)
    y=(choice==1).astype(float)
    cols=histories(choice,reward,t,10.)
    idx=np.arange(N)
    labels=['M','M+I','B','B+I','B+winner','C']
    rows=[]
    for label in labels:
        names,positive=MODELS[label]
        X=np.column_stack([cols[k] for k in names])
        scores=np.zeros((N,N))
        for h,i in combinations(idx,2):
            training=(sid!=h+1)&(sid!=i+1)
            b=fit(X[training],y[training],positive)
            for omitted,test in [(h,i),(i,h)]:
                active=sid==test+1
                scores[omitted,test]=np.logaddexp(0,(1-2*y[active])*(X[active]@b)).mean()
        vals=scores.sum(axis=1)/(N-1)
        rows.append(vals)
    out=[]
    for i,j in [(0,1),(2,3),(2,4),(2,5)]:
        diff=rows[i]-rows[j]
        se=np.sqrt((N-1)/N*np.sum((diff-diff.mean())**2))
        out.append(dict(baseline=labels[i],alternative=labels[j],minimum_gain=min(diff),
                        maximum_gain=max(diff),jackknife_se=se))
    print(out)
    write('delete_one.csv',out)
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('data2.csv'))
