"""Sensitivity to the initial prior, history terms and stage deletions, plus RL benchmarks."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys
from bandit import fit,sign_gain
from continuation import read,write,scores

def main(file):
    data=read(file)
    person,t,c,r,n,total=data
    y=(c==1)*1.
    prev=np.r_[0.,2*y[:-1]-1]*(t>1)
    delta=lambda v:v[:,0]-v[:,1]
    rows=[]
    x=np.loadtxt(file,delimiter=",",skiprows=1)
    adequate=x[:,7]>=200
    distinct=x[:,3]!=x[:,4]
    for q,prior in [(10,100),(1,100),(1,64)]:
        v=q/(n+q/prior)
        V=delta(total*v/q)
        D=V/np.sqrt(v.sum(1))
        I=delta(.5*np.log1p(v/q))
        coarser=delta(sign_gain(V,v,q,.0125))
        names=['M','B','C','C+past']
        for j,name in enumerate(names):
            X=np.stack([np.ones(len(t)),V,prev,D,prev*(t==2),delta(n)/np.maximum(t-1,1)],axis=1)[:,:(2,4,5,6)[j]]
            for key,mask in [('all',t>0),('RT>=200',adequate),('distinct',distinct),('after2',t>2),('both_seen',n.min(axis=1)>0)]:
                if j>=2 and key in ('after2','both_seen'):continue
                ids=person[mask]
                for bonus,Z in [('none',None),('I',I),('winner',coarser)]:
                    A=X[mask] if Z is None else np.c_[X[mask],Z[mask]]
                    coef=fit(A,y[mask])
                    pred=np.zeros(len(ids))
                    bound=0
                    for h in range(1,45):
                        train=ids!=h
                        b=fit(A[train],y[mask][train],Z is not None)
                        bound+=int(Z is not None and b[-1]==0)
                        pred[~train]=A[~train]@b
                    rows.append(dict(noise=q,prior=prior,stage=key,model=name,bonus=bonus,
                                     n=len(ids),signed=coef[-1] if Z is not None else '',bound=bound,
                                     score=scores(c[mask],pred).mean(),brier=((expit(pred)-y[mask])**2).mean()))
    write('sensitivity.csv',rows)
    # Grid-search the learning rate entirely within each training fold.
    # One fixed rate updates only the arm chosen. Add side intercept in every case.
    alphas=np.arange(1,101)/100.
    gaps=np.empty((len(t),len(alphas)))
    for j,a in enumerate(alphas):
        z=np.zeros((len(t)//10,2))
        idx=np.arange(len(z))
        for h in range(10):
            gaps[h::10,j]=delta(z)
            p=c[h::10].astype(int)-1
            z[idx,p]+=a*(r[h::10]-z[idx,p])
    rl=[]
    for key in ['RL','RL+switch','RL+novelty']:
        base=np.ones((len(t),1))
        if key=='RL+switch':base=np.c_[base,prev,prev*(t==2)]
        if key=='RL+novelty':base=np.c_[base,delta((n==0)*1.)]
        for h in range(1,45):
            tr=person!=h
            best=np.inf
            for j,a in enumerate(alphas):
                A=np.c_[base,gaps[:,j]]
                b=fit(A[tr],y[tr],True)
                val=scores(c[tr],A[tr]@b).sum()
                if val<best:
                    best=val
                    selected=a
                    eta=A[~tr]@b
            rl.append(dict(model=key,held_out=h,alpha=selected,nll=scores(c[~tr],eta).mean(),
                           brier=((expit(eta)-y[~tr])**2).mean()))
        print(key,np.mean([v['nll'] for v in rl if v['model']==key]))
    write('rl.csv',rl)
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('data2.csv'))
