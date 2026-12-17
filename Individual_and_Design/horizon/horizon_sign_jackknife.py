"""Nested jackknife for the first free-choice contrasts by horizon and pooled.

Run from the Horizon directory with python horizon_sign_jackknife.py --raw raw.
Each horizon has a separate intercept, last-side and mean-gap coefficient.
'no_L' omits the relative exposure coefficient. 'signed' allows either sign.
'nonnegative' refits at the zero boundary when the unconstrained slope
is negative. Conditional on the observed stimuli, each jackknife replicate
omits a whole ID before rerunning the leave-ID-out comparison.
"""
from study import np,pd,Path,argparse,obtain,prepare,first_features,fit,loss,jack,expit
from itertools import combinations

def by_horizon(X,y,ss):
    groups=np.unique(ss)
    N=len(groups)
    assert np.array_equal(groups,np.arange(N))
    w=np.bincount(ss)
    def eval_omit(seq):
        keep=np.ones(N,bool)
        keep[list(seq)]=False
        tr=keep[ss]
        b=np.r_[fit(X[tr,:-1],y[tr]),0]
        u=fit(X[tr],y[tr])
        nn=u if u[-1]>=0 else b
        if u[-1]<0:
            assert X[tr,-1]@(expit(X[tr]@nn)-y[tr])>=-1e-7
        scores=loss(y[~tr,None],X[~tr]@np.stack([b,u,nn],1))
        return u[-1],[scores[ss[~tr]==i].sum(0) for i in seq]
    P=np.empty((N,3))
    slopes=[]
    for i in groups:
        slope,vals=eval_omit([i])
        slopes.append(slope)
        P[i]=vals[0]
    J=np.zeros_like(P)
    for i,j in combinations(groups,2):
        _,(pi,pj)=eval_omit([i,j])
        J[i]+=pj
        J[j]+=pi
    return P.sum(0),J,w,np.array(slopes)

def run(name,a):
    d=obtain(name,a.raw,False)
    if name=='Wang':d=d[d.age>=18]
    c,r,s,h,*_=prepare(d)
    f=first_features(c,r,h)
    sel=f['L']!=0
    res=[]
    for hh in [0,1]:
        t=sel&(h==hh)
        X,y,ss=f['G'][t][:,[0,1,2,6]],f['y'][t],s[t]
        assert len(np.unique(s))==len(np.unique(ss))
        res.append(by_horizon(X,y,ss))
    res.append(tuple(x+y for x,y in zip(res[0][:3],res[1][:3]))+(None,))
    rows=[]
    for hnum,(P,J,w,slopes) in zip(['1','6','both'],res):
        nll=P/w.sum()
        s=J/(w.sum()-w[:,None])
        rows.append(dict(study=name,horizon=hnum,records=w.sum(),folds=len(w),
                         negative=int((slopes<0).sum()) if slopes is not None else '',
                         min_slope=min(slopes) if slopes is not None else '',
                         max_slope=max(slopes) if slopes is not None else '',
                         nll_no_L=nll[0],nll_signed=nll[1],nll_nonnegative=nll[2],
                         gain_signed=nll[0]-nll[1],gain_nonnegative=nll[0]-nll[2],
                         se_signed=jack(s[:,0]-s[:,1]),se_nonnegative=jack(s[:,0]-s[:,2])))
    print(pd.DataFrame(rows).round(6).to_string(index=False),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame([row for k in ['Mizell','Wang','Zajkowski'] for row in run(k,a)])
    df.to_csv(a.out/'horizon_sign_jackknife.csv',index=False)
