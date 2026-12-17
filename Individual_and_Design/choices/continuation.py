"""Checks on prediction of rewards and choice. Conditional forecasts, no simulation."""
from pathlib import Path
import hashlib, csv
import numpy as np
from scipy.special import expit, log_ndtr
from scipy.optimize import brentq
root=Path(__file__).resolve().parent
def write(name,records):
    with (root/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader(); w.writerows(records)
def read(file):
    from bandit import SHA_LF
    assert hashlib.sha256(Path(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==SHA_LF
    X=np.loadtxt(file,delimiter=',',skiprows=1)
    # Sort first, carry forward observed choices and rewards only.
    X=X[np.lexsort((X[:,2],X[:,1],X[:,0]))]
    s,b,t,m1,m2,c,r,rt=X.T
    assert np.all(X[:,:3]==np.stack(np.unravel_index(np.arange(8800),(44,20,10)),axis=-1)+1)
    obs=np.column_stack((c==1,c==2)).reshape(44,20,10,2).astype(int)
    def lag_sum(y):return (y.cumsum(axis=2)-y).reshape(-1,2)
    n=lag_sum(obs); total=lag_sum(obs*r.reshape(44,20,10,1))
    assert np.all(n.sum(1)==t-1)
    residual=r-np.where(c==1,m1,m2)
    print('SD of reward minus file arm mean',residual.std(ddof=1))
    return s,t,c,r,n,total
def beliefs(n,total,R,prior=100.):
    v=R/(n+R/prior)
    mean=total*v/R
    return v,mean,mean[:,0]-mean[:,1],v/np.sqrt(v+R)
def forecast(arrays,R,prior=100.):
    s,t,c,r,n,total=arrays
    v,mean,d,g=beliefs(n,total,R,prior)
    i=(np.arange(len(c)),c.astype(int)-1)
    # Score on integer points by integrating the working Gaussian over each bin.
    z=np.abs(r-mean[i]); sd=np.sqrt(v[i]+R)
    upper=log_ndtr((.5-z)/sd); lower=log_ndtr((-.5-z)/sd)
    losses=-(upper+np.log1p(-np.exp(lower-upper)))
    rows=[]
    for sub,sel in [('all',t>0),('new',n[i]==0),('seen',n[i]>0)]:
        rows.append(dict(prior=prior,variance=R,subset=sub,N=int(sel.sum()),mean_reward_loss=losses[sel].mean()))
    print(rows)
    return rows
def endgame(arrays,R,step=.025,prior=100.):
    s,t,c,r,n,total=arrays
    v,mean,d,g=beliefs(n,total,R,prior)
    msk=(t==9)
    z=np.arange(-9,9+step/2,step)
    wt=np.exp(-.5*z**2);wt/=wt.sum()
    b=np.zeros(len(s))
    for h in np.unique(s):
        train=(s!=h)&(t==10)
        x=d[train];y=c[train]==1
        b[s==h]=brentq(lambda a:x@(expit(a*x)-y),0,20)
    # Remaining logits in dimensionless units. The common scale b is fixed from final trials.
    x=b[msk]*d[msk]
    base=np.logaddexp(0,x)
    def gain(k):
        logits=x[:,None]+(b[msk]*g[msk,k])[:,None]*z
        L=np.logaddexp(0,logits)
        # Verify using reverse KL, independently of the expected logsum calculation.
        p=expit(x)
        alt1=L-logits
        expected_KL=(1-p)*(L@wt-base)+p*(alt1@wt-(base-x))
        expected_logsum=L@wt-base
        assert np.allclose(expected_KL,expected_logsum,atol=1e-11,rtol=0)
        assert np.min(expected_logsum)>-1e-10
        return expected_logsum
    benefit=gain(0)-gain(1)
    assert np.allclose(benefit[n[msk,0]==4],0)
    assert np.all((n[msk,1]-n[msk,0])*benefit>=-1e-11)
    return b,x,benefit
def scores(tar,eta):
    return np.logaddexp(0,np.where(tar==1,-eta,eta))
def aggregate(s,t,c,x,dv,R,b,label):
    msk=(t==9)
    assert len(x)==msk.sum()
    l0=scores(c[msk],x);l1=scores(c[msk],x+dv)
    delta=(l1-l0).reshape(44,20).mean(1)
    return dict(working_variance=R,test=label,N=len(x),b_low=b.min(),b_high=b.max(),
                myopic=l0.mean(),instrumental=l1.mean(),instrumental_minus_myopic=delta.mean(),
                paired_sd=delta.std(ddof=1),n_improved=int((delta<0).sum()),
                mean_absolute_probability_shift=np.abs(expit(x+dv)-expit(x)).mean())
def main(file):
    arrays=read(file)
    s,t,c=arrays[:3]
    forecast_rows=[]; results=[]
    breakdown=[]
    for R,prior in [(10.,100.),(1.,100.),(1.,64.)]:
        forecast_rows.extend(forecast(arrays,R,prior))
        b,x,dv=endgame(arrays,R,prior=prior)
        assert np.max(abs(dv-endgame(arrays,R,.0125,prior)[2]))<1e-10
        out=aggregate(s,t,c,x,dv,R,b,'trial9')
        out.update(prior=prior)
        results.append(out)
        print(out)
        seen=arrays[4][t==9].min(axis=1)>0
        lab=c[t==9]
        for label,idx in [('all',np.ones_like(seen)),('seen',seen),('unvisited',~seen)]:
            slope=((expit(x)-(lab==1))*dv)[idx].mean()
            # NLL is convex in a shared discount. The boundary solution is descriptive.
            loss=scores(lab,x+dv)-scores(lab,x)
            breakdown.append(dict(prior=prior,q=R,subset=label,n=idx.sum(),
                    mean_instrumental_minus_myopic=loss[idx].mean(),derivative_zero=slope,
                    median_shift=np.median(abs(expit(x)-expit(x+dv))[idx])))
        assert ((expit(x)-(lab==1))*dv).mean()>0
    write('transfer_details.csv',breakdown)
    write('reward_forecasts.csv',forecast_rows)
    write('transfer.csv',results)
if __name__=='__main__':
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else root/'data2.csv')
