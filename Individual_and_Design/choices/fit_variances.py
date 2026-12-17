"""Estimate working Gaussian variances on training-participant rewards.

Run alongside bandit.py, passing the archived CSV as the optional first argument.
Only the chosen arm's observed reward enters the history and the calibration.
The data are points. For fitting we use a continuous Gaussian working density,
then use one-point bins to score forecasts on the integer scale.
"""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import expit,log_ndtr
from bandit import read_source,fit,N,BLOCKS,T

ROOT=Path(__file__).resolve().parent

def calibrate(n,s,r2):
    # Integrate a zero-centred normal mean for each sampled arm in each game.
    # By the matrix determinant lemma the covariance q I + v 11' has one
    # eigenvalue q + n v and n - 1 eigenvalues q. Ignore constant log(2 pi).
    seen=n>0
    count=n[seen]
    energy=(s[seen]**2)/count
    residual=r2[seen].sum()-energy.sum()
    dof=(count-1).sum()
    def obj(logparams):
        q,v=np.exp(logparams)
        w=q+count*v
        loss=dof*np.log(q)+residual/q+np.sum(np.log(w)+energy/w)
        grad=1/w-energy/(w*w)
        return loss,np.array([dof-residual/q+q*grad.sum(),v*(count@grad)])
    opt=minimize(obj,np.log([10.,100.]),method='BFGS',jac=True,options={'gtol':1e-6})
    assert np.max(np.abs(opt.jac))<1e-3
    return np.exp(opt.x)

def forecast(z,y):
    return np.logaddexp(0,(1-2*y)*z)

def main(path):
    pid,block,t,c,r=read_source(path,False)
    observed=(c[:,None]==[1,2]).reshape(N,BLOCKS,T,2).astype(float)
    rewards=observed*r.reshape(N,BLOCKS,T,1)
    def prefix(x):
        return (np.cumsum(x,axis=2)-x).reshape(-1,2)
    count,tot=prefix(observed),prefix(rewards)
    assert np.array_equal(count.sum(1),t-1)
    n=observed.sum(2)
    sums=rewards.sum(2)
    squares=np.square(rewards).sum(2)
    choice=c-1
    y=(c==1).astype(float)
    rows=[]
    for h in range(1,N+1):
        train=pid!=h
        people=np.arange(1,N+1)!=h
        q,v0=calibrate(n[people],sums[people],squares[people])
        v=q/(count+q/v0)
        m=tot*v/q
        logit=m[:,0]-m[:,1]
        info=.5*np.log((v[:,0]+q)/(v[:,1]+q))
        R=np.r_[0,2*y[:-1]-1]*(t>1)
        X=np.column_stack([np.ones(len(t)),logit,R,logit/np.sqrt(v.sum(1)),R*(t==2)])
        row={'participant':h,'variance':q,'prior_variance':v0}
        # Continuous prequential NLL agrees with the marginal likelihood used
        # for training. Conditioning on predictable sampling avoids imputing
        # any of the payoffs of unchosen arms.
        def loss(selection):
            idx=selection,choice[selection]
            sd=np.sqrt(v[idx]+q)
            z=np.abs(r[selection]-m[idx])
            return .5*((z/sd)**2+2*np.log(sd)+np.log(2*np.pi))
        valid=n[people]>0
        ns=n[people][valid]
        means2=sums[people][valid]**2/ns
        ll0=(ns-1).sum()*np.log(q)+np.sum(np.log(q+ns*v0)+means2/(q+ns*v0))
        ll0+=(squares[people].sum()-means2.sum())/q
        assert abs(2*loss(train).sum()-train.sum()*np.log(2*np.pi)-ll0)<1e-7
        idx=~train,choice[~train]
        sd=np.sqrt(v[idx]+q)
        z=np.abs(r[~train]-m[idx])
        hi=log_ndtr((.5-z)/sd); lo=log_ndtr((-.5-z)/sd)
        row['reward_loss']=np.mean(-hi-np.log1p(-np.exp(lo-hi)))
        for k,base in [('M',2),('B',4),('C',5)]:
            for use in [False,True]:
                model=np.c_[X[:,:base],info] if use else X[:,:base]
                b=fit(model[train],y[train],use)
                row[k+('+I' if use else '')]=forecast(model[~train]@b,y[~train]).mean()
                if use: row[k+'_bonus']=b[-1]
        # Last-trial value slope in the other 43 participants, then trial 9.
        tr=train&(t==T)
        te=(~train)&(t==T-1)
        b=brentq(lambda x:logit[tr]@(expit(x*logit[tr])-y[tr]),0,20)
        x=b*logit[te]
        g=v[te]/np.sqrt(v[te]+q)
        z=np.linspace(-9.,9.,1441)
        wt=np.exp(-z**2/2)
        wt/=wt.sum()
        future=np.logaddexp(0,x[:,None,None]+b*g[:,:,None]*z)@wt
        dv=future[:,0]-future[:,1]
        row['trial9_myopic']=forecast(x,y[te]).mean()
        row['trial9_planning']=forecast(x+dv,y[te]).mean()
        row['trial9_derivative']=np.mean((expit(x)-y[te])*dv)
        rows.append(row)
    with (ROOT/'fit_variances.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for key in list(rows[0])[1:]:
        v=np.array([r[key] for r in rows])
        print(key,'mean %.8f min %.8f max %.8f'%(v.mean(),v.min(),v.max()))

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'data2.csv')
