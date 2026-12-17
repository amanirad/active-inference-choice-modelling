"""Reservation fees and information bounds. Monetary and utility units are distinct."""
from pathlib import Path
import numpy as np
from scipy.special import entr, expit, logsumexp
from scipy.stats import binom
from scipy.optimize import brentq
import pandas as pd
base=Path(__file__).resolve().parent
L=np.log(2.)
def g(z):
    p=(1+np.sqrt(z))/2
    return L-entr(p)-entr(1-p)
def K(v,r,tau):
    """Logit welfare gain divided by future shock scale, stable for small tau."""
    t=np.asarray(tau,dtype=float)
    x=1/(4*t)
    A=v*x
    B=np.abs(1-2*r)*x
    # log sinh(A) - log cosh(B), A positive
    if v==0:return np.zeros_like(t)
    lograt=A-B+np.log(-np.expm1(-2*A))-np.log1p(np.exp(-2*B))
    return np.logaddexp(0,2*lograt)/2
def val0(v,r):
    return max(v-abs(1-2*r),0)/4
def T(v,r,tau):
    if np.ndim(tau)==0 and tau==0:return val0(v,r)/val0(1,r)
    return K(v,r,tau)/K(1.,r,tau)
def bounds(v,w):
    if not (0<v<1 and v*v<=w<=v):raise ValueError
    a,b=(v-w)/(1-v),w/v
    return np.array([v*g(b)/b,L-(1-v)*(L-g(a))/(1-a)])/L
def cross(v=.36,r=.75):
    return brentq(lambda t:T(v,r,t)-g(v*v)/L,.01,.2,xtol=1e-15)
def weights(m,v,w=None):
    ell,u=(g(v)/L,v) if w is None else bounds(v,w)
    n=g(v*v)/L
    if not n<=m<=u: raise ValueError('No compatible mix')
    return (m-n)/(u-n),min(1.,(m-n)/(ell-n))
def verify():
    rng=np.random.default_rng(8453)
    rows=[]
    for v,r in [(.36,.75),(.5,2/3),(.5,.7)]:
        for t in [0,.05,.1,.2,.3,1,10, cross()]:
            row=dict(v=v,r=r,tau=t,next_arrival=g(v*v)/L,regime_low=g(v)/L,regime_high=v,action=T(v,r,t))
            if t:
                U=(np.array([.5,(1-v)/2,(1+v)/2])-r)/t
                LL=np.logaddexp(0,U)
                P=np.column_stack([-LL,U-LL])
                M=P[1:].mean(axis=0)
                k=K(v,r,t)
                np.testing.assert_allclose([LL[1:].mean()-LL[0],-logsumexp(M),np.exp(P[0])@(P[0]-M)],k,atol=1e-12)
                np.testing.assert_allclose(P[0],M+k,atol=1e-12)
                row.update(zip(['p_prior','p_late','p_on_time'],expit(U)))
                row.update(K=k,K_ref=K(1,r,t))
            rows.append(row)
    pd.DataFrame(rows).to_csv(base/'fees.csv',index=False)
    print('Crossings',cross(),cross(.5,.70))
    t=np.geomspace(.0001,100,2000)
    a=T(.5,2/3,t)
    assert min(a)>.25-1e-10 and max(a)<1/3
    # Test both moment bounds and endpoint constructions.
    for _ in range(1000):
        z=rng.uniform(0,1,10); p=rng.dirichlet(np.ones(10))
        v=p@z; w=p@z**2; m=p@g(z)/L
        lo,hi=bounds(v,w)
        assert lo-1e-12<=m<=hi+1e-12
        a,b=(v-w)/(1-v),w/v
        for i,j in ((0,b),(a,1)):
            f=(j-v)/(j-i)
            np.testing.assert_allclose(f*i*i+(1-f)*j*j,w,atol=1e-12)
            np.testing.assert_allclose((f*g(i)+(1-f)*g(j))/L,lo if i==0 else hi)
    v=.5;w=.375
    print('N, L, U, w bounds', g(v*v)/L,g(v)/L,v,bounds(v,w))
    print('locked shares',weights(.30,v),weights(.30,v,w))
    P=[]
    for qs,mass in [([.5],[1]),([.5-np.sqrt(v)/2,.5+np.sqrt(v)/2],[.5,.5]),([0,.5,1],[.25,.5,.25])]:
        P.append(np.array(mass)@binom.pmf(np.arange(5),4,np.array(qs)[:,None]))
    z=np.array(P)
    vals=np.c_[z,z[:,0]+z[:,4],-np.log(z)@z[1:].T]
    pd.DataFrame(vals,index=['M1','M2','M3'],columns=['k0','k1','k2','k3','k4','alike','loss_M2','loss_M3']).to_csv(base/'regimes.csv')
    print(vals)
    print('Prob. at .31',expit(2*(np.array([0,g(.25),g(.5),.5*L])-.31)))
    print('trials 2,3,4')
    for n in range(1,5):
        vals=np.arange(n+1)
        info=lambda x: .5*np.log1p(1/(x+.1))
        print(n+1,info(vals)-info(n-vals))
if __name__=='__main__': verify()
