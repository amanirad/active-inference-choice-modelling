"""Finite-horizon logit with additive welfare shocks. Additional structural comparison.
Intervals are between trials in the current game. No value passes to the next game.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import brentq
from scipy.special import expit
from continuation import read,beliefs,write,endgame,scores

def normal_smoother(sigma,dx):
    # Gaussian convolution. Extend the grid linearly at both ends. Only its
    # central region is used for empirical predictions. Check against a larger grid.
    L=int(np.ceil(9*sigma/dx))
    q=np.arange(-L,L+1)*dx
    wt=np.exp(-.5*(q/sigma)**2);wt/=wt.sum()
    def smooth(f):
        if L==0:return f.copy()
        left=f[0]+np.arange(-L,0)*(f[1]-f[0])
        right=f[-1]+np.arange(1,L+1)*(f[-1]-f[-2])
        return fftconvolve(np.r_[left,f,right],wt,mode='valid')
    return smooth

class Values:
    def __init__(self,arrays,R,dx=.08,limit=104):
        self.s,self.t,self.c,r,self.n,total=arrays
        v,m,self.d,g=beliefs(self.n,total,R)
        assert np.max(abs(self.d))<.68*limit
        self.x=np.linspace(-limit,limit,2*round(limit/dx)+1)
        v=R/(np.arange(10)+R/100.)
        self.op=[normal_smoother(sd,dx) for sd in v/np.sqrt(v+R)]
        self.sel={(i,n-i):np.flatnonzero((self.t==n+1)&(self.n[:,0]==i)) for n in range(10) for i in range(n+1)}
        self.cache={}
    def logits(self,b):
        # d = m1-m2. Subtract the common current average posterior mean at every
        # remaining trial. In expectation that average is a martingale. Future
        # terms are expressed in units of the common extreme-value shock scale.
        if b in self.cache: return self.cache[b]
        res=np.full(len(self.d),np.nan)
        pred={}
        for n in range(9,-1,-1):
            cur={}
            for i in range(n+1):
                j=n-i
                left=b*self.x/2
                right=-left
                if n<9:
                    left=left+self.op[i](pred[i+1,j])
                    right=right+self.op[j](pred[i,j+1])
                # Dropping the same EV1 additive constant from every action.
                cur[i,j]=np.logaddexp(left,right)
                k=self.sel[i,j]
                res[k]=np.interp(self.d[k],self.x,left-right)
                if i==j and n>=8: assert np.max(abs(left-right-b*self.x))<1e-8
            for i in range(n+1):
                assert np.max(abs(cur[i,n-i]-cur[n-i,i][::-1]))<1e-9
            pred=cur
        assert np.isfinite(res).all()
        assert np.max(np.abs(res[self.t==10]-b*self.d[self.t==10]))<1e-10
        assert np.max(np.abs(res[self.t==1]))<1e-10
        self.cache[b]=res
        return res

def evaluate(arrays,R,dx,limit):
    obj=Values(arrays,R,dx,limit)
    s,t,c,d=obj.s,obj.t,obj.c,obj.d
    y=c==1
    # For comparison all models here are symmetric. No intercept, stickiness
    # or other free coefficient besides b, inverse temperature in 1/points.
    def myopic(mask):
        return brentq(lambda b:d[mask]@(expit(b*d[mask])-y[mask]),0,20)
    def profile(steps):
        # Grid likelihood by participant. Training objective excludes an entire person.
        L=np.array([scores(c,obj.logits(b)).reshape(44,-1).sum(1) for b in steps])
        loss=L.sum(1)[:,None]-L
        best=loss.argmin(axis=0)
        assert best.min()>0 and best.max()<len(steps)-1
        return steps[best]
    coarse=profile(np.arange(1,51)/40.)
    fine=profile(np.arange(round(coarse.min()*1000)-30,round(coarse.max()*1000)+31)/1000.)
    assert np.all(np.abs(fine-coarse)<.03-1e-12)  # each fold-specific grid contains its own optimum
    samples={k:np.zeros(len(t)) for k in ['myopic10','planning10','myopicAll','planningAll']}
    coeffs=[]
    for h in range(1,45):
        test=s==h
        b=myopic((~test)&(t==10))
        b_all=myopic(~test)
        samples['myopic10'][test]=b*d[test]
        samples['planning10'][test]=obj.logits(b)[test]
        samples['myopicAll'][test]=b_all*d[test]
        samples['planningAll'][test]=obj.logits(fine[h-1])[test]
        coeffs.append(dict(R=R,held_out=h,terminal=b,myopicAll=b_all,planningAll=fine[h-1]))
    return samples,coeffs

def main(path):
    arrays=read(path)
    s,t,c,*_=arrays
    rows=[];betas=[]
    for R in (10,1):
        a,ca=evaluate(arrays,R,.08,104)
        b,cb=evaluate(arrays,R,.04,128)
        betas.extend(cb)
        for typ in ['planningAll','planning10']:
            gap=abs(expit(a[typ])-expit(b[typ])).max()
            print(R,typ,'largest probability discrepancy (across grid refinements)',gap)
            assert gap<.002
        # Verify against direct integration for the single remaining choice.
        _,x,v=endgame(arrays,R)
        diff=abs(b['planning10'][t==9]-(x+v)).max()
        print(R,'maximum trial-9 logit error versus direct quadrature',diff)
        assert diff<.0002
        for tag in ['All','10']:
            L0=scores(c,b['myopic'+tag]);L1=scores(c,b['planning'+tag])
            for name,k in [('1-10',t>0),('1-9',t<10),('3-10',t>2)]+[(str(i),t==i) for i in range(1,11)]:
                dv=(L0[k]-L1[k]).reshape(44,-1).mean(axis=1)
                rows.append(dict(R=R,fitted=tag,trial=name,mean_only=L0[k].mean(),planning=L1[k].mean(),
                                 planning_gain=dv.mean(),n_better=(dv>1e-10).sum(),sd_gain=dv.std(ddof=1)))
                if name in ['1-10','1-9','2','3-10','9']:print(rows[-1])
    write('dynamic_scores.csv',rows);write('dynamic_parameters.csv',betas)
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('data2.csv'))
