"""Check the boundary of a logit with an affine weight on information.

Run next to bandit.py and continuation.py. Supply a path to the archive CSV.
A single file reports one full-data row (held_out = 0) and 44 training folds
for each information target and pair of working variances.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from bandit import fit, sign_gain
from continuation import read
import csv

ROOT = Path(__file__).resolve().parent

def main(file):
    sid,trial,c,r,n,total=read(file)
    y=(c==1).astype(float)
    prev=np.r_[0.,2*y[:-1]-1]*(trial>1)
    rows=[]
    for v0,q in [(100,10),(100,1),(64,1)]:
        v=q/(n+q/v0)
        mean=total*v/q
        V=mean[:,0]-mean[:,1]
        z=1/np.sqrt(v.sum(1))
        # All possible trial histories, determined by the game design.
        lower=1/np.sqrt(2*v0)
        upper=1/np.sqrt(q/(4+q/v0)+q/(5+q/v0))
        frac=(z-lower)/(upper-lower)
        assert np.min(frac)>-1e-12 and np.max(frac)<1+1e-12
        interp=np.column_stack([1-frac,frac])
        X=np.column_stack([np.ones(len(n)),V,prev,z*V,prev*(trial==2)])
        gains=sign_gain(V,v,q,.0125)
        bonuses={'means':.5*np.log((q+v[:,0])/(q+v[:,1])),
                 'winner':gains[:,0]-gains[:,1]}
        for h in range(45):
            keep=sid!=h
            b=fit(X[keep],y[keep])
            residual=expit(X[keep]@b)-y[keep]
            base_grad=X[keep].T@residual
            endpoint_slopes=b[1]+b[3]*np.array([lower,upper])
            assert max(abs(base_grad))<1e-6 and min(endpoint_slopes)>0
            for label,I in bonuses.items():
                G=I[:,None]*interp
                gradient=G[keep].T@residual
                # NLL is convex in (base coefficients, lower and upper
                # information weights). With both derivatives positive the
                # global optimum under nonnegative weights is the base fit.
                assert min(gradient)>0
                # A constant reward equivalent times the effective value
                # slope is one member of this class.
                scaled=(b[1]+b[3]*z)*I
                assert np.allclose(G@endpoint_slopes,scaled,rtol=1e-11,atol=1e-11)
                assert abs(gradient@endpoint_slopes-scaled[keep]@residual)<1e-9
                rows.append(dict(prior=v0,noise=q,target=label,held_out=h,
                                 z_low=lower,z_high=upper,
                                 value_slope_low=endpoint_slopes[0],
                                 value_slope_high=endpoint_slopes[1],
                                 nll_gradient_low=gradient[0],nll_gradient_high=gradient[1],
                                 nll_gradient_scaled=gradient@endpoint_slopes))
        for label in bonuses:
            subset=[a for a in rows if a['prior']==v0 and a['noise']==q and
                    a['target']==label and a['held_out']>0]
            assert len(subset)==44
            mins=[min(a['nll_gradient_'+k] for a in subset) for k in ['low','high','scaled']]
            print(v0,q,label,'minimum training gradients, low/high/scaled',*[round(d,6) for d in mins])
    with (ROOT/'scaled_bonus.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'data2.csv')
