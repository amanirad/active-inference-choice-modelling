"""Separate a common point-equivalent count effect from changing logit scale."""
import study as h
from study import np,pd,expit,Path,argparse
from scipy.optimize import minimize
def restricted(X,y):
    # X cols 1, d/10, R, H, H*d/10, H*R, L, H*L.
    # beta_L(t)=s(t)*u, where s(t) is the coefficient on d/10.
    def obj(a):
        u=a[6]
        J=X[:,:6].copy()
        J[:,1]+=X[:,6]*u; J[:,4]+=X[:,7]*u
        eta=J@a[:6]; e=expit(eta)-y
        g=np.r_[J.T@e,(a[1]*X[:,6]+a[4]*X[:,7])@e]
        return h.loss(y,eta).mean(),g/len(y)
    init=np.r_[h.fit(X[:,:6],y),0]
    q=minimize(obj,init,jac=True,method='BFGS',options={'gtol':2e-9})
    assert abs(q.jac).max()<2e-7
    a=q.x
    assert min(a[1],a[1]+a[4])>0
    return np.r_[a[:6],a[1]*a[6],a[4]*a[6]]
def points(b):
    h1=10*b[...,6]/b[...,1]
    h6=10*(b[...,6]+b[...,7])/(b[...,1]+b[...,4])
    return h1,h6,h6-h1
def calc(k,d,folder):
    c,r,s,H,t,first=h.prepare(d)
    a=h.first_features(c,r,H)
    U=a['L']!=0
    # Form pre-choice inputs independently and check at each horizon.
    l=np.where(c[:,:4]==1,1.,-1.)
    assert np.array_equal(-np.sum(l,1)/2,a['L'])
    V=np.nanmean(np.where(l==1,r[:,:4],np.nan),1)-np.nanmean(np.where(l==-1,r[:,:4],np.nan),1)
    assert np.allclose(V,a['x'])
    for j in range(5,11):
        cm=c.copy();rm=r.copy()
        ix=H==1
        cm[:,j-1:]=3-cm[:,j-1:];rm[:,j-1:]+=77
        assert all(np.array_equal(z,w) for z,w in zip(h.history(c[ix],r[ix],j),h.history(cm[ix],rm[ix],j)))
    # Construct the same predictions with separate arm coding on two horizons.
    X,y,ids=a['G'][U],a['y'][U],s[U]
    b=h.fit(X,y)
    for hh in (0,1):
        ii=X[:,3]==hh
        Z=X[ii][:,[0,1,2,6]]
        assert np.allclose(Z@h.fit(Z,y[ii]),X[ii]@b,atol=1e-7)
    est=points(b)
    z,bs=h.lopo(X,y,ids)
    sig=[h.jack(v) for v in points(bs)]
    p=np.zeros_like(z)
    for i in np.unique(ids):
        tr=ids!=i
        bb=restricted(X[tr],y[tr]);p[~tr]=X[~tr]@bb
    fixed=h.loss(y,p);free=h.loss(y,z)
    sr=pd.DataFrame(dict(fold=ids+1,index_within_fold=pd.Series(ids).groupby(ids).cumcount()+1,p1_constant_points=expit(p),p1_free_points=expit(z)))
    sr.to_csv(folder/(k+'_predictions.csv'),index=False)
    return dict(study=k,h1=est[0],h6=est[1],difference=est[2],se1=sig[0],se6=sig[1],se_difference=sig[2],
        nll_fixed_points=fixed.mean(),nll_free_points=free.mean(),gain=(fixed-free).mean(),n_improved=(pd.Series(fixed-free).groupby(ids).mean()>0).sum(),IDs=len(np.unique(ids)))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for k in ['Mizell','Wang','Zajkowski']:
        d=h.obtain(k,a.raw,False)
        if k=='Wang':d=d[d.age>=18]
        rows.append(calc(k,d,a.out))
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    pd.DataFrame(rows).to_csv(a.out/'scale.csv',index=False)
if __name__=='__main__':main()
