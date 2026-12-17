"""Nested participant jackknife for the out-of-sample difference in loss."""
import study
from study import np, pd, Path, argparse, fit, loss, prepare, first_features, jack
from itertools import combinations
def estimate(k,d):
    c,r,s,H,*_=prepare(d)
    a=first_features(c,r,H)
    use=a['L']!=0
    y,ss=a['y'][use],s[use]
    X=a['G'][use]
    ids=np.unique(ss);N=len(ids)
    w=np.bincount(ss)
    def per_id(omit):
        keep=np.ones(N,bool)
        keep[list(omit)]=False
        tr=keep[ss]
        fitmat=[fit(X[tr,:j],y[tr]) for j in [6,7,8]]
        betas=np.stack([np.pad(b,(0,8-len(b))) for b in fitmat],1)
        all_scores=loss(y[~tr,None],X[~tr]@betas)
        return [all_scores[ss[~tr]==i].sum(0) for i in omit]
    gain=lambda z:z[...,:2]-z[...,2,None]
    L=np.stack([per_id([i])[0] for i in ids])
    deleted=np.zeros_like(L)
    for i,j in combinations(ids,2):
        u,v=per_id([i,j])
        deleted[i]+=v;deleted[j]+=u
    d=deleted/(len(ss)-w[:,None])
    val=gain(L.sum(0)/len(ss));se=jack(gain(d))
    print(k,val,se,flush=True)
    return [dict(study=k,reference=ref,gain=val[i],jackknife_se=se[i],deletion_min=min(gain(d)[:,i]),deletion_max=max(gain(d)[:,i])) for i,ref in enumerate(['switch','common'])]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for k in ['Mizell','Wang','Zajkowski']:
        frame=study.obtain(k,a.raw,False)
        if k=='Wang':frame=frame[frame.age>=18]
        rows.extend(estimate(k,frame))
    pd.DataFrame(rows).to_csv(a.out/'jackknife.csv',index=False)
