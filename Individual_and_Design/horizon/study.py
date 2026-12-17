"""Conditional prediction, forced history support and feedback value in three Horizon studies."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import hashlib, argparse
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd
from scipy.special import expit, softmax, ndtr, entr, xlogy
from scipy.optimize import brentq
from scipy.stats import norm
from itertools import product
sources={
'Mizell':('lifespan.csv','https://osf.io/download/ne56j/','2e79bf4eff3da3abdc054a42155de909be35023590874f8db2179a5340b68284'),
'Wang':('wang.csv','https://raw.githubusercontent.com/wangxsiyu/Paper_PlosCB_2026_RandomDeterministicNoise/3c945430d3885b53a6b86b316a382e21e4ef2b47/data/Imported_EE_blinkCuriosity_2016S.csv','d65bcf57d8f56b200434cb3d9f53cfc16f148c6e086afab07b27cfcb18cb051c'),
'Zajkowski':('TMS.tab','https://dataverse.harvard.edu/api/access/datafile/3012333?format=tab','6c39f7aaf895133f384f5df0d4be71caa820f7a81332b92efc08fce9b0bb65cb'),
'Mizell86':('age.csv','https://osf.io/download/2r5pz/','232bac17a3193026fb4d50b924ce706de7937452fa8720f5709749ab27b5092c')}
def obtain(name,root,download):
    file,url,sha=sources[name]
    path=root/file
    if download and not path.exists():
        root.mkdir(exist_ok=True,parents=True)
        with urlopen(Request(url,headers={'User-Agent':'HorizonAnalysis/1.0 (academic replication of doi:10.7910/DVN/CZT6EE)'} if name=='Zajkowski' else {}),timeout=120) as src: raw=src.read()
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Check release '+name)
        path.write_bytes(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    d=pd.read_csv(path,low_memory=False,sep='\t' if name=='Zajkowski' else ',')
    if name=='Wang':
        d=d.rename(columns={f'{w}_{i}':w[0]+str(i) for w in ['choice','reward'] for i in range(1,11)})
        d['gameLength']=np.where(d.c10.isna(),5,10)
    return d
def prepare(d):
    C=d[['c'+str(i) for i in range(1,11)]].to_numpy()
    r=d[['r'+str(i) for i in range(1,11)]].to_numpy()
    assert np.array_equal(np.isfinite(C),np.arange(10)<d.gameLength.values[:,None])
    assert np.array_equal(np.isfinite(C),np.isfinite(r)) and np.isin(C[np.isfinite(C)],[1,2]).all()
    idx=pd.factorize(d.subjectID,sort=True)[0]
    h=(d.gameLength.values==10).astype(float)
    key=np.c_[C[:,:4],r[:,:4]]
    templ=np.unique(key,axis=0,return_inverse=True)[1].reshape(-1)
    first=~pd.DataFrame({'s':idx,'k':templ}).duplicated().values
    if 'uc' in d:assert np.all((C[:,:4]==2).sum(1)==d.uc)
    return C,r,idx,h,templ,first

def history(C,r,t,prior=144.,q=64.):
    a=C[:,:t-1]; b=r[:,:t-1]
    mask=a[:,:,None]==np.array([1,2])
    n=mask.sum(axis=1)
    assert (n>0).all() and (n.sum(1)==t-1).all()
    S=(mask*(b-50)[:,:,None]).sum(axis=1)
    v=q/(n+q/prior);m=S*v/q
    gap=lambda A:A[:,0]-A[:,1]
    return n,S,gap(m),v/np.sqrt(v+q),gap(.5*np.log1p(v/q)),gap(S/n)
def design(n,S):
    # Equal construction probabilities. Integrate a rounded and clipped normal
    # observation on 1..100. The posterior uses continuous Gaussian past likelihoods.
    pairs=[]
    for a,j,d in product([40,60],[0,1],[-20,-12,-8,-4,4,8,12,20]):
        p=[a,a];p[j]+=d;pairs.append(p)
    states=np.asarray(pairs,float)-50
    P=softmax((S@states.T-.5*n@(states**2).T)/64,axis=1)
    pos=(states[:,0]>states[:,1]).astype(float)
    need=P@pos
    value=P@(states[:,0]-states[:,1])
    def information(j):
        cut=np.r_[-np.inf,np.arange(1.5,100,1.),np.inf]
        K=np.diff(ndtr((cut[None,:]-50-states[:,j,None])/8),axis=1)
        assert np.allclose(K.sum(1),1)
        pred=P@K
        full=entr(pred).sum(1)-P@entr(K).sum(1)
        joint=(P*pos)@K
        other=(P*(1-pos))@K
        assert np.allclose(joint+other,pred)
        best=entr(need)+entr(1-np.clip(need,0,1))+entr(pred).sum(1)-(entr(joint)+entr(other)).sum(1)
        assert best.min()>-1e-10 and (full-best).min()>-1e-10
        return full,best
    i,b=information(0);j,c=information(1)
    return value,2*need-1,i-j,b-c

def fit(X,y):
    beta=np.zeros(X.shape[1])
    for _ in range(50):
        p=expit(X@beta)
        g=X.T@(y-p)
        if max(abs(g))<1e-7:return beta
        beta+=np.linalg.solve(X.T@(X*(p*(1-p))[:,None]),g)
    raise RuntimeError('score equations')
def loss(y,x):
    return np.logaddexp(0,(1-2*y)*x)
def jack(x):
    return np.std(x,axis=0,ddof=0)*np.sqrt(len(x)-1)
def lopo(X,y,idx):
    assert np.linalg.matrix_rank(X)==X.shape[1]
    z=np.full(len(y),np.nan);bs=[]
    for i in np.unique(idx):
        tr=idx!=i
        b=fit(X[tr],y[tr]);bs.append(b)
        z[~tr]=X[~tr]@b
    assert np.isfinite(z).all()
    return z,np.array(bs)
def first_features(C,r,h):
    n,S,d,g,I,x=history(C,r,5)
    R=3-2*C[:,3]
    L=np.sign(n[:,1]-n[:,0])
    k=I[L==1][0]
    assert np.allclose(I,k*L) and np.allclose(L,-.5*(3-2*C[:,:4]).sum(1))
    F=np.where(L==R,1,np.where(L==-R,-1,0))
    y=(C[:,4]==1).astype(float)
    # All coefficients on nuisance variables can differ by horizon.
    def byH(*args):
        A=np.column_stack(args)
        return np.c_[A,h[:,None]*A]
    X=byH(np.ones(len(y)),x/10,R)
    B=np.c_[X,L]
    G=np.c_[B,h*L]
    z=R*(r[:,3]-50)/10
    # Smooth bounded reward effect and last payoff. No count restriction on word order here.
    Q=byH(np.ones(len(y)),x/10,R,np.tanh(x/10),z)
    return dict(y=y,R=R,L=L,F=F,n=n,S=S,x=x,byH=byH,k=k,X=X,B=B,G=G,Q=Q)
rng=np.random.default_rng(76273)
out={}
def save(key,**entry):
    out.setdefault(key,[]).append(dict(study=study,**entry))
def paired(x):
    means=rng.choice(x,size=(10000,len(x)),replace=True).mean(1)
    return np.quantile(means,[.025,.975])
def run(name,data,full=True):
    global study
    study=name
    C,r,s,h,temp,first=prepare(data)
    D=first_features(C,r,h)
    y,L,R,F,x,k=[D[z] for z in ['y','L','R','F','x','k']]
    U=L!=0
    assert (np.abs(L[U])==1).all()
    save('support',IDs=len(np.unique(s)),games=len(s),long=int(h.sum()),free=int(len(s)+5*h.sum()),unequal=U.sum(),conflict=(F==1).sum(),
         unique_templates=len(np.unique(temp)),first_templates=first.sum(),H_overlap_within_ID=int((pd.DataFrame(dict(s=s,t=temp,h=h)).groupby(['s','t']).h.nunique()>1).sum()),
         k=k,rank_RL=np.linalg.matrix_rank(np.c_[R,L]),rank_with_history=np.linalg.matrix_rank(np.c_[3-2*C[:,:4],L]))
    print(name,'N',len(np.unique(s)),'games',len(s),'conflict',sum(F==1),flush=True)
    for mode,sel in [('opposed',F==1),('aligned',F==-1),('all_unequal',U),('equal_switch',L==0)]:
        tar=(L==(2*y-1)) if mode!='equal_switch' else R!=(2*y-1)
        Z=pd.DataFrame({'target':tar.astype(float),'H':h,'s':s,'gap':L*x})[sel]
        m=Z.groupby(['s','H']).target.mean().unstack().dropna()
        dd=(m[1]-m[0]).values;lo,hi=paired(dd)
        a,b=Z[Z.H==0],Z[Z.H==1]
        save('rates',group=mode,n1=len(a),n6=len(b),hits1=int(a.target.sum()),hits6=int(b.target.sum()),p1=a.target.mean(),p6=b.target.mean(),
             delta=b.target.mean()-a.target.mean(),pairs=len(dd),paired_delta=dd.mean(),ci_low=lo,ci_high=hi,mean_gap1=a.gap.mean(),mean_gap6=b.gap.mean())
    X,B,G,Q=[D[z] for z in ['X','B','G','Q']]
    models={'switch':X,'common':B,'flex':G,'smooth':Q,'smooth_common':np.c_[Q,L],'smooth_flex':np.c_[Q,L,h*L]}
    preds={}
    if full:
        v,w,mi,best=design(D['n'],D['S'])
        vi,wi,mi2,bi=design(D['n'][:64,::-1],D['S'][:64,::-1])
        assert np.allclose(np.c_[vi,wi,mi2,bi],-np.c_[v,w,mi,best][:64],atol=1e-9)
        expanded=np.c_[Q,L,h*L,D['byH'](v/10,w)]
        models.update(design=expanded,states=np.c_[expanded,D['byH'](mi*10)],winner=np.c_[expanded,D['byH'](best*10)])
        # Extra shape in information after the value and count regressors
        for label,a in [('joint',mi),('best',best)]:
            residual=a-expanded@np.linalg.lstsq(expanded,a,rcond=None)[0]
            save('shape',target=label,correlation_L=np.corrcoef(a,L)[0,1],residual_sd=residual.std(),sd=a.std(),opposite_unequal=(a[U]*L[U]<-1e-9).mean())
    for lab,A in models.items():
        a=A[U]; yy=y[U];ss=s[U]
        b=fit(a,yy)
        p,bs=lopo(a,yy,ss)
        preds[lab]=p
        save('first_lopo',model=lab,N=len(yy),parameters=len(b),nll=loss(yy,p).mean(),brier=np.mean((expit(p)-yy)**2),
             extra=b[-1],jack_se=jack(bs[:,-1]),loo_min=bs[:,-1].min(),loo_max=bs[:,-1].max())
        if lab in ['flex','smooth_flex']:
            # L is the signed less-sampled side and R the signed last forced side.
            # Under L=R both count and repetition favour repeating when positive.
            for label,fn in [('H1_L',lambda b:b[...,-2]),('H6_L',lambda b:b[...,-2]+b[...,-1]),('delta_L',lambda b:b[...,-1])]:
                save('coefficients',model=lab,parameter=label,estimate=fn(b),jack_se=jack(fn(bs)))
            if lab=='flex':
                for label,fn in [('H1_reward_per10',lambda b:b[...,1]),('H6_reward_per10',lambda b:b[...,1]+b[...,4]),('H1_last',lambda b:b[...,2]),('H6_last',lambda b:b[...,2]+b[...,5]),('delta_conflict',lambda b:b[...,-1]+b[...,5]),('delta_aligned',lambda b:b[...,-1]-b[...,5])]:
                    save('coefficients',model=lab,parameter=label,estimate=fn(b),jack_se=jack(fn(bs)))
    pairs=[('switch','flex'),('common','flex'),('smooth_common','smooth_flex')]
    if full:pairs += [('design','states'),('design','winner')]
    for m0,m1 in pairs:
        gain=loss(y[U],preds[m0])-loss(y[U],preds[m1])
        by=pd.Series(gain).groupby(s[U]).mean()
        save('contrasts',base=m0,extended=m1,delta=gain.mean(),person_mean=by.mean(),better=(by>1e-12).sum(),IDs=len(by),opposed=gain[F[U]==1].mean(),aligned=gain[F[U]==-1].mean())
    # Held-out records are scored twice with different training rules.
    # Use 5x5 crossed folds so subject and exact forced sequence never enter training.
    if full:
        ii=np.unique(s);it=np.unique(temp)
        ri=rng.permutation(len(ii))%5;rt=rng.permutation(len(it))%5
        for mode in ['file_dedup','crossed']:
            sel=U&first if mode=='file_dedup' else U
            for model in ['switch','common','flex']:
                a=models[model]
                if mode=='file_dedup':z=lopo(a[sel],y[sel],s[sel])[0]
                else:
                    z=np.full(len(s),np.nan)
                    for i,j in product(range(5),repeat=2):
                        test=(ri[s]==i)&(rt[temp]==j)&sel
                        train=(ri[s]!=i)&(rt[temp]!=j)&sel
                        assert not np.intersect1d(s[test],s[train]).size and not np.intersect1d(temp[test],temp[train]).size
                        z[test]=a[test]@fit(a[train],y[train])
                    z=z[sel]
                assert np.isfinite(z).all()
                save('robust',mode=mode,model=model,N=len(z),nll=loss(y[sel],z).mean(),brier=((y[sel]-expit(z))**2).mean())
        # Signed effects in long games, fit separately by physical trial.
        for t in range(5,11):
            A,Cpay,ss=C[h==1],r[h==1],s[h==1]
            n,S,d,g,I,m=history(A,Cpay,t)
            yy=(A[:,t-1]==1).astype(float);prev=3-2*A[:,t-2]
            less=np.sign(n[:,1]-n[:,0]); cnt=n[:,1]-n[:,0]; a=np.c_[np.ones(len(n)),m/10,prev]
            spec={'switch':a,'linear_count':np.c_[a,cnt],'less':np.c_[a,less],'IG':np.c_[a,I*10]}
            if np.linalg.matrix_rank(np.c_[a,cnt,I])==5:spec['count_plus_IG']=np.c_[a,cnt,I*10]
            for label,X in spec.items():
                z,bb=lopo(X,yy,ss)
                save('long_stages',trial=t,model=label,N=len(yy),nll=loss(yy,z).mean(),brier=((expit(z)-yy)**2).mean(),signed_last=fit(X,yy)[-1],jack_se=jack(bb[:,-1]))
        transfer(C[h==1],r[h==1],s[h==1])
    return [models,y,U,temp]
def transfer(C,r,s):
    # Fit the slope only at t=10 on the training IDs. Score both tests without updating that fit.
    from scipy.special import roots_hermitenorm
    for prior in [144.,64.,576.]:
        n,S,d,g,ig,m=history(C,r,9,prior)
        a=history(C,r,10,prior)[2]
        y9=C[:,8]==1;y10=C[:,9]==1
        b=np.zeros(len(a))
        for i in np.unique(s):
            train=s!=i
            b[~train]=brentq(lambda beta: a[train]@(expit(beta*a[train])-y10[train]),0,15)
        z=b*d
        def delta(res):
            x,w=roots_hermitenorm(res);w/=w.sum()
            fun=lambda k: np.logaddexp(0,z[:,None]+(b*g[:,k])[:,None]*x)@w
            return fun(0)-fun(1)
        D=delta(64);err=np.max(abs(D-delta(128)))
        assert err<1e-6
        diff=loss(y9,z+D)-loss(y9,z)
        dm=pd.Series(diff).groupby(s).mean().values
        lo,hi=paired(dm)
        save('transfer',prior=prior,q=64,n=len(a),low=b.min(),high=b.max(),terminal=loss(y10,b*a).mean(),
             current=loss(y9,z).mean(),future=loss(y9,z+D).mean(),increase=diff.mean(),slope_zero=((expit(z)-y9)*D).mean(),
             macro=dm.mean(),fixed_predictions_ci_low=lo,fixed_predictions_ci_high=hi,people_helped=(dm<0).sum(),quad_error=err)
def main(folder,raw,download):
    global study
    from scipy.stats import binom
    import itertools
    folder.mkdir(exist_ok=True,parents=True)
    frames={k:obtain(k,raw,download) for k in sources}
    a=frames['Wang']
    a=a[a.age>=18].copy()
    assert a.filename.nunique()==80 and a.subjectID.nunique()==79
    f=a[a.gameLength==10]
    accuracy=pd.Series((f.c10==1)==(f.trueMean_1>f.trueMean_2)).groupby(f.filename).agg(['sum','size'])
    p=pd.Series(binom.sf(accuracy['sum']-1,accuracy['size'],.5),index=accuracy.index)
    m=frames['Mizell']
    z=frames['Zajkowski']
    sets={'Mizell':m,'Wang':a,'Zajkowski':z}
    versions={'Mizell86':frames['Mizell86'],'Wang05':a[a.filename.map(p)<=.05],'Wang001':a[a.filename.map(p)<.001],
              'Wang80':a.assign(subjectID=a.filename),'Vertex':z[z.expt_name=='vertex'],'RFPC':z[z.expt_name=='RFPC']}
    assert [versions[k].filename.nunique() for k in ['Wang05','Wang001']]==[65,58]
    ans={k:run(k,data) for k,data in sets.items()}
    for k,data in versions.items():run(k,data,False)
    # Cross-study scoring. Exclude exact history matches in the training study.
    for k,v in itertools.permutations(sets,2):
        study=k
        def keys(d):
            C,r,*rest=prepare(d)
            return list(map(tuple,np.c_[C[:,:4],r[:,:4]]))
        excl=set(keys(sets[v]))
        A,y,U,_=ans[k];V,yy,P,_=ans[v]
        tr=U&np.array([z not in excl for z in keys(sets[k])])
        for lab in A:
            b=fit(A[lab][tr],y[tr])
            save('external',target=v,model=lab,train=tr.sum(),test=P.sum(),dropped=(U&~tr).sum(),nll=loss(yy[P],V[lab][P]@b).mean())
    for key,rows in out.items():pd.DataFrame(rows).to_csv(folder/(key+'.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    main(args.out,args.raw,args.download)
