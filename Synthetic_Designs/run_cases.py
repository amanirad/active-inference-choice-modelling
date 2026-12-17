"""Simulate route and consumer choices and check state-space forecasts.
Python 3, numpy, scipy, matplotlib. No human data. All random seeds fixed.
"""
from pathlib import Path
import csv, itertools
import numpy as np
from scipy.special import xlogy, digamma, expit
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def H(p):
    p=np.asarray(p); return -xlogy(p,p)-xlogy(1-p,1-p)
def route(z,r,full=0):
    # Y=1 with marginal .7; posterior P(S=1|Y) for two signal values
    p=.7; post=np.array([p+(1-p)*z,p*(1-z)]); w=np.array([p,1-p]); nxt=p+r*(post-p)
    ig=H(p)-w@H(post); vr=w@((post-p)**2); voi=w@np.maximum(nxt,1-nxt)-p
    return np.array([ig,vr,voi])*(1-full)
def consumer(a,c,full=0):
    post=np.array([(a+1)/(2*a+1),a/(2*a+1)])
    ig=np.log(2)+digamma(a+1)-digamma(2*a+1)
    vr=np.mean((post-.5)**2); voi=np.maximum(post,c).mean()-max(.5,c)
    return np.array([ig,vr,voi])*(1-full)
# Each grid cell is a fresh two-decision problem. A known current utility premium x varies independently.
# Full feedback supplies the informative observation regardless of current choice.
# Fit on specified levels, extrapolate/interpolate to omitted levels (not merely new draws at same grid).
def grid(domain,test=False):
    if domain=='route':
        zz=[.25,.75] if test else [0,.5,1]; rr=[.2,.65,.9] if test else [0,.4,.8,1]
        rows=[(x,z,r,f,*route(z,r,f)) for x,z,r,f in itertools.product([-.3,0,.3],zz,rr,[0,1])]
    else:
        aa=[2,6,15] if test else [1,4,10,30]; cc=[.53,.62,.68] if test else [.5,.56,.65,.75]
        rows=[(x,a,c,f,*consumer(a,c,f)) for x,a,c,f in itertools.product([-.3,0,.3],aa,cc,[0,1])]
    return np.array(rows,float)
models=['EU','IG unit','IG free','Variance bonus','VOI unit','VOI free']
def design(g,m):
    x,ig,vr,voi=g[:,0],g[:,4],g[:,5],g[:,6]
    return {'EU':x[:,None],'IG unit':(x+ig)[:,None],'IG free':np.column_stack([x,ig]),'Variance bonus':np.column_stack([x,vr]),'VOI unit':(x+voi)[:,None],'VOI free':np.column_stack([x,voi])}[m]
def fit(X,k,n):
    def f(b):
        l=X@b; return np.sum(n*np.logaddexp(0,l)-k*l), X.T@(n*expit(l)-k)
    res=minimize(f,np.ones(X.shape[1])*2,jac=True,method='L-BFGS-B',bounds=[(0,1000)]+[(None,None)]*(X.shape[1]-1),options={'ftol':1e-12,'gtol':1e-7,'maxiter':1000})
    if not res.success and np.max(np.abs(res.jac))>1e-3: raise RuntimeError(res.message)
    return res.x,res.fun
rng=np.random.default_rng(86026); n=100; reps=60
lossrows=[]; recrows=[]; coefrows=[]; cells=[]; choices=[]
for domain in ['route','consumer']:
    tr,te=grid(domain),grid(domain,True)
    for split,g in [('train',tr),('test',te)]:
        for row in g: cells.append([domain,split,*row])
    for truth,b in [('EU',[2]),('IG unit',[2]),('Variance bonus',[2,8 if domain=='route' else 20]),('VOI unit',[2])]:
        p=expit(design(tr,truth)@b); pt=expit(design(te,truth)@b)
        scores={m:[] for m in models}; counts={m:0 for m in models}; estimates=[]
        for rep in range(reps):
            k=rng.binomial(n,p); kt=rng.binomial(n,pt); bics={}
            for split,gg,kk,pp in [('train',tr,k,p),('test',te,kt,pt)]:
                for cell,(row,success,probability) in enumerate(zip(gg,kk,pp)):
                    choices.append([domain,truth,rep+1,split,cell+1,*row,int(success),n,float(probability)])
            for m in models:
                X=design(tr,m); bh,nll=fit(X,k,n); l=design(te,m)@bh
                scores[m].append(np.sum(n*np.logaddexp(0,l)-kt*l)/(n*len(te)))
                bics[m]=2*nll+len(bh)*np.log(n*len(tr))
                if m==truth: estimates.append(bh)
            counts[min(bics,key=bics.get)]+=1
        for m in models: lossrows.append([domain,truth,m,np.mean(scores[m]),np.std(scores[m],ddof=1)])
        for m in models: recrows.append([domain,truth,m,counts[m],reps])
        e=np.array(estimates)
        for j,v in enumerate(b): coefrows.append([domain,truth,j,v,e[:,j].mean(),np.sqrt(np.mean((e[:,j]-v)**2))])
# Conditional forecasting sensitivity. External state labels available in validation, irrelevant context independent.
rng=np.random.default_rng(20261214)
def outcomes(n):
    s=rng.binomial(1,.7,n); c=rng.binomial(1,.5,n); y=rng.binomial(1,np.where(s==1,.9,.2333333333333333)); return s,c,y
s,c,y=outcomes(400); st,ct,yt=outcomes(10000); state_rows=[]
for label,K,g,gt in [('Pooled',1,np.zeros_like(s),np.zeros_like(st)),('Relevant state',2,s,st),('State plus context',4,2*s+c,2*st+ct)]:
    counts=np.bincount(g,minlength=K); successes=np.bincount(g,weights=y,minlength=K); probs=successes/counts
    def ll(y,p): return -np.sum(xlogy(y,p)+xlogy(1-y,1-p))
    nll=ll(y,probs[g]); test=ll(yt,probs[gt])/len(yt); amb=(counts/counts.sum())@H(probs); ig=H(y.mean())-amb
    state_rows.append([label,K,2*nll+K*np.log(len(y)),test,amb,ig,expit(2*ig)])
def write(name,header,rows):
    with open(OUT/name,'w',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
write('choice_logloss.csv',['domain','generator','fitted_model','mean_test_logloss','sd_test_logloss'],lossrows)
write('model_recovery.csv',['domain','generator','selected_model','count','replicates'],recrows)
write('parameter_recovery.csv',['domain','generator','parameter_index','true','mean','rmse'],coefrows)
write('design.csv',['domain','split','current_utility_premium','signal_strength_or_prior_a','persistence_or_fallback','full_feedback','information_gain_difference','variance_reduction_difference','VOI_difference'],cells)
write('synthetic_choices.csv',['domain','generator','replicate','split','cell','current_utility_premium','signal_strength_or_prior_a','persistence_or_fallback','full_feedback','information_gain_difference','variance_reduction_difference','VOI_difference','choose_A_count','n_choices','true_probability_A'],choices)
write('synthetic_forecasts.csv',['split','observation','state','context','outcome'],[[split,j+1,int(ss),int(cc),int(yy)] for split,sss,ccc,yyy in [('train',s,c,y),('test',st,ct,yt)] for j,(ss,cc,yy) in enumerate(zip(sss,ccc,yyy))])
write('state_validation.csv',['model','parameters','train_BIC','test_logloss','ambiguity','information_gain','illustrative_choice_probability'],state_rows)
# Independent checks of formulas and limiting cases
assert np.allclose(route(1,0),[H(.7),.21,0]); assert np.isclose(route(1,.5)[2],.09)
assert np.isclose(route(1,1)[2],.3); assert np.isclose(consumer(1,.5)[2],1/12)
assert np.isclose(consumer(1,.7)[2],0); assert np.isclose(consumer(10,.5)[2],1/84)
assert np.allclose(route(1,1,1),0); assert np.allclose(consumer(1,.5,1),0)
assert np.isclose(consumer(1,.5)[0],np.log(2)-.5)
# Figure: exact probabilities, same axes and units, no simulated points.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':8,'legend.fontsize':7.5})
fig,ax=plt.subplots(1,2,figsize=(7.1,2.25),sharey=True,layout='constrained')
for a,xx,features,title,xlab in [(ax[0],np.linspace(0,1,301),lambda r:route(1,r),'a  Route choice','State persistence'),(ax[1],np.linspace(.5,.75,301),lambda c:consumer(1,c),'b  Consumer choice','Future fallback quality')]:
    f=np.array([features(v) for v in xx]); a.plot(xx,np.full(len(xx),.5),color='0.35',ls=':',lw=1.6,label='Expected utility'); a.plot(xx,expit(2*f[:,0]),color='#38598a',lw=1.8,ls='--',label='Information gain'); a.plot(xx,expit(2*f[:,2]),color='#b54d36',lw=1.8,label='Instrumental VOI'); a.set(xlabel=xlab,ylim=(.47,.8),title=title); a.set_yticks([.5,.6,.7,.8]); a.grid(axis='y',alpha=.18); a.title.set_position((0,1)); a.title.set_ha('left')
ax[0].set_ylabel('Probability of choosing A'); ax[0].legend(frameon=False,loc='upper left',bbox_to_anchor=(.01,.89)); ax[0].axvline(2/7,color='0.65',lw=.8,ls=':'); ax[1].axvline(2/3,color='0.65',lw=.8,ls=':')
fig.savefig(ROOT/'case_predictions.pdf'); fig.savefig(ROOT/'case_predictions.png',dpi=300); plt.close(fig)
print('State validation:',state_rows)
for d in ['route','consumer']:
    print(d)
    for t in ['EU','IG unit','Variance bonus','VOI unit']:
        print(t,[(r[2],round(r[3],5)) for r in lossrows if r[:2]==[d,t]],[(r[2],r[3]) for r in recrows if r[:2]==[d,t] and r[3]])
