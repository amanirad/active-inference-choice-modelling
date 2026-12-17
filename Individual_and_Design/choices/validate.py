import sys, csv, numpy as np
from scipy.special import expit,ndtr,entr
from scipy.optimize import minimize
from scipy.integrate import quad
import bandit
data=bandit.read_source(bandit.Path(sys.argv[1]) if len(sys.argv)>1 else bandit.ROOT/'data2.csv',False)
results=list(csv.DictReader(open('bandit_scores.csv')))
p,block,t,c,r=data
y=(c==1).astype(float)
for q in [10,1]:
 X=bandit.histories(c,r,t,q)
 maxcoef=maxprob=0
 for model in bandit.MODELS:
  names,positive=bandit.MODELS[model]
  Z=np.column_stack([X[i] for i in names])
  row=next(a for a in results if a['model']==model and int(a['q'])==q)
  b=np.array([float(row['full_'+n]) for n in names])
  def f(w):
   eta=Z@w
   return np.logaddexp(0,(1-2*y)*eta).mean(),(Z.T @ (expit(eta)-y))/len(y)
  opt=minimize(f,np.zeros(len(b)),method='L-BFGS-B',jac=True,bounds=[(None,None)]*(len(b)-1)+([(0,None)] if positive else [(None,None)]),options={'ftol':1e-15,'gtol':1e-11})
  maxcoef=max(maxcoef,max(abs(opt.x-b)))
  maxprob=max(maxprob,max(abs(expit(Z@b)-expit(Z@opt.x))))
 assert maxprob<1e-5
 print('L-BFGS-B check: max abs coef error and predicted probability gap',maxcoef,maxprob)
 z=np.column_stack([c==1,c==2]).reshape(44,20,10,2)
 n=(np.cumsum(z,axis=2)-z).reshape(-1,2)
 v=q/(n+q/100)
 def h(x): return entr(ndtr(x))+entr(ndtr(-x))
 def gy(i,j):
  g=v[i,j]/np.sqrt(v[i,j]+q)
  sg=-1 if j else 1
  def func(z): return h((X['V'][i]+sg*g*z)/np.sqrt(sum(v[i])-g*g))*np.exp(-z*z/2)/np.sqrt(2*np.pi)
  return quad(func,-np.inf,np.inf,epsabs=1e-13,epsrel=1e-13)[0]
 check=np.random.default_rng(630).choice(len(t),48,replace=False)
 err=max(abs(X['winner'][i]-(gy(i,1)-gy(i,0))) for i in check)
 assert err<1e-9
 print('Adaptive integration: max abs gap',err)
