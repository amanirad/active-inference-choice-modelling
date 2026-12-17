"""Independent aggregate checks. Run from this file's directory."""
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.special import softmax,expit,log_expit
from csv import DictWriter
def write(name,rows):
    with (Path(__file__).resolve().parent/(name+'.csv')).open('w',newline='') as out:
        table=DictWriter(out,fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
def bifulco():
    # ETRR 6 (2014), p.68, Table 6. Columns are fastest and most reliable.
    observed=np.array([[76.07,22.50],[70,14.23],[54.54,21.36],
                       [69,21.50],[63,19],[37.27,33.45],
                       [68.50,23.50],[47.50,31.50],[43.75,23.13]])/100
    observed=np.c_[observed[:,0],1-observed.sum(axis=1),observed[:,1]]
    fmt=np.repeat(np.arange(3),3)
    rel=np.tile(np.arange(3),3)
    outcomes=[]
    scores=[]
    # Estimate log-odds coefficients independently by solving the grouped MNL score.
    for spec,groups in [('pooled',0*rel),('forecast',np.where(rel==2,1,0)),('accuracy',rel)]:
        Q=np.zeros_like(observed)
        for f in range(3):
            for g in np.unique(groups):
                train=observed[(fmt!=f)&(groups==g)]
                def p(beta):return softmax(np.r_[0,beta])
                sol=root(lambda b:(train-p(b)).sum(axis=0)[1:],np.zeros(2),tol=1e-12)
                Q[(fmt==f)&(groups==g)]=p(sol.x)
                assert np.max(np.abs(p(sol.x)-train.mean(axis=0)))<1e-10
        abs_pp=np.abs(observed-Q)*100
        loss=-np.sum(observed*np.log(Q),axis=1)
        for i,(f,g) in enumerate(zip(fmt,rel)):
            outcomes.append({'spec':spec,'format':f+1,'accuracy':g+1,'loss':loss[i],'mae_pp':abs_pp[i].mean(),
                             **{f'observed_{j+1}':observed[i,j] for j in range(3)},**{f'predicted_{j+1}':Q[i,j] for j in range(3)}})
        counts=np.array([[18,2],[11,9],[6,14]])
        joint=np.array([counts[groups[:3]==g].sum(axis=0) for g in np.unique(groups)])/60
        MI=np.sum(joint*np.log(joint/np.outer(joint.sum(1),joint.sum(0))))
        scores.append({'spec':spec,'MI':MI,'mean_loss':loss.mean(),'mae_pp':abs_pp.mean(),**{f'mean_loss_{f+1}':loss[fmt==f].mean() for f in range(3)}})
        print(scores[-1])
    write('bifulco_by_cell',outcomes)
    write('bifulco_means',scores)
def denant():
    # TR-B 37 (2003), p.375 Table 1, p.376 Table 2, p.381 Table 3
    c=np.array([14,6,1,1,14,13,1,2,15,6])
    h=np.array([4,16,6,3,10,3,15,16,15,12])
    v=np.array([12.1,12.1,2.9,2.9,12.1,2.9,2.9,12.1,12.1,2.9])
    y=np.array([8,16,20,12,1,0,10,8,1,2])
    assert y.sum()==78
    t=np.arange(1,11)
    outcomes=[]
    scores=[]
    for terms,extra in [('price',[-c]),('net',[v-c]),('separate',[-c,v]),('price+round',[-c,t]),('net+round',[v-c,t]),('separate+round',[-c,v,t]),('price+round+highway',[-c,t,-h]),('separate+round+highway',[-c,v,t,-h])]:
        X=np.array([np.ones(10),*extra]).T
        def fit(train):
            A=X[train]
            est=root(lambda b:A.T@(30*expit(A@b)-y[train]),np.zeros(A.shape[1]),tol=1e-12)
            assert np.max(np.abs(est.fun))<1e-7
            return est.x
        b=fit(t>0)
        z=np.array([X[i]@fit(t!=t[i]) for i in range(10)])
        loss=-(y*log_expit(z)+(30-y)*log_expit(-z))/30
        scores.append({'terms':terms,'p2':expit(X[1]@b),'p10':expit(X[9]@b),'mean_loss':loss.mean(),'coef_intercept_first':str(list(map(float,b)))})
        print(scores[-1])
        for i in range(10):
            outcomes.append(dict(terms=terms,round=t[i],price=c[i],highway_price=h[i],value=v[i],purchases=y[i],opportunities=30,p_in=expit(X[i]@b),p_out=expit(z[i]),omitted_loss=loss[i]))
    write('denant_by_round',outcomes)
    write('denant_means',scores)
if __name__=='__main__':
    bifulco();denant()
