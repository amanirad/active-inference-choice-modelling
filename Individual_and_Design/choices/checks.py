"""Analytical model checks and reanalysis of published tables. No participant rows imputed."""
from pathlib import Path
import numpy as np
from scipy.special import expit, entr, logsumexp

from continuation import write
root=Path(__file__).resolve().parent

def entropy(p):return entr(p)+entr(1.-p)
def report(side,t,beta=1.,slope=12.,a=.15):
    """posterior q of high demand, conditional action logit, and value in units of future scale"""
    q=.5+side*np.array([3*a,-a])
    m=np.array([.25,.75])
    assert np.isclose(m@q,.5)
    gap=slope*beta*(q-t)
    log_prob=np.column_stack((-np.logaddexp(0,gap),-np.logaddexp(0,-gap)))
    log_prior=np.array([-np.logaddexp(0,slope*beta*(.5-t)),-np.logaddexp(0,-slope*beta*(.5-t))])
    log_g=m@log_prob
    B=-logsumexp(log_g)
    np.testing.assert_allclose(log_g+B,log_prior,atol=1e-12)
    expected_KL=m@((log_prior-log_prob)@np.exp(log_prior))
    expected_logsum=m@np.logaddexp(0,gap)-np.logaddexp(0,slope*beta*(.5-t))
    np.testing.assert_allclose([expected_KL,expected_logsum],B,atol=1e-12)
    return entropy(.5)-m@entropy(q),B/beta
def example():
    C=-.7*np.log(.9)-.3*np.log(.1)
    print('Preference cost, mismatch, state information:',C,C-entropy(.7),entropy(.7))
    print('Choice probability:',expit(2*(1-np.array([0.,.5,1.]))*entropy(.7)))
    rows=[]
    for t in np.arange(51,950)/1000:
        ia,va=report(1,t);ib,vb=report(-1,t)
        assert abs(ia-ib)<1e-12
        rows.append(dict(threshold=t,I_A=ia,I_B=ib,V_A=va,V_B=vb,
                         full=0.5,half=expit(.5*(va-vb)),chosen=expit(va-vb)))
        if t in [.2,.5,.8]:print(rows[-1])
    write('mirror.csv',rows)
    for beta in [.2,1,2]:
        for slope in [1,3,12]:
            for a in [.02,.1,.15]:
                for t in [.1,.3,.49,.51,.7,.9]:
                    va=report(1,t,beta,slope,a)[1]
                    vb=report(-1,t,beta,slope,a)[1]
                    assert (va-vb)*(t-.5)>0
                    assert abs(report(1,1-t,beta,slope,a)[1]-vb)<1e-11
    x=.63
    I,V=report(1,x,a=.00001)
    p=expit(12*(.5-x))
    assert abs(V/I - .25*12**2*p*(1-p)) < .001
    # Fee shifts and the cross-menu formula, allowing both scales to change.
    vals=[0.,report(1,.2)[1]-report(-1,.2)[1],report(1,.8,2)[1]-report(-1,.8,2)[1]]
    D=[]
    for k,X in enumerate(vals):
        fees=[]
        for r,prec in zip([0,.5,1],[.8,1.2,1.4]):
            lo=lambda c:prec*(.5*k-c+(1-r)*(.2+.9*X))
            fees.append(-lo(0)/(lo(1)-lo(0)))
        np.testing.assert_allclose(fees[1],np.mean(fees[::2]))
        D.append(fees[0]-fees[-1])
    np.testing.assert_allclose((D[2]-D[0])*vals[1],(D[1]-D[0])*vals[2])
def route():
    # Bifulco et al. Table 6. Format x accuracy x reported shares (route 1, route 3).
    pct=np.array([[[76.07,22.50],[70.,14.23],[54.54,21.36]],
                  [[69.,21.50],[63.,19.],[37.27,33.45]],
                  [[68.50,23.50],[47.50,31.50],[43.75,23.13]]])
    S=np.stack([pct[:,:,0],100-pct.sum(2),pct[:,:,1]],axis=2)/100
    assert np.all(S>0)
    rows=[];predictions=[]
    for level,ids in enumerate([[0,0,0],[0,0,1],[0,1,2]]):
        codes=np.array(ids)
        # Empirical information in a binary recommendation-correct indicator.
        hits=np.array([18,11,6])
        info=entropy(hits.sum()/60); loss=0.
        for group in np.unique(codes):
            k=hits[codes==group].sum()
            n=20*(codes==group).sum()
            info-=n/60*entropy(k/n)
            loss+=(-k*np.log(k/(n+1))-(n-k)*np.log((n-k)/(n+1)))/60
        cv=[]; abs_error=[]
        for f in range(3):
            pred=[]
            for j in range(3):
                train=S[np.arange(3)!=f][:,codes==codes[j]]
                share=train.mean(axis=(0,1))
                # Alternative constants with route 2 normalised to zero.
                theta=np.log(share/share[1])
                assert np.max(abs(np.exp(theta-logsumexp(theta))-share)) < 1e-12
                pred.append(share)
                predictions.append(dict(groups=level+1,held_format=f+1,accuracy=['high','middle','low'][j],
                                        **{f'observed_{l+1}':v for l,v in enumerate(S[f,j])},
                                        **{f'predicted_{l+1}':v for l,v in enumerate(share)}))
            cv.append(-np.sum(S[f]*np.log(pred))/3)
            abs_error.append(np.abs(S[f]-pred).mean())
        rows.append(dict(groups=level+1,label_information=info,binary_loo_score=loss,
                         prescriptive=cv[0],mixed=cv[1],augmented=cv[2],
                         mean_loss=np.mean(cv),mae_pp=np.mean(abs_error)*100,delta_information=0))
        print(rows[-1])
    write('routes.csv',rows);write('route_predictions.csv',predictions)
if __name__=='__main__':
    example()
    route()
