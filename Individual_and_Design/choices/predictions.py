"""Export held-out probabilities on request and check terminal transfer uncertainty."""
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
import argparse, csv
from bandit import read_source, fit, MODELS, ROOT, N, BLOCKS, T
from continuation import write


def prior_features(actions, rewards):
    """One-pass independent implementation. Record inputs BEFORE observing each decision."""
    x = {k: np.empty(len(actions)) for k in ('intercept','V','R','R2','I','D','g1','g2')}
    for j, (arm, reward) in enumerate(zip(actions, rewards)):
        if j % T == 0:
            m, v = np.zeros(2), np.full(2, 100.)
            last = 0
        x['intercept'][j] = 1.
        x['V'][j] = m[0] - m[1]
        x['D'][j] = x['V'][j] / np.sqrt(v.sum())
        x['I'][j] = .5 * np.log((v[0]+10.)/(v[1]+10.))
        x['R'][j] = last
        x['R2'][j] = last if j % T == 1 else 0
        x['g1'][j], x['g2'][j] = v/np.sqrt(v+10.)
        i = arm-1
        last = 3-2*arm
        k = v[i]/(v[i]+10.)
        m[i] += k*(reward-m[i])
        v[i] *= (1-k)
    return x


def audit(data, output):
    s, game, t, c, r = data
    x = prior_features(c,r)
    # Alter every outcome at and beyond each cut point. Predictions for the
    # current choice and all preceding choices must have identical inputs.
    for cut in range(1,T+1):
        altered = prior_features(np.where(t>=cut,3-c,c),r+100*(t>=cut))
        for key in x:
            assert np.array_equal(x[key][t<=cut],altered[key][t<=cut])
    y = (c==1).astype(float)
    def nll(eta, test):
        return np.logaddexp(0,(1-2*y[test])*eta)
    labels = ['M','M+I','A','A+I','B','B+I','C','C+I']
    pred = {k:np.full(len(c),np.nan) for k in labels+['terminal_scale','terminal_scale_plus_continuation']}
    with (ROOT/'bandit_scores.csv').open() as f:
        ref = {z['model']:float(z['nll']) for z in csv.DictReader(f) if float(z['q'])==10}
    for name in labels:
        names, positive = MODELS[name]
        X = np.stack([x[k] for k in names],axis=1)
        for i in range(1,N+1):
            test = s==i
            b = fit(X[~test],y[~test],positive)
            pred[name][test] = X[test]@b
        np.testing.assert_allclose(nll(pred[name],slice(None)).mean(),ref[name],rtol=0,atol=1e-10)
    # Use an independent normal integration mesh for the terminal check.
    z = np.linspace(-10.,10.,501)
    w = np.exp(-z*z/2)
    w /= w.sum()
    def forecast(omitted, save=False):
        hold = np.isin(s,omitted)
        train = (t==10)&~hold
        d = x['V'][train]
        assert train.sum()==(N-len(omitted))*BLOCKS
        b = brentq(lambda a:d@(expit(a*d)-y[train]),0,20)
        ix = (t==9)&hold
        last = (t==10)&hold
        u = b*x['V'][ix]
        def future(g):
            return np.logaddexp(0,u[:,None]+b*x[g][ix,None]*z)@w
        D = future('g1')-future('g2')
        final = b*x['V'][last]
        if save:
            pred['terminal_scale'][ix] = u
            pred['terminal_scale_plus_continuation'][ix] = u+D
            for key in list(pred)[-2:]:
                pred[key][last] = final
        L = nll(u,ix)
        L1 = nll(u+D,ix)
        vals = np.array([nll(final,last), L, L1, L1-L, (expit(u)-y[ix])*D])
        return vals.reshape(len(vals),len(omitted),BLOCKS).mean(2).T
    ids = list(range(1,N+1))
    raw = np.concatenate([forecast([h],True) for h in ids])
    # For each deleted person i, independently predict each remaining person j
    # with only 42 people. One two-person exclusion suffices for either direction.
    deleted = np.zeros_like(raw)
    for i,j in combinations(ids,2):
        pi,pj = forecast([i,j])
        deleted[i-1] += pj/(N-1)
        deleted[j-1] += pi/(N-1)
    se = np.sqrt((N-1)/N*((deleted-deleted.mean(0))**2).sum(0))
    labels2 = ['trial10','trial9_current','trial9_continuation','trial9_excess_loss','trial9_derivative_at_zero']
    stats = [dict(metric=k,estimate=raw[:,j].mean(),jackknife_se=se[j],
                  deletion_min=deleted[:,j].min(),deletion_max=deleted[:,j].max())
             for j,k in enumerate(labels2)]
    with (ROOT/'transfer.csv').open() as f:
        row = next(csv.DictReader(f))
    np.testing.assert_allclose(raw.mean(0)[1:3],[float(row['myopic']),float(row['instrumental'])],
                               rtol=0,atol=1e-10)
    write('terminal_jackknife.csv',stats)
    print('Verified observed-history inputs and eight choice models.',stats)
    if output is not None:
        # A new file only. No actual choices, rewards or underlying arm means.
        with output.open('x',newline='',encoding='utf8') as f:
            out = csv.writer(f)
            out.writerow(['fold','game','trial']+['p1_'+k for k in pred])
            for j in range(len(s)):
                out.writerow([s[j],game[j],t[j]]+[expit(v[j]) if np.isfinite(v[j]) else '' for v in pred.values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=ROOT/'data2.csv')
    p.add_argument('--download',action='store_true')
    p.add_argument('--predictions',type=Path,help='Optional new file for the 8,800 rows of P(arm 1).')
    args=p.parse_args()
    audit(read_source(args.file,args.download),args.predictions)
