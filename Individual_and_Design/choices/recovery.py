"""Closed-loop model recovery for Gershman (2018), Experiment 2.
Requires NumPy and SciPy. See RECOVERY.md for definitions and source links.
"""
import os
for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
SHA_LF = 'a22fbf4abc59ab858726b10783717e889bfa811ac6c14a162880d14e502c0dee'
N, G, T = 44, 20, 10
NAMES = ('M', 'M+I', 'M+S', 'M+U', 'C')
TERMS = ('intercept','V','I','S','U','R','D','R2')
COLS = ([0,1], [0,1,2], [0,1,3], [0,1,4], [0,1,5,6,7])
TOL = 1e-12


def panel(mu, q, *, beta=None, rng=None, observed=None, reward_var=1):
    """True means govern synthetic reward generation only, never the logits."""
    assert (observed is None) == (beta is not None and rng is not None)
    ng = N*G
    n, s = np.zeros((2, ng, 2))
    repeat = np.zeros(ng)
    X = np.empty((ng, T, len(TERMS)))
    y = np.empty((ng, T))
    rows = np.arange(ng)
    for t in range(T):
        v = q/(n + q/100.)
        m = s * v / q
        V = m[:,0]-m[:,1]
        S = np.sqrt(v)
        I = .5*np.log1p(v/q)
        U = (n == 0).astype(float)
        x = np.column_stack((np.ones(ng), V, I[:,0]-I[:,1], S[:,0]-S[:,1],
            U[:,0]-U[:,1], repeat, V/np.sqrt(v.sum(axis=1)), repeat*(t == 1)))
        X[:,t] = x
        if observed is None:
            arm = (rng.random(ng) >= expit(x @ beta)).astype(int)
            reward = mu[rows,arm] + np.rint(np.sqrt(reward_var)*rng.standard_normal(ng))
        else:
            arm = observed[:,t,0]-1
            reward = observed[:,t,1]
        y[:,t] = 1-arm
        repeat = 1-2*arm
        n[rows,arm] += 1
        s[rows,arm] += reward
    assert np.allclose(X[:,1,2], -.5*np.log((1+100/q)/(1+100/(100+q)))*X[:,1,5])
    return X.reshape(N,-1,len(TERMS)), y.reshape(N,-1)


def fit(X, y):
    """All five MLEs. A nonpositive bonus score at zero gives a boundary MLE."""
    coefs = np.zeros((len(NAMES),len(TERMS)))
    for j,cols in enumerate(COLS):
        z = X[:,cols].T.copy()
        b = coefs[0,cols].copy()
        if j in (1,2,3) and z[-1] @ (y-expit(b @ z)) <= 0:
            coefs[j] = coefs[0]
            continue
        for _ in range(45):
            p = expit(b @ z)
            g = z @ (y-p)
            if np.max(np.abs(g)) < 1e-7:
                break
            b += np.linalg.solve((z*(p*(1-p))) @ z.T, g)
        else:
            raise RuntimeError('Newton iterations did not converge')
        if j in (1,2,3) and b[-1] < -1e-8:
            raise RuntimeError('Bonus constraint failure')
        coefs[j,cols] = b
    return coefs


def evaluate(X, y, folds):
    losses = np.zeros(len(NAMES))
    for test in folds:
        train = np.ones(N, dtype=bool)
        train[test] = False
        est = fit(X[train].reshape(-1,len(TERMS)),y[train].ravel())
        pred = X[test].reshape(-1,len(TERMS)) @ est.T
        losses += np.logaddexp(0, (1-2*y[test].reshape(-1,1))*pred).sum(axis=0)
    return losses / y.size


def save(output, fields, records):
    with output.open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--file',type=Path,default=ROOT/'data2.csv')
    ap.add_argument('--out',type=Path,default=ROOT)
    ap.add_argument('--reward-var', type=int, default=1, choices=(1,10),
                    help='Variance of synthetic Gaussian rewards before rounding')
    ap.add_argument('--q',type=float,default=10,choices=(1,10))
    ap.add_argument('--seed',type=int,default=20261214)
    ap.add_argument('--reps',type=int,default=1000)
    ap.add_argument('--folds',type=int,default=4,choices=(2,4,11,22,44))
    args = ap.parse_args()
    assert args.reps >= 2
    raw = args.file.read_bytes()
    if hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest() != SHA_LF:
        raise ValueError('Unexpected data version. See RECOVERY.md.')
    a = np.loadtxt(args.file,dtype=int,delimiter=',',skiprows=1)
    assert np.array_equal(a[:,:3],np.indices((N,G,T)).reshape(3,-1).T+1)
    a = a.reshape(N*G,T,8)
    assert np.all(a[:,:,3:5] == a[:,:1,3:5])
    mu = a[:,0,3:5].copy()
    X,y = panel(None, args.q, observed=a[:,:,5:7])
    calibrations = fit(X.reshape(-1,len(TERMS)), y.ravel())
    del X, y, a, raw
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/'recovery_calibration.csv', ['generator',*TERMS],
         [[name,*b] for name,b in zip(NAMES,calibrations)])
    print(f'q={args.q:g}, reward variance={args.reward_var}, seed={args.seed}, {args.folds} folds, {args.reps} panels per generator')
    print('Generator', *NAMES, 'tie | I beats S | mean NLL(S) - NLL(I)', flush=True)
    summary, comparisons, logs = [], [], []
    for j, (name, beta) in enumerate(zip(NAMES,calibrations)):
        loss = np.empty((args.reps,len(NAMES)))
        for r in range(args.reps):
            key = [args.seed, int(args.q), j, r]
            if args.reward_var != 1:
                key.append(args.reward_var-1)
            rng = np.random.default_rng(key)
            folds = rng.permutation(N).reshape(args.folds,-1)
            X, y = panel(mu, args.q, beta=beta, rng=rng, reward_var=args.reward_var)
            loss[r] = evaluate(X,y,folds)
            logs.append([name,r+1,*loss[r]])
        top = (loss <= loss.min(axis=1,keepdims=True)+TOL)
        tie = top.sum(axis=1) > 1
        hits = np.r_[(top & ~tie[:,None]).sum(axis=0),tie.sum()]
        assert hits.sum() == args.reps
        for candidate,k in zip((*NAMES,'tie'),hits):
            f = k/args.reps
            summary.append([name,candidate,k,args.reps,f,np.sqrt(f*(1-f)/args.reps)])
        d = loss[:,2]-loss[:,1]
        k = int((d>TOL).sum())
        f = k/args.reps
        comparisons.append([name,k,int((d < -TOL).sum()),int((abs(d)<=TOL).sum()),
                            args.reps,f,np.sqrt(f*(1-f)/args.reps),d.mean(),d.std(ddof=1)/np.sqrt(args.reps)])
        print(name,*hits,'|',k,'|',f'{d.mean():.8f}',flush=True)
    save(args.out/'recovery_selection.csv',['generator','selected','count','panels','fraction','mcse'],summary)
    save(args.out/'recovery_I_vs_S.csv',['generator','I_wins','S_wins','ties','panels','fraction_I','mcse_I',
                                         'mean_nll_S_minus_I','mcse_mean_difference'],comparisons)
    save(args.out/'recovery_losses.csv',['generator','panel',*NAMES],logs)


if __name__ == '__main__':
    main()
