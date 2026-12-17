"""Temporal validation in Gershman (2018), Experiment 2, with regularised
individual logit coefficients. Read PERSONAL.md and BANDIT.md before use."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from bandit import N, ROOT, MODELS, read_source, histories, fit

LABELS = ('M', 'M+I', 'M+S', 'M+winner', 'B', 'B+I', 'C', 'C+I')
CONTRASTS = [('M', 'M+I'), ('M', 'M+S'), ('M', 'M+winner'), ('M+I', 'M+S'),
             ('M+I', 'M+winner'), ('M', 'B'), ('B', 'B+I'), ('B', 'C'), ('C', 'C+I')]
# Central scale one logit unit per training SD. Keep both alternatives.
SCALES = (0., .5, 1., 2.)


def objective(b, X, y, center, lam):
    eta = X @ b
    d = b-center
    val = np.logaddexp(0, (1-2*y)*eta).sum() + .5*lam*(d@d)
    grad = X.T @ (expit(eta)-y) + lam*d
    return val, grad


def regularised(X, y, center, tau, bound):
    """Independent Gaussian penalties. At most one coefficient is bounded."""
    lam = tau**-2

    def solve(A, mu):
        b = mu.copy()
        for _ in range(80):
            old, g = objective(b, A, y, mu, lam)
            if np.max(abs(g)) < 1e-8:
                return b
            p = expit(A@b)
            H = A.T @ (A*(p*(1-p))[:, None]) + lam*np.eye(len(b))
            move = np.linalg.solve(H, g)
            step = 1.
            while objective(b-step*move, A, y, mu, lam)[0] > old-1e-4*step*(g@move)+1e-12:
                step *= .5
                if step < 1e-12:
                    raise RuntimeError('Newton line search failed')
            b -= step*move
        raise RuntimeError('Convergence failed')

    b = solve(X, center)
    if bound and b[-1] < 0:
        # Diagonal penalty means the final coordinate contributes only a
        # constant to the restricted objective.
        b = np.r_[solve(X[:, :-1], center[:-1]), 0.]
    f, grad = objective(b, X, y, center, lam)
    assert f <= objective(center, X, y, center, lam)[0] + 1e-8
    if bound:
        assert b[-1] >= 0
        if b[-1] == 0:
            assert grad[-1] >= -1e-7
            grad = grad[:-1]
    assert np.max(abs(grad)) < 1e-7
    return b


def crosscheck(X, y, center, tau, bound, coef):
    """Solve the same constrained problem using a different algorithm."""
    bounds = [(None, None)] * X.shape[1]
    if bound:
        bounds[-1] = (0, None)
    alt = minimize(objective, np.zeros_like(center), jac=True, args=(X, y, center, tau**-2),
                   method='L-BFGS-B', bounds=bounds, options=dict(gtol=1e-8, ftol=2e-15, maxls=80))
    assert alt.success, alt.message
    assert np.max(abs(alt.x-coef)) < 1e-5
    return np.max(abs(expit(X@alt.x)-expit(X@coef)))


def paired(d):
    """d is one matched difference per person. Positive favours the right."""
    assert len(d) == N
    return dict(gain=d.mean(), sd=d.std(ddof=1), descriptive_se=d.std(ddof=1)/np.sqrt(N),
                median=np.median(d), better=int((d>1e-12).sum()), tied=int((abs(d)<=1e-12).sum()),
                worse=int((d < -1e-12).sum()))


def run(data, q, reports, verify):
    pid, block, t, c, r = data
    train = block <= 10
    y = (c == 1).astype(float)
    assert train.sum() == (~train).sum() == N*100
    assert np.array_equal(pid[~train], np.repeat(np.arange(1,N+1),100))
    # Every row conditions only on earlier trials of its own game.
    cols = histories(c, r, t, q)
    nll = {}
    max_err = 0.
    for label in LABELS:
        names, bound = MODELS[label]
        raw = np.column_stack([cols[x] for x in names])
        X = raw.copy()
        mu = raw[train,1:].mean(axis=0)
        sd = raw[train,1:].std(axis=0)
        assert np.all(sd > 0)
        X[:,1:] = (raw[:,1:]-mu)/sd
        center = fit(X[train], y[train], bound)
        # The pooled MLE's predictions must be invariant to rescaling.
        raw_fit = fit(raw[train], y[train], bound)
        assert np.max(abs(expit(X@center)-expit(raw@raw_fit))) < 1e-7
        for tau in SCALES:
            coefs = np.tile(center, (N, 1))
            if tau > 0:
                for i in range(N):
                    sel = train & (pid == i+1)
                    assert sel.sum() == 100
                    args = X[sel], y[sel], center, tau, bound
                    coefs[i] = regularised(*args)
                    if verify:
                        max_err = max(max_err, crosscheck(*args, coefs[i]))
            # Coefficients are frozen for all ten subsequent games.
            z = np.sum(coefs[pid[~train]-1]*X[~train], axis=1)
            L = np.logaddexp(0, (1-2*y[~train])*z)
            assert np.isfinite(L).all()
            loss = L.reshape(N, 100).mean(axis=1)
            nll[tau, label] = loss
            base = dict(q=q, model=label, tau=tau)
            bonus = coefs[:, -1]/sd[-1] if bound else None
            row = dict(**base, nll=loss.mean(), descriptive_se=loss.std(ddof=1)/np.sqrt(N),
                       brier=np.mean((expit(z)-y[~train])**2),
                       zeros=int((bonus == 0.).sum()) if bound else '',
                       bonus_q25=np.quantile(bonus,.25) if bound else '',
                       bonus_median=np.median(bonus) if bound else '',
                       bonus_q75=np.quantile(bonus,.75) if bound else '')
            reports['scores'].append(row)
            for j in range(N):
                reports['people'].append(dict(**base, participant=j+1, nll=loss[j],
                                              bonus=bonus[j] if bound else ''))
            for group, mask in [('trial1', t[~train] == 1), ('trial2', t[~train] == 2),
                                ('trials3-10', t[~train] >= 3)]:
                reports['stages'].append(dict(**base, subset=group, n=int(mask.sum()), nll=L[mask].mean()))
    for tau in SCALES:
        print(f'q={q}, tau={tau:g}', ' '.join(f'{k}={nll[tau,k].mean():.6f}' for k in LABELS))
        for left, right in CONTRASTS:
            change = nll[tau,left]-nll[tau,right]
            reports['contrasts'].append(dict(q=q, tau=tau, left=left, right=right, **paired(change)))
            if tau > 0:
                # Does personalisation change the incremental gain of the right model?
                delta = change-(nll[0.,left]-nll[0.,right])
                reports['interactions'].append(dict(q=q, tau=tau, left=left, right=right,
                                                    **paired(delta)))
        if tau > 0:
            for model in LABELS:
                reports['pooling'].append(dict(q=q, tau=tau, model=model,
                                               **paired(nll[0.,model]-nll[tau,model])))
    if verify:
        print('Largest training probability difference from L-BFGS-B', max_err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--file', type=Path, default=ROOT/'data2.csv')
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--verify', action='store_true', help='Use a second solver on every personal fit')
    args = parser.parse_args()
    data = read_source(args.file, args.download)
    reports = {k:[] for k in ('scores','contrasts','pooling','interactions','stages','people')}
    for q in (10, 1):
        run(data, q, reports, args.verify)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in reports.items():
        with (args.out/f'personal_{name}.csv').open('w', newline='', encoding='utf-8') as dest:
            writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
