"""Choice comparisons using Experiment 2 from Gershman (Cognition 2018).

Run python bandit.py --download or place the source data2.csv alongside this
script first. Requires Python 3.9+, NumPy and SciPy. Outputs contain summaries
rather than the original trial records. Analysis is retrospective.
"""

import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.special import ndtr, entr

COMMIT = 'fcdc026528228db61c85e59e2c9fb865db08c699'
URL = f'https://raw.githubusercontent.com/sjgershm/exploration/{COMMIT}/data2.csv'
SHA = '577ae6c97ba8377006e9e32cad3f590712be04016dfe64b0c696e0e9ab8a46e2'
SHA_LF = 'a22fbf4abc59ab858726b10783717e889bfa811ac6c14a162880d14e502c0dee'
N, BLOCKS, T = 44, 20, 10
ROOT = Path(__file__).resolve().parent


def read_source(path, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'Place data2.csv at {path} or specify --download. Source: {URL}')
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA and hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != SHA_LF:
        raise ValueError('Source has changed. Check the file before reproducing the published results.')
    if not path.exists():
        path.write_bytes(raw)
    print('Source', URL, 'SHA256', digest)
    a = np.loadtxt(path, delimiter=',', skiprows=1, dtype=int)
    assert a.shape == (N*BLOCKS*T, 8)
    assert np.array_equal(a[:, :3], (np.indices((N, BLOCKS, T)).reshape(3, -1).T + 1))
    assert np.isin(a[:, 5], [1, 2]).all() and (a[:, 7] < 20000).all()
    # Columns mu1, mu2 are generative means hidden from participants. Use
    # them ONLY for an audit of the realized absolute scale of reward noise.
    residuals = a[:, 6] - a[np.arange(len(a)), 2 + a[:, 5]]
    print('N', N, 'trials', len(a), 'max RT', a[:, 7].max(),
          'descriptive residual RMS', np.sqrt(np.mean(residuals**2)))
    return a[:, [0, 1, 2, 5, 6]].T


def sign_gain(value, var, q, step):
    """Expected information about which latent mean is higher.

    A standardized predictive innovation Z has a standard normal distribution.
    Conditioning on Z at arm i shifts the mean difference by +/- g_i * Z.
    Symmetry lets us integrate with the same + sign at both arms.
    """
    def binary_entropy(z):
        # Avoid cancellation of 1-Phi(z) near one.
        return entr(ndtr(z)) + entr(ndtr(-z))

    z = np.linspace(-9, 9, round(18/step)+1)
    weights = np.exp(-.5*z*z)*step/np.sqrt(2*np.pi)
    weights[[0, -1]] *= .5
    assert abs(weights.sum()-1) < 1e-12
    total = var.sum(axis=1)
    initial = binary_entropy(value/np.sqrt(total))
    gains = np.empty_like(var)
    for i in range(2):
        g = var[:, i]/np.sqrt(var[:, i]+q)
        den = np.sqrt(total-g*g)
        for lo in range(0, len(value), 256):
            k = slice(lo, lo+256)
            x = (value[k, None]+g[k, None]*z)/den[k, None]
            gains[k, i] = initial[k]-(binary_entropy(x)*weights).sum(axis=1)
    assert gains.min() >= -1e-11
    assert np.all(gains <= .5*np.log1p(var/q)+1e-11)  # data processing
    return gains


def histories(c, r, trial, q):
    # Equal independent N(0,100) priors on both means, working observation
    # variance q. The current choice and current reward never enter predictors.
    masks = np.column_stack((c == 1, c == 2)).reshape(N, BLOCKS, T, 2)

    def prior_sum(x):
        s = np.cumsum(x, axis=2)
        s[:, :, 1:] = s[:, :, :-1].copy()
        s[:, :, 0] = 0
        return s.reshape(-1, 2)

    counts = prior_sum(masks)
    sums = prior_sum(masks * r.reshape(N, BLOCKS, T, 1))
    assert np.array_equal(counts.sum(axis=1), trial-1)
    var = q / (counts + q/100)
    mean = sums * var/q
    sd = np.sqrt(var)
    ig = .5*np.log1p(var/q)
    gap = lambda x: x[:, 0]-x[:, 1]
    value = gap(mean)
    repeat = np.r_[0, (3-2*c[:-1])]*(trial > 1)
    coarse = sign_gain(value, var, q, .025)
    fine = sign_gain(value, var, q, .0125)
    err = np.max(np.abs(coarse-fine))
    assert err < 1e-10
    print('Maximum absolute quadrature discrepancy (per arm)', err)
    cols = dict(intercept=np.ones(len(c)), V=value, R=repeat,
                D=value / np.sqrt(var.sum(axis=1)), I=gap(ig), S=gap(sd),
                winner=gap(fine), U=gap((counts == 0).astype(int)), K=-np.sign(gap(counts)),
                R2=repeat*(trial == 2), nonfinal=gap(ig)*(trial < T))
    # Independent check against the recursive update of kalman_filter.m.
    m = np.zeros(2)
    v = np.full(2, 100.)
    for h, (choice, reward, t) in enumerate(zip(c, r, trial)):
        if t == 1:
            m.fill(0)
            v.fill(100.)
        assert np.max(abs(mean[h] - m)) < 1e-10
        assert np.max(abs(var[h] - v)) < 1e-10
        j = choice - 1
        gain = v[j]/(q+v[j])
        m[j] += gain*(reward-m[j])
        v[j] *= (1-gain)
    k = .5*np.log((1+100/q)/(1+100/(100+q)))
    assert np.allclose(cols['I'][trial == 2], -k*repeat[trial == 2])
    print(f'q = {q:g}, trial-2 multiplier {k:.9f}, '
          f'corr(I,S) = {np.corrcoef(cols["I"],cols["S"])[0,1]:.9f}')
    return cols


def fit(X, y, constrain_last=False):
    """Maximum-likelihood logit. Exact one-sided profile bound by concavity."""
    b = np.zeros(X.shape[1])
    for _ in range(60):
        z = X @ b
        p = np.exp(-np.logaddexp(0, -z))
        g = X.T @ (p-y)
        if np.max(abs(g)) < 1e-7:
            break
        H = X.T @ (X*(p*(1-p))[:, None])
        b -= np.linalg.solve(H, g)
    else:
        raise RuntimeError('Score equations did not converge.')
    if constrain_last and b[-1] < 0:
        b = np.r_[fit(X[:, :-1], y), 0.]
        # At b_last = 0, increasing it cannot reduce negative log likelihood.
        assert X[:, -1] @ (np.exp(-np.logaddexp(0, -X @ b)) - y) >= -1e-7
    return b


M = ('intercept', 'V')
A = M + ('R',)
B = A + ('D',)
C = B + ('R2',)
# Each listed bonus is added in a separate model, never jointly. Last-column
# coefficients in positive-bonus models are constrained to be non-negative.
MODELS = {}
PAIRS = []
for key, base in [('M', M), ('A', A), ('B', B), ('C', C)]:
    MODELS[key] = (base, False)
    for bonus in ('I', 'S', 'winner', 'U', 'K'):
        label = key + '+' + bonus
        MODELS[label] = (base+(bonus,), True)
        PAIRS.append((key, label))
    PAIRS.extend([(key+'+I', key+'+S'), (key+'+I', key+'+winner')])
MODELS['B+nonfinal'] = (B+('nonfinal',), True)
PAIRS.extend([('A', 'B'), ('B', 'B+nonfinal'), ('B', 'C')])


def compare(data, q, summaries, contrasts, strata, by_id, stages):
    participant, block, t, c, r = data
    y = (c == 1).astype(float)
    cols = histories(c, r, t, q)
    losses = {}
    for label, (names, positive) in MODELS.items():
        X = np.column_stack([cols[k] for k in names])
        signed = fit(X, y)
        bhat = fit(X, y, positive)
        pred = np.full(len(y), np.nan)
        weights = []
        signed_last = []
        # All trials for a participant are excluded when fitting their model.
        # Predictions condition on their actual within-block past, one step ahead.
        for i in range(1, N+1):
            test = participant == i
            unrestricted = fit(X[~test], y[~test])
            signed_last.append(unrestricted[-1])
            if positive and unrestricted[-1] < 0:
                b = fit(X[~test], y[~test], True)
            else:
                b = unrestricted
            pred[test] = X[test] @ b
            weights.append(b)
        assert np.isfinite(pred).all()
        L = np.logaddexp(0, (1-2*y)*pred)
        losses[label] = L
        boundary = int(np.sum(np.asarray(weights)[:, -1] == 0)) if positive else ''
        brier = np.mean((np.exp(-np.logaddexp(0, -pred))-y)**2)
        for j in range(1, T+1):
            per_person = L[t == j].reshape(N, BLOCKS).mean(axis=1)
            stages.append(dict(q=q, model=label, trial=j, n=N*BLOCKS,
                               nll=per_person.mean(), sd_nll=per_person.std(ddof=1),
                               descriptive_se=per_person.std(ddof=1)/np.sqrt(N)))
        row = dict(q=q, model=label, nonnegative_last=int(positive), folds_on_boundary=boundary,
                   nll=L.mean(), brier=brier,
                   descriptive_se=L.reshape(N,-1).mean(axis=1).std(ddof=1)/np.sqrt(N),
                   full_signed_last=signed[-1], signed_min=min(signed_last),
                   signed_max=max(signed_last), **{f'full_{k}': '' for k in cols})
        row.update(dict(zip([f'full_{x}' for x in names], bhat)))
        summaries.append(row)
        print(f'{label:14} NLL {L.mean():.7f} Brier {brier:.7f} '
              f'last {bhat[-1]:.5f} constrained folds at 0 {boundary}')
    for i in range(1, N+1):
        by_id.append(dict(q=q, fold=i, **{k:L[participant == i].mean() for k,L in losses.items()}))
    for left, right in PAIRS:
        d = losses[left] - losses[right]
        paired = d.reshape(N, -1).mean(axis=1)
        contrasts.append(dict(q=q, left=left, right=right, N=N, mean_gain=paired.mean(),
                              sd_gain=paired.std(ddof=1), descriptive_se=paired.std(ddof=1)/np.sqrt(N),
                              median_gain=np.median(paired),
                              better=(paired > 1e-12).sum(), tied=(abs(paired) <= 1e-12).sum(),
                              worse=(paired < -1e-12).sum()))
        for trial in range(1, T+1):
            v = t == trial
            strata.append(dict(q=q, left=left, right=right, trial=trial, n=v.sum(),
                               left_nll=losses[left][v].mean(), right_nll=losses[right][v].mean(),
                               gain=d[v].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Fetch the source only if missing.')
    parser.add_argument('--file', type=Path, default=ROOT/'data2.csv')
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    data = read_source(args.file, args.download)
    c = data[3].reshape(-1, T)
    print('Trial-2 switches', (c[:, 1] != c[:, 0]).sum(), '/', len(c))
    reports = {k: [] for k in ('scores', 'contrasts', 'trials', 'folds', 'stages')}
    for q in (10, 1):
        compare(data, q, *reports.values())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        with (args.out/f'bandit_{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
