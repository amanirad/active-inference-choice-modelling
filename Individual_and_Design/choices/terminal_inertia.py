"""Gershman (2018), Experiment 2. Terminal-to-penultimate transfer with inertia.
Run python terminal_inertia.py --file data2.csv. See TERMINAL_INERTIA.md.
"""
import argparse
from pathlib import Path
import csv
import hashlib
from itertools import combinations
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
SHA_LF = 'a22fbf4abc59ab858726b10783717e889bfa811ac6c14a162880d14e502c0dee'
N, G, T = 44, 20, 10
MODELS = {'symmetric': [0], 'inertia': [0, 1, 2], 'inertia_scaled': [0, 1, 2, 3]}


def load(path):
    assert hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == SHA_LF
    raw = np.loadtxt(path, delimiter=',', skiprows=1, dtype=int)
    assert np.array_equal(raw[:, :3], np.indices((N, G, T)).reshape(3, -1).T + 1)
    c, reward = raw[:, 5:7].reshape(N, G, T, 2).transpose(3, 0, 1, 2)
    assert np.isin(c, [1, 2]).all()
    count = np.zeros((N, G, 2))
    total = np.zeros_like(count)
    # Predict every choice strictly before reading that trial's choice or reward.
    for t in range(T):
        if t >= T-2:
            v = 10 / (count + .1)
            mu = v * total / 10
            d = mu[:, :, 0] - mu[:, :, 1]
            V = v.sum(axis=2)
            R = 3 - 2*c[:, :, t-1]
            X = np.stack((d, np.ones_like(d), R, d/np.sqrt(V)), axis=-1)
            if t == T-2:
                X9, V9, g = X, V, v/np.sqrt(v+10)
        selected = (c[:, :, t, None] == np.array([1, 2]))
        count += selected
        total += selected * reward[:, :, t, None]
    assert np.all(count.sum(axis=-1) == T)
    return X, X9, V9, g, (c[:, :, -1] == 1), (c[:, :, -2] == 1)


def fit(X, y, terms):
    X = X.reshape(-1, 4)[:, terms]
    t = np.zeros(len(terms))
    for _ in range(40):
        p = expit(X @ t)
        score = X.T @ (y.ravel() - p)
        if np.max(np.abs(score)) < 1e-7:
            break
        t += np.linalg.solve(X.T @ (X * (p*(1-p))[:, None]), score)
    else:
        raise RuntimeError("Terminal score equations did not converge")
    pars = np.zeros(4)
    pars[terms] = t
    assert pars[0] > 0
    return pars


def evaluate(data, held, pars, step=.05):
    X10, X9, V, g, y10, y9 = (arr[held] for arr in data)
    b, a, k, w = pars
    z = np.linspace(-9, 9, round(18/step)+1)
    weights = np.exp(-.5*z*z)
    weights /= weights.sum()
    # L is the logsum of two utilities centred on their arithmetic mean.
    def L(x):
        return np.logaddexp(.5*x, -.5*x)
    def loss(y, x):
        return np.logaddexp(0, np.where(y, -x, x))
    x = X9 @ pars
    d = X9[:, 0]
    future = np.zeros(G)
    blank = np.zeros(G)
    for j, sign in enumerate((1, -1)):
        innov = g[:, j]
        slope = b + w/np.sqrt(V - innov**2)
        assert np.all(slope > 0)
        reports = d[:, None] + sign*innov[:, None]*z
        arg = a + sign*k + slope[:, None]*reports
        full = (L(arg) * weights).sum(axis=1)
        absent = L(a + sign*k + (b+w/np.sqrt(V))*d)
        if w == 0:
            assert np.all(full >= absent-1e-12)
        future += sign*full
        blank += sign*absent
    # The latest action affects the next propensity to repeat even in the
    # absence of feedback. Retain this effect in the "blank" counterfactual.
    if k == 0:
        assert np.max(np.abs(blank)) < 1e-12
    return np.array([loss(y10, X10@pars), loss(y9, x), loss(y9, x+blank),
                     loss(y9, x+future), (expit(x)-y9)*future,
                     (expit(x+blank)-y9)*(future-blank)]).mean(axis=1)


def validation(data, model):
    ids = np.arange(N)
    scores = np.zeros((N, 6))
    # Delete one person, then repeat the entire hold-one-person-out procedure.
    # The two orders of a pair of deletions have the same training sample.
    deleted = np.zeros((N, 6))
    for size in (1, 2):
        for omitted in combinations(ids, size):
            keep = ~np.isin(ids, omitted)
            pars = fit(data[0][keep], data[4][keep], MODELS[model])
            if size == 1:
                who = omitted[0]
                scores[who] = evaluate(data, who, pars)
                check = evaluate(data, who, pars, step=.025)
                assert np.max(np.abs(check - scores[who])) < 1e-10
            else:
                i, j = omitted
                deleted[i] += evaluate(data, j, pars)/(N-1)
                deleted[j] += evaluate(data, i, pars)/(N-1)
    def se(vals):
        return np.sqrt((N-1)/N * ((vals - vals.mean())**2).sum())
    end, now, blank, future, slope, partial = scores.mean(axis=0)
    return dict(model=model, n=N*G, terminal=end, immediate=now, blank=blank, full=future,
                full_minus_immediate=future-now, se_full_minus_immediate=se(deleted[:,3]-deleted[:,1]),
                derivative_at_zero=slope, se_derivative=se(deleted[:,4]),
                full_minus_blank=future-blank, se_full_minus_blank=se(deleted[:,3]-deleted[:,2]),
                derivative_from_blank=partial)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', type=Path, default=HERE/'data2.csv')
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    data = load(args.file)
    rows = [validation(data, model) for model in MODELS]
    assert np.allclose([rows[0][name] for name in ('terminal','immediate','full','derivative_at_zero')],
                       [.2137720, .2662197, .2766216, .0069523], atol=1e-7, rtol=0)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/'terminal_inertia.csv').open('w', newline='', encoding='utf8') as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys())
        out.writeheader()
        for row in rows:
            out.writerow({k: f'{v:.10f}' if isinstance(v, float) else v for k,v in row.items()})
            print(row)
