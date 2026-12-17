"""Penultimate and terminal choice in Gershman (2018), Experiment 2.

See ENDCHECK.md for the specification and limitations. Place this script next
to bandit.py. The source data are
checked by bandit.read_source, and predictors by bandit.histories.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
import bandit as bd


def save(out, name, rows):
    with (out / ('end_' + name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def weighted_signed(X, y, w, bstart):
    """Weighted Newton iterations for the unrestricted pooled logit.

    Frequency weights duplicate complete participants. A line search guards
    against large Newton steps. The start is the original signed estimate.
    """
    b = bstart.copy()
    z = X @ b
    for _ in range(60):
        p = expit(z)
        g = X.T @ (w * (p-y))
        if np.max(np.abs(g)) < 1e-7:
            return b
        H = X.T @ ((w*p*(1-p))[:, None]*X)
        step = np.linalg.solve(H, g)
        dz = X @ step
        if np.max(np.abs(dz)) > 1:
            initial = w @ np.logaddexp(0., (1-2*y)*z)
            for j in range(24):
                test = w @ np.logaddexp(0., (1-2*y)*(z-dz))
                if test <= initial + 1e-9:
                    break
                step *= .5
                dz *= .5
            else:
                raise RuntimeError('Step failed')
        z -= dz
        b -= step
    raise RuntimeError('No convergence')


def model_arrays(cols, y, person, tt, keep, nuisance):
    """Pooled 9 and 10 logits with every nuisance coefficient stage specific."""
    rows = keep & (tt >= 9)
    tn, ids, yy = tt[rows], person[rows], y[rows]
    X = np.column_stack([cols[k][rows] for k in nuisance])
    base = np.hstack([X*(tn == t)[:, None] for t in (9, 10)])
    bonus = cols['I'][rows]
    shared = np.column_stack([base, bonus])
    separate = np.column_stack([base, bonus*(tn == 9), bonus*(tn == 10)])
    return rows, tn, ids, yy, X, base, shared, separate


def compare(cols, y, person, tt, keep, nuisance, key, bootstrap, reports, switch_ids):
    rows, tn, ids, yy, X, base, shared, separate = model_arrays(
        cols, y, person, tt, keep, nuisance)
    groups = (9, 10)
    # With separate nuisance slopes, fitting the two unrestricted stage
    # logits is exactly the fully interacted pooled model. Sign restrictions
    # can also be imposed separately. Verify this equivalence below.
    bonus = cols['I'][rows]
    Xi = np.column_stack([X, bonus])
    n = len(yy)
    labels = ['base', 'common_signed', 'separate_signed', 'separate_positive', 'only9_positive']
    losses = {name: np.zeros(n) for name in labels}
    signed_fold = []
    full = bd.fit(separate, yy)
    pooled_common = bd.fit(shared, yy)
    stage_models = []
    for t in groups:
        s = tn == t
        b = bd.fit(Xi[s], yy[s])
        bhat = bd.fit(Xi[s], yy[s], True)
        assert np.isclose(b[-1], full[-2 + (t-9)], rtol=1e-6, atol=1e-6)
        stage_models.append(b)
        for col,b1,b2 in zip(nuisance+('I',), b, bhat):
            reports['parameters'].append(dict(**key, trial=t, term=col,
                                              signed=b1, nonnegative_bonus=b2))
    # Predictions condition on the actual earlier history in each held-out
    # game. Both stages, and all games, of the same participant stay together.
    for i in range(1, bd.N+1):
        test = ids == i
        pred_common = shared[test] @ bd.fit(shared[~test], yy[~test])
        losses['common_signed'][test] = np.logaddexp(0., (1-2*yy[test])*pred_common)
        fold_b = []
        for t in groups:
            a, b = (tn == t) & ~test, (tn == t) & test
            b0 = bd.fit(X[a], yy[a])
            bs = bd.fit(Xi[a], yy[a])
            fold_b.append(bs[-1])
            base_z, signed_z = X[b] @ b0, Xi[b] @ bs
            # Conditional on t the profile likelihood is concave in the
            # coefficient of I. At a negative optimum use the zero boundary.
            pos_z = base_z if bs[-1] < 0 else signed_z
            for name, z in [('base', base_z), ('separate_signed', signed_z),
                            ('separate_positive', pos_z),
                            ('only9_positive', pos_z if t == 9 else base_z)]:
                losses[name][b] = np.logaddexp(0., (1-2*yy[b])*z)
        signed_fold.append(fold_b)
        reports['folds'].append(dict(**key, held_out_id=i, n=test.sum(),
                                     b9=fold_b[0], b10=fold_b[1], gap=fold_b[0]-fold_b[1],
                                     **{k: v[test].mean() for k,v in losses.items()}))
    signed_fold = np.asarray(signed_fold)
    for label, L in losses.items():
        for stage, ix in [('9',tn == 9), ('10',tn == 10), ('both', np.ones(n,dtype=bool))]:
            reports['scores'].append(dict(**key, model=label, trial=stage, n=ix.sum(),
                                          mean_loss=L[ix].mean(),
                                          gain_over_base=(losses['base'][ix]-L[ix]).mean()))
    # Pairs bootstrap resamples all 44 people with replacement, using the
    # same count vector for both trials of every game and every specification.
    boot = np.zeros((len(bootstrap), 2))
    for j,t in enumerate(groups):
        use = (tn == t)
        xx = Xi[use]; ys = yy[use]; unit = ids[use]-1
        for rep, counts in enumerate(bootstrap):
            boot[rep,j] = weighted_signed(xx, ys, counts[unit], stage_models[j])[-1]
    assert np.isfinite(boot).all()
    est = full[-2:]
    for j, label in enumerate(('b9','b10','b9_minus_b10')):
        def contrast(arr):
            return arr[:,j] if j < 2 else arr[:,0] - arr[:,1]
        value = contrast(est[None,:])[0]
        ql, median, qu = np.quantile(contrast(boot), [.025,.5,.975])
        fold = contrast(signed_fold)
        reports['bootstrap'].append(dict(**key, effect=label, signed=value, B=len(bootstrap),
                                       lower=ql, median=median, upper=qu,
                                       loo_min=fold.min(), loo_max=fold.max(),
                                       negative_folds=(fold < 0).sum()))
    gap = est[0]-est[1]
    limits = np.quantile(boot[:,0]-boot[:,1], [.025,.975])
    print(f"q={key['q']:2} {key['baseline']} {key['support']:<12} N={n} "
          f"b9={est[0]:.3f}, b10={est[1]:.3f}, b9−b10={gap:.3f} "
          f"[{limits[0]:.3f}, {limits[1]:.3f}] "
          f"common={pooled_common[-1]:.3f}, CV losses "
          + ' '.join(f'{v.mean():.6f}' for v in losses.values()), flush=True)
    # Influence checks are diagnostics chosen after inspecting the data.
    if key['support'] == 'all':
        switched = cols['U'][rows]*(2*yy-1) == 1
        assert switched.sum()==2 and np.all(tn[switched]==9)
        for name, subset in [
            ('all', np.ones(n,dtype=bool)),
            ('without_two_choices', ~switched),
            ('without_two_participants', ~np.isin(ids, switch_ids)),
            ('without_games_with_switch', ~np.repeat(switched.reshape(-1,2).any(axis=1), 2))]:
            coef = bd.fit(separate[subset], yy[subset])[-2:]
            reports['influence'].append(dict(**key, omitted=name, n=subset.sum(), b9=coef[0],
                                              b10=coef[1], gap=coef[0]-coef[1]))
        # Decompose signed-vs-baseline held-out score improvement by support.
        for t in groups:
            for sname, s in [('unvisited_chosen',switched),
                             ('unvisited_avoided',(cols['U'][rows]!=0) & ~switched),
                             ('both_seen',cols['U'][rows]==0)]:
                ix = (tn == t) & s
                if ix.any():
                    reports['leverage'].append(dict(**key, trial=t, history=sname,
                        n=ix.sum(), base_sum=losses['base'][ix].sum(),
                        signed_sum=losses['separate_signed'][ix].sum(),
                        total_gain=(losses['base'][ix]-losses['separate_signed'][ix]).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true')
    p.add_argument('--file',type=Path,default=bd.ROOT/'data2.csv')
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--reps',type=int,default=2000)
    args = p.parse_args()
    if args.reps < 1:
        raise ValueError('Use at least one replicate')
    args.out.mkdir(parents=True,exist_ok=True)
    person, block, t, c, r = bd.read_source(args.file,args.download)
    y = (c==1).astype(float)
    original = y.reshape(-1,bd.T)
    before = np.cumsum(original,axis=1)-original
    min_n = np.minimum(before, np.arange(bd.T)[None,:]-before).ravel().astype(int)
    matched = np.repeat(min_n.reshape(-1,bd.T)[:,8] > 0, bd.T)
    reports = {k: [] for k in ('support','rank','parameters','scores','bootstrap','folds','influence','leverage')}
    bootstrap = np.random.default_rng(20261214).multinomial(bd.N, [1/bd.N]*bd.N, size=args.reps)
    print('Loss order: baseline, common signed, separate signed, separate nonnegative, trial-9-only nonnegative')
    for q in (10,1):
        cols=bd.histories(c,r,t,q)
        assert np.array_equal(min_n[t>=9]==0, cols['U'][t>=9]!=0)
        switch_ids = person[(t==9)&(cols['U']*(2*y-1)==1)]
        assert len(np.unique(switch_ids))==2
        for trial in (9,10):
            use=t==trial
            # At a fixed trial n1 determines n2. A signed indicator for
            # each unequal count pair absorbs I exactly. No choice data
            # from the current trial are used to construct these indicators.
            n1 = before.ravel()[use]
            n2 = trial-1-n1
            raw = cols['I'][use]
            cells = np.column_stack([np.sign(n2-n1)*(min_n[use]==k)
                                    for k in range(trial//2)])
            assert np.all(cells.sum(axis=1)==np.sign(raw))
            recon = cells @ np.linalg.lstsq(cells,raw,rcond=None)[0]
            err = np.max(np.abs(recon-raw))
            rank = np.linalg.matrix_rank(cells)
            aug = np.linalg.matrix_rank(np.column_stack([cells,raw]))
            assert err<1e-11 and rank==aug
            reports['rank'].append(dict(q=q,trial=trial,rank=rank,
                rank_with_information=aug,max_abs_error=err))
            for k in range(5):
                sub=use&(min_n==k)
                low=cols['I'][sub]*(2*y[sub]-1)
                signed=cols['I'][sub]
                assert np.ptp(abs(signed))<1e-10
                reports['support'].append(dict(q=q, trial=trial, fewest_earlier_choices=k,
                    n=sub.sum(), people=len(set(person[sub])), abs_I=abs(signed[0]),
                    arm1=(y[sub]==1).sum(),
                    switches=(cols['R'][sub]*(2*y[sub]-1)<0).sum(),
                    fewer_chosen=(low>0).sum() if np.any(signed) else '',
                    fewer_chosen_people=len(set(person[sub][low>0])) if np.any(signed) else '',
                    share_squared_I=np.sum(signed**2)/np.sum(cols['I'][use]**2)))
        for name, nuisance in [('B',bd.B), ('A',bd.A)]:
            samples = [('all', t>=9), ('both_seen', min_n>0)]
            if name=='B':
                samples.append(('seen_by_9', matched))
            for which,keep in samples:
                key=dict(q=q, baseline=name, support=which)
                compare(cols, y, person, t, keep, nuisance, key, bootstrap, reports, switch_ids)
    for name, rows in reports.items():
        save(args.out,name,rows)


if __name__=='__main__':
    main()
