# Late choices in the two-arm task

Run `python endcheck.py --download` alongside `bandit.py`, or pass `--file data2.csv --out rerun` with a local copy. NumPy and SciPy are required. The source, checksum and working beliefs follow BANDIT.md for [Gershman (2018), Experiment 2](https://doi.org/10.1016/j.cognition.2017.12.014). This is a retrospective analysis.

## Estimation

Only choices 9 and 10 enter estimation. The predictors use the preceding trials of the same game. All 44 participants contribute 20 games each. The pooled log odds of choosing arm 1 at trial t are

    a_t + v_t V + r_t R + d_t D + b_t I

V is the posterior mean difference, R the signed previous choice, D the mean difference divided by the square root of the summed posterior variances, and I the information difference in nats. All differences are arm 1 minus arm 2. Baseline B includes V, R and D. A drops D. With coefficients specific to each stage this is a fully interacted pooled logit. Estimating each stage separately gives the same unrestricted parameters, checked in the script. A common-slope alternative imposes b9 = b10. The stage contrast is b9 − b10. Its interpretation depends on choice scale.

The coefficient intervals refit unrestricted regressions in 2,000 bootstrap samples of 44 whole participants with replacement. The same participants and multiplicities are retained across both trials, games and specifications in a replicate. Intervals are the 2.5th and 97.5th percentiles, using seed 20261214. These are exploratory intervals for pooled slopes. They do not estimate individual preference distributions.

Prediction holds out one participant and fits all parameters using the remaining 43. Mean negative log probability is in nats per held-out choice. All overlapping training folds are used for prediction only. Model selection uncertainty is outside the bootstrap. The nonnegative regressions refit the nuisance coefficients at zero whenever the unrestricted slope is negative.

## Key checks

| Working variance | B sample | Choices | b9 | b10 | Difference | Bootstrap interval |
|---|---|---:|---:|---:|---:|---:|
| 10 | All | 1,760 | −7.88 | −15.19 | 7.30 | [−2.62, 13.88] |
| 10 | Both seen before each choice | 1,600 | −12.16 | −14.99 | 2.83 | [−4.79, 9.86] |
| 10 | Both seen by the start of trial 9 | 1,598 | −12.16 | −14.98 | 2.81 | [−4.79, 9.82] |
| 1 | All | 1,760 | −4.15 | −14.04 | 9.89 | [−2.21, 15.71] |
| 1 | Both seen before each choice | 1,600 | −11.46 | −14.04 | 2.58 | [−4.64, 9.28] |

For B and variance 10, held-out losses are 0.21409 without a bonus, 0.18850 with a common signed coefficient and 0.18796 with separate signed coefficients. Allowing only nonnegative bonuses reproduces the baseline in every training fold. Negative coefficients favour the more sampled option after conditioning on these particular controls. They do not establish information aversion. Value and scaled value can offset one another. A omits the latter and gives the same sign pattern.

There were 84 switches in trial 9 and 70 in trial 10. On 81 trial-9 histories an arm remained unvisited, and only two people selected it once each. On 79 trial-10 histories an arm remained unvisited and nobody selected it. At variance 10 these rows account for 75.6% and 74.3% of the respective unweighted sums of squared information differences. Those percentages describe regressor support, not Fisher information. Omitting only those two unusual selections reduces the stage contrast to 2.94. Omitting both participants reduces it to 1.95. These deletions diagnose sensitivity after inspecting outcomes. The primary fit retains all observations.

For fixed t and common variance q, n1 + n2 = t − 1. Hence I is exactly a weighted sum of the signed indicators sign(n2 − n1) times 1{min(n1,n2) = k} for each unequal count pair. Adding I leaves their rank unchanged at four in trial 9 and five in trial 10. A restricted regression estimates a slope, but unrestricted dependence on the same counts absorbs it. Participants generated those counts through prior choices. The stage comparison alone cannot identify an intrinsic or instrumental motive.

## Outputs

- `end_support.csv` gives observed counts, switching, and choice of the less sampled arm by stage and sampling history. Blanks indicate equal counts.
- `end_rank.csv` checks the count identity and reconstruction numerically.
- `end_parameters.csv` and `end_bootstrap.csv` report fitted slopes and bootstrap summaries.
- `end_scores.csv` and `end_folds.csv` give held-out scores and training-fold slopes. The model labelled only9_positive fixes the trial-10 coefficient at zero.
- `end_influence.csv` shows refits after diagnostic omissions. `end_leverage.csv` decomposes total held-out loss by sampling history without refitting.
