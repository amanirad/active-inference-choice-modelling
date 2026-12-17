# Can the short games separate an information bonus from a standard deviation bonus?

This is a simulation conditional on the 880 archived pairs of arm means and the empirical pooled estimates. Each synthetic panel contains 44 simulated participants, each with 20 games of 10 choices. Coefficients are fixed across participants within a panel. The simulations study discrimination among five specified logits at these parameter values. They do not identify participants' motives or estimate the probability that a candidate generated the human data.

## Reproduction

Use the original [Gershman (2018), Experiment 2 CSV](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/data2.csv) from [Deconstructing the human algorithms for exploration](https://doi.org/10.1016/j.cognition.2017.12.014). The script checks the SHA-256 after normalising line endings. Use the same source as the behavioural analysis. Run from this folder, replacing the source path if necessary. The script uses Python, NumPy and SciPy only. Each command runs 1,000 independent panels per generator with seed 20261214 and four folds by default. The first analysis uses the working variance of 10. The others change the learning variance and the reward variance separately.

```bash
python recovery.py --file data2.csv --out q10
python recovery.py --file data2.csv --q 1 --out q1
python recovery.py --file data2.csv --reward-var 10 --out q10_var10
```

Use `--reps 10 --out test` for a quick check. The number of folds is configurable. The saved analysis uses four participant folds for computational economy. It scores all 8,800 choices in each synthetic panel, with 33 simulated participants for training and 11 for testing per fold. The separate human-data analysis uses leave-one-participant-out estimation.

## Generative process and refitting

1. For each candidate fit a pooled binary logit to the observed choices by maximum likelihood using the working variance q. Coefficients are recorded in `recovery_calibration.csv`. Retain only these coefficients and the archived arm means. The mean pairs determine the environment. They are never supplied to the choice models.
2. For every synthetic game start a new agent history with independent normal priors of mean zero and variance 100. For each arm, let n denote its previous selections and s the sum of its previously observed rewards. Use posterior variance v = q/(n + q/100) and mean m = sv/q. Differences below are arm 1 minus arm 2. At each trial generate a stochastic choice from the model conditional on its own history, then generate a fresh reward for that arm from a Gaussian centred on its archived mean and round it to the nearest integer. Only the chosen arm is updated. No observed subsequent action or reward is replayed.
3. The primary environment has unit Gaussian variance before rounding. This is a working approximation motivated by the archived root mean square deviation of 1.043 points between reward and selected arm mean. The alternative uses variance 10 before rounding, corresponding to the variance described in the original paper. The learner's q determines the filter and the bonuses separately from the reward generator. The Gaussian update ignores rounding in all analyses.
4. Randomly partition complete simulated participant schedules. On each training set refit every candidate including its intercept, with nonnegative bonus coefficients. For each test choice predict conditional on that simulated participant's earlier actions and rewards within the game. Keep coefficients fixed across the held-out games. Rank models by mean negative log probability in nats. Ties within 1e-12 nats of the minimum are reported separately. Under M, a zero fitted bonus can produce exact ties.
5. The benchmark M has a side intercept and the posterior mean difference V. M+I adds the difference in 0.5 log(1 + v/q) in nats. M+S adds the difference in square roots of v. M+U adds the difference in indicators of zero earlier selections. C augments M with previous choice R (+1 for arm 1, −1 for arm 2, 0 initially), V divided by the square root of the sum of both variances, and R multiplied by a second-trial indicator. The comparison isolates these five specifications. The human-data analysis includes other rivals.

## Reading the output

- `recovery_losses.csv` contains the five mean held-out losses per synthetic panel.
- `recovery_selection.csv` contains unique lowest-loss counts, frequencies and Monte Carlo standard errors for all candidates and ties. A frequency f from B panels has estimated Monte Carlo standard error √[f(1−f)/B]. The plug-in error is zero at the boundaries. For 1,000 successes in 1,000 panels the exact two-sided 95% binomial interval has lower endpoint 0.9963. A sample with no failures cannot guarantee future success.
- `recovery_I_vs_S.csv` compares only M+I and M+S on each panel, irrespective of the other rivals. Positive mean loss differences favour M+I. The Monte Carlo error of each mean loss difference uses the sample standard deviation across independent panels divided by √B.

All precision measures here concern simulation variability conditional on the chosen environment, coefficients and model list. They omit uncertainty in the original parameter estimates, between-participant variation in behaviour and the consequences of an incorrect model family.

## Results

Primary analysis with q = 10 and reward variance 1 before rounding. Entries are counts out of 1,000 panels per row. The last column counts panels with multiple models sharing the minimum loss.

| Generator | M | M+I | M+S | M+U | C | Tie |
|---|---:|---:|---:|---:|---:|---:|
| M | 558 | 34 | 15 | 45 | 122 | 226 |
| M+I | 0 | 560 | 391 | 49 | 0 | 0 |
| M+S | 0 | 407 | 512 | 81 | 0 | 0 |
| M+U | 0 | 0 | 16 | 984 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 1,000 | 0 |

Restricting the comparison to the two similar bonuses, M+I beat M+S on 56.0% of panels generated by M+I (Monte Carlo SE 1.57 percentage points). M+S beat M+I on 59.3% of panels generated by M+S (SE 1.55 points). The corresponding rates were 68.3% and 72.8% for q = 1 and 56.9% and 58.3% for the higher reward variance with q = 10. These rates depend on the specified learning rule and parameter values.

When C generated the data, M+S beat M+I in all 1,000 primary panels, although C includes neither bonus. This illustrates why the ranking of two misspecified models does not by itself establish that the better performing feature entered the decision process in the proposed way.
