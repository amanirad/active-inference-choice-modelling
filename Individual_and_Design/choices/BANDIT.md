# Reanalysis of the two-stochastic-arm experiment

## Data and reproduction

The source is Experiment 2 in S. J. Gershman (2018), [Deconstructing the human algorithms for exploration](https://doi.org/10.1016/j.cognition.2017.12.014), *Cognition* 173, 34–42. The [author's repository](https://github.com/sjgershm/exploration/tree/fcdc026528228db61c85e59e2c9fb865db08c699) contains [data2.csv](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/data2.csv), the filtering rule in [load_data.m](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/load_data.m), and the working variances and filter in [model_comparison.m](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/model_comparison.m) and [kalman_filter.m](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/kalman_filter.m). Obtain the original file directly from the author. Its SHA-256 digest is `577ae6c97ba8377006e9e32cad3f590712be04016dfe64b0c696e0e9ab8a46e2`. The script also recognises equivalent line endings.

Run from this directory with Python, NumPy and SciPy. The tested versions were Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. The first command fetches the exact revision if the source file is absent. It writes the source and summaries alongside the script.

```bash
python bandit.py --download
```

For offline use, place the original CSV alongside the script and run the following command. The optional output directory keeps the previously supplied summaries unchanged.

```bash
python bandit.py --file data2.csv --out rerun
```

All 8,800 rows in the release meet the original response time threshold of less than 20,000 ms. The maximum is 9,799 ms. There are 44 participant IDs with 20 games of 10 free choices each. Section 3.1 of the article lists 45 for Experiment 2. We use the number of distinct IDs in the release, consistent with the 43 degrees of freedom in the article's Experiment 2 results. No participant was removed by this reanalysis.

## What is estimated

Every model is a pooled binary logit for choosing arm 1, estimated by maximum likelihood. All predictors use only data available before the choice. At the start of each game both means have independent Gaussian priors with mean 0 and variance 100. The shared working observation variance is `q=10`, following the author's model comparison. The additional analysis uses `q=1` because the root mean squared difference between reward and the archived mean of the chosen arm is about 1.04 points. Both are working belief models. The archived true means enter only this scale audit. No choice predictor uses either true mean or the current reward.

Given n earlier choices of an arm with observed reward sum s, its posterior variance is v = q/(n + q/100) and its posterior mean is m = vs/q. The script verifies these expressions against the recursive Kalman update on every trial. All differences below are arm 1 minus arm 2.

| Base model | Regressors |
|---|---|
| M | Side intercept and V, the difference in posterior means |
| A | M plus R, equal to +1 after arm 1, −1 after arm 2 and 0 at each game start |
| B | A plus D = V divided by the square root of the sum of posterior variances |
| C | B plus R2, the interaction between R and an indicator of trial 2 |

The model labels refer to the nested regressions below. The published study used probit models and a different comparison procedure. Model B allows the slope on value to depend on total uncertainty. Model C additionally allows a different propensity to switch after the first outcome. It was motivated by the observed trial pattern, so this is exploratory. At trial 2 the difference in information about the means is exactly −0.875634 × R for q = 10. A genuine initial information preference can also be absorbed by R2. Model C alone cannot establish a psychological motive.

Each bonus enters separately, with its own nonnegative coefficient. Other regression coefficients are unrestricted. If the unrestricted optimum for a bonus is negative, concavity places the constrained optimum at zero. The remaining coefficients are refitted and the boundary score condition checked. The information coefficient is in log-odds units per nat and includes choice precision.

| Bonus | Definition |
|---|---|
| I | Difference in expected information about the joint arm means. Each arm yields 0.5 log(1 + v/q) nats. |
| S | Difference in posterior standard deviations of the means |
| winner | Difference in expected information about which underlying mean is higher |
| U | Difference in indicators that an arm has never been chosen in the game |
| K | +1 if arm 1 has fewer samples, −1 if it has more, 0 at a tie |
| nonfinal | I up to trial 9 and zero at trial 10, examined with B |

For the binary target in `winner`, write T for the sum of the two posterior variances and Φ for the standard normal CDF. The probability that arm 1 has the higher mean is Φ(V/√T). After sampling arm i, set g = v_i/√(v_i + q). The corresponding posterior probability has the same distribution as Φ((V + gZ)/√(T − g²)) for standard normal Z. Symmetry handles the minus sign for arm 2. The gain is binary entropy at the initial probability less expected binary entropy at the posterior probability. Normal integration uses the trapezoidal rule from −9 to 9 with spacing 0.0125, checked against spacing 0.025. The script checks that each gain lies between zero and the gain for the joint means, within numerical tolerance.

## Prediction and output

Leave one participant out, fit using all 43 others, and predict all 200 choices of the held-out participant. This gives one-step predictions conditional on actual earlier actions and rewards within each game. No parameter is fitted to that person's data in their fold. The analyses were devised after seeing the study and exploring the data. The validation removes participants from parameter estimation but does not account for choosing the model specifications.

| File | Contents |
|---|---|
| bandit_scores.csv | Mean held-out negative log probability in nats and binary Brier loss, training-fold boundary counts, and full-data coefficients. The signed columns give the unrestricted last coefficient and its extrema over folds. |
| bandit_contrasts.csv | Mean left loss minus right loss, paired across 44 participant means. Positive gains favour the right model. Absolute differences of at most 1e−12 count as ties. |
| bandit_folds.csv | Mean negative log probability in each held-out fold for each model |
| bandit_stages.csv | Mean negative log probability by model and trial number, averaging 880 choices per row |
| bandit_trials.csv | Pairwise differences by trial number, using the same held-out predictions without refitting |

For a descriptive measure of variability the script reports the sample standard deviation of participant means divided by √44, using paired differences for contrasts. Since training sets overlap, these numbers do not provide independent-fold tests. Models are evaluated as predictive specifications. No experiment here randomised access to the unchosen reward or estimated a causal effect of a feedback intervention.
