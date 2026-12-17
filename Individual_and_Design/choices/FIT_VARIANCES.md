# Reward-based calibration without using the archived arm means

This exploratory check uses the same source, parser, filters, training splits and pooled choice models as [the main experiment analysis](BANDIT.md). The parser reports a descriptive check on the archived means. The fitting routine receives only participant, block, trial, choice and reward. Both variances are estimated separately in each training set of 43 participants. Every fold uses the same variances for every competing choice model. The procedure does not estimate individual subjective beliefs.

Run the command below in the replication directory after obtaining the source file as described in BANDIT.md. Substitute a path to that file if needed.

```bash
python fit_variances.py data2.csv
```

## Working likelihood

Within a game, each arm has an independent normal mean with expectation zero and variance v₀. Conditional on that mean, rewards have independent normal noise of variance q. Each arm starts afresh in the next game. Actions are chosen before that trial's reward is realised. The training objective uses only the predictive density of each received reward given the current action and earlier observations. This calculation assumes the participant has no further information about the unobserved mean relevant to the sampling rule once the observed history is fixed.

For a sampled arm with n observed rewards, mean m and within-arm sum of squares S, the contribution to twice the negative log likelihood, up to the constant n log(2π), is

```text
(n − 1) log(q) + log(q + n v₀) + S/q + n m²/(q + n v₀).
```

This follows by integrating out the arm mean. The marginal covariance for a fixed set of n observations has one eigenvalue q + n v₀ and n − 1 eigenvalues q. The script verifies that the sum of the expression over observed arms equals the sum of the sequential predictive losses, up to the stated constant. No reward is imputed for a missed trial or an unchosen arm. Optimisation uses BFGS with analytic gradients in log variances and a convergence check.

## Predictions and interpretation

The rewards are recorded in integer points. Estimation treats points as continuous observations. To score an observed integer y, the script integrates the conditional Gaussian forecast from y − 0.5 to y + 0.5. This is a working approximation. Jointly fitting a discrete latent mean and an explicitly rounded observation process would define a different model.

Each row of `fit_variances.csv` corresponds to one participant excluded from every fit in that fold. The first columns give the estimated reward noise variance q, prior variance v₀ and mean binned negative log probability of that participant's observed rewards. The next groups give mean held-out choice losses with and without an information term and the training coefficient on that term. The last three columns concern the penultimate choice. A symmetric mean-only logit slope is estimated on the final choices of training participants. It is applied on trial 9 with either no continuation term or an undiscounted one-step logsum improvement in the same units. The derivative is the slope of the held-out negative log likelihood per trial at discount zero with scale and beliefs held fixed. The loss is convex in the multiplier on the continuation term. A positive mean derivative precludes an improvement in that mean loss for any positive common multiplier. This conclusion is conditional on the transferred specification.

The source was examined before designing this analysis. Cross-validation protects parameter estimation against direct use of the held-out participant. The model specifications were chosen retrospectively. The training sets overlap and their range of fitted values is descriptive.
