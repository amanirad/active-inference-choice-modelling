# Generalisation to later games for the same participants

This check uses the same 44 people as the main analysis. It asks whether a fitted information term helps predict later games when individual preferences may vary. The sample was examined previously, so the check is exploratory. The time split keeps all later choices out of parameter fitting. It does not remove the possible influence of previous analyses on model selection.

## Reproduction

Keep `personal.py` with `bandit.py` and see [BANDIT.md](BANDIT.md) for the source, dependencies, working beliefs and model definitions. Use the original CSV or add `--download` to retrieve it if missing.

```bash
python personal.py --file data2.csv --out temporal_rerun --verify
```

The optional `--verify` flag independently solves all 2,112 individual fits with L-BFGS-B, starting at zero. The regularised Newton solver checks convergence, the derivative condition at the nonnegative boundary and improvement relative to the pooled starting point. The script also checks that training regressor standardisation leaves the pooled predicted probabilities unchanged.

## Estimation

- Each person contributes 100 choices in games 1–10 for estimation and 100 in games 11–20 for prediction. The training and test sets each have 4,400 choices. Models predict one choice at a time using only earlier actions and rewards within the same game. The two posterior means and variances restart at the beginning of each game.
- For each model, centre and scale all nonconstant regressors by the mean and population standard deviation across the training rows. Use that same transformation on later games. Fit a pooled training logit with a side intercept. Include a single nonnegative bonus in versions labelled +I, +S or +winner. Other coefficients are free. The shared observation variance q is 10 in the main analysis and 1 in a sensitivity analysis. Prior variance remains 100.
- Let b₀ denote this model's pooled training estimate. For person i, minimise their summed training negative log likelihood plus ‖bᵢ − b₀‖²/(2τ²). The penalty includes the intercept. If the model contains a bonus, constrain its total coefficient to be nonnegative for each person. Each person contributes to the training centre as well as their own fit. This is a regularised point estimate with a common fitted centre. It does not estimate a population distribution of tastes or integrate over parameter uncertainty.
- The main personal comparison sets τ = 1 logit unit per training standard deviation. Values of 0.5 and 2 give stronger and weaker regularisation. τ = 0 means that everyone receives the pooled prediction. These values describe the penalty only and are unrelated to the future utility scale in the paper. All scales are reported. None is selected on test performance. Parameters remain fixed throughout games 11–20.

## Reading the results

Lower mean negative log probability (nats per decision) and lower binary Brier loss indicate more accurate predictions. The two scores need not rank models identically. For each comparison the software first averages losses over the 100 later choices of each participant. It then reports paired differences across 44 people. Differences within 1e−12 of zero count as ties. The descriptive standard error divides the sample standard deviation of the participant differences by √44 and omits uncertainty in the fitted centre.

| Output | Interpretation |
|---|---|
| personal_scores.csv | Mean losses, boundary counts and quartiles of total bonus coefficients in the original units. Under pooling the same coefficient applies to all 44 people. |
| personal_contrasts.csv | Left model loss minus right model loss, at the same penalty scale. Positive gains favour the right model. |
| personal_pooling.csv | Pooled loss minus personal loss for each specification. Positive gains favour personal estimates. |
| personal_interactions.csv | Change in each model contrast when using personal estimates. A positive value means the right model gains more from personalisation than the left model does. |
| personal_stages.csv | Losses at trial 1, trial 2 and trials 3–10 separately, all with fixed coefficients |
| personal_people.csv | Test loss and estimated bonus for each participant, model and scale |

In the main working model, the pooled C+I estimate puts the bonus at zero. With τ = 1, 27 people have a positive fitted coefficient. Adding the bonus to personalised C helps 17 people, leaves 17 unchanged and hurts 10. The mean log loss increases slightly. A positive individual estimate therefore need not generalise to later games, and an aggregate zero does not establish homogeneous behaviour. The trial-2 interaction in C can absorb both a switching tendency and genuine early exploration.
