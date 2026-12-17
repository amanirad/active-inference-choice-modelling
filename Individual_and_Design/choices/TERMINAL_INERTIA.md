# Transferring terminal choices when the last action also matters

This exploratory sensitivity analysis uses [Gershman (2018), Experiment 2](https://doi.org/10.1016/j.cognition.2017.12.014). Run the following command from the directory containing the script and the [archived source](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/data2.csv).

    python terminal_inertia.py --file data2.csv

The optional argument `--out FOLDER` changes the output directory. The script needs NumPy and SciPy and writes `terminal_inertia.csv`. It checks the file hash, trial ordering, convergence of all terminal fits and stability under halving the standard normal integration step from 0.05 to 0.025 over [−9,9] for each primary fold. Its symmetric baseline reproduces the original transfer.

## Assumptions

For each game, both arm means have independent Gaussian priors with mean zero and variance 100. We use working observation variance 10. Before a choice, arm j has posterior mean μⱼ and variance vⱼ. Write d = μ₁ − μ₂, T = v₁ + v₂, R = +1 after arm 1 and −1 after arm 2, and ε₁ = +1, ε₂ = −1.

Both stages use independent, unit-scale type-I extreme-value utility shocks. These shocks are revealed to the individual at the corresponding choice and enter welfare. The systematic utilities in the main sensitivity are

    uⱼ = b μⱼ + εⱼ a/2 + k 1{previous arm = j}.

This specification interprets repeating an action as a utility benefit or cost. A response habit or reporting error might also predict repetition, but it would not imply this welfare calculation. The symmetric model sets a = k = 0.

The immediate log odds are x = a + b d + k R. Choosing j at trial 9 changes which action earns the repetition benefit at trial 10. Feedback also changes the posterior gap to d + εⱼ gⱼ Z, with gⱼ = vⱼ / √(vⱼ + 10) and Z standard normal. The expected maximum of two utilities equals their arithmetic mean plus L(their difference), up to a common additive constant, with

    L(z) = log[2 cosh(z/2)].

By Bayesian averaging, the expected arithmetic mean is b(μ₁ + μ₂)/2 + k/2 regardless of the choice. It cancels. The complete continuation contrast is C = C₁ − C₂, where

    Cⱼ = E L(a + εⱼ k + b(d + εⱼ gⱼ Z)).

Predicted trial-9 log odds are x + δ C. The terminal fit fixes the coefficients for every δ. The column `full` means δ = 1 with feedback on the chosen arm only. It never means both rewards are shown.

## Isolating the role of feedback

The trial-9 action changes the next repetition incentive even without learning. To keep that effect, consider an unobserved counterfactual in which the chosen reward is paid but hidden until after trial 10. The corresponding contrast is

    B = L(a + k + b d) − L(a − k + b d).

For the main sensitivity C − B is the difference in the informational components of the two continuation values. Each component is nonnegative by convexity of L. We report scores at x, x + B and x + C. These are predictions of observed choices from different indices. The data contain no random withholding intervention.

## Additional sensitivity with a standardised gap

The row `inertia_scaled` introduces the utility term εⱼ w d/(2√T) at each stage. This is a specified state-dependent utility under a constant shock scale. The chosen-arm update reduces T to T − gⱼ². In Cⱼ replace b multiplying the updated gap by b + w/√(T − gⱼ²). Use b + w/√T in the current and hidden-reward log odds. This extension need not have affine expected utility over beliefs. Its comparison of C with B includes the direct change in the utility weight and need not obey the nonnegativity implication for pure instrumental information. A different utility-level normalisation that changes with future information can alter dynamic predictions even when terminal probabilities agree.

## Scoring and uncertainty

We fit terminal logits by maximum likelihood on trial 10 of the other 43 participants, transferring the same coefficients to trial 9 for the excluded person. Predictors use previous observations in that game. Each stage contributes 880 choices across 44 people. Scores are mean negative log probabilities in nats. The delete-one-person jackknife reruns the entire prediction procedure after each deletion, so inner training sets have 42 people. These retrospective standard errors condition on the models chosen.

The column `derivative_at_zero` gives the average of (logistic(x) − y) C with y = 1 for choosing arm 1 and zero otherwise. Convex logistic loss implies that a positive sample derivative excludes an improvement at any positive common δ with all fits held fixed. This statement is about the observed objective. The column `derivative_from_blank` instead evaluates the derivative at λ = 0 for log odds x + B + λ(C − B).

| Terminal model | Trial 10 | Trial 9 immediate | Trial 9 with B | Trial 9 with C | C model minus immediate (SE) | C model minus B model (SE) |
|---|---:|---:|---:|---:|---:|---:|
| Symmetric | .21377 | .26622 | .26622 | .27662 | .01040 (.00371) | .01040 (.00371) |
| Side and repetition | .18872 | .24496 | .25388 | .25501 | .01005 (.00670) | .00113 (.00193) |
| Also standardised gap | .18914 | .24249 | .25228 | .25108 | .00859 (.00632) | −.00120 (.00477) |

With side and repetition terms, most of the excess loss occurs even when the future choice responds only to the last action. The incremental comparison involving feedback is imprecise and changes sign in the state-dependent extension. Poor transfer of total continuation value cannot establish that people ignore the usefulness of information.
