# Active inference as a generative choice kernel

Analysis files for the Journal of Choice Modelling manuscript. The manuscript uses two published sets of transport summaries and reanalyses four public experimental archives. These analyses are exploratory. No new participants were recruited. Raw experimental records remain with the original providers.

## Reproduce the analyses

Use a working copy for these commands. The scripts write the results in that copy. We used Python 3.12 and the versions in requirements.txt. The built-in checks use Python assertions, so leave assertions enabled. The options below run from this directory.

~~~bash
python -m pip install -r requirements.txt
python verify.py
python run.py --mode artwork
python run.py --download
~~~

The first check needs only the supplied results. The artwork command regenerates the theory, the transport checks and both figures without downloading participant records. The last command runs the full analyses, numerical checks, recovery and plotting. It downloads only missing inputs. If a provider changes a file, the input integrity check stops rather than accepting different data.

For offline replication of the full results, use a local copy of the original data2.csv and a directory holding lifespan.csv, age.csv, wang.csv and TMS.tab. These exact four filenames are expected in that directory.

~~~bash
python run.py --choices /path/to/data2.csv --horizon /path/to/four_files
~~~

Use the options --mode choices and --mode horizon to rerun one analysis family. Rerun the artwork step afterwards. To generate the optional trial probabilities, after the choices analysis run the following in the choices directory. Use a new output filename.

~~~bash
python predictions.py --file /path/to/data2.csv --predictions heldout_predictions.csv
~~~

The manifest lists the hashes of the supplied CSV files. The same 62 CSV files were reproduced byte for byte in a separate output directory with the tested environment. Floating-point differences on other platforms can change file hashes. The numerical checks in verify.py allow for rounding. The analyses use public source files.

## Sources

1. [Bifulco, Di Pace and Viti (2014)](https://doi.org/10.1007/s12544-013-0110-4), Sections 2.2–2.3 and Table 6. The nine rows of published shares are transcribed in transport.py. No counts are inferred.
2. [Denant-Boèmont and Petiot (2003)](https://doi.org/10.1016/S0191-2615(02)00018-8), Tables 1–3. The 10 prices, offers, benchmark values and purchase totals are in transport.py. The unit is a round, not an independent person.
3. [Gershman (2018)](https://doi.org/10.1016/j.cognition.2017.12.014), [Experiment 2 release](https://github.com/sjgershm/exploration/blob/fcdc026528228db61c85e59e2c9fb865db08c699/data2.csv). Section 3.1 reports 45 recruits. The public release contains 44 complete IDs. The coefficient tests in Section 4.1 use 43 degrees of freedom. See choices/BANDIT.md and the pinned hashes in choices/bandit.py.
4. [Mizell et al. (2024)](https://doi.org/10.1037/pag0000791), [OSF](https://osf.io/z6rm8/). The 113-ID full archive is the main sample. The 86-ID subset is a sensitivity check.
5. [Wang and Wilson (2026)](https://doi.org/10.1371/journal.pcbi.1014026), [archive](https://doi.org/10.6084/m9.figshare.31396443). The public GitHub import at a fixed commit is used. All 80 adult session files are retained with 79 unique numeric IDs.
6. [Zajkowski, Kossut and Wilson (2017)](https://doi.org/10.7554/eLife.27430), [Harvard Dataverse](https://doi.org/10.7910/DVN/CZT6EE). Both sessions of an ID remain in the same fold. The archive analysis uses 31 IDs.

The Horizon download URLs, filters, sample differences, sensitivity subsets and exact digests appear in horizon/README.md and horizon/study.py. Raw filenames are local aliases for the provider files. The source providers' conditions apply to original data. Reanalyses here are independent of the original research teams.

## Guide to reported results

See [RESULTS_MAP.csv](../RESULTS_MAP.csv) for the numbering in the final manuscript.

| Location | Calculation and files |
|---|---|
| Sections 3–4, S1–S2 | design.py tests the logsum and probability identities, the fee intervals and their endpoints. fees.csv and regimes.csv give the calculations. choices/checks.py verifies the reflection example in choices/mirror.csv and independently reproduces the Bifulco calculations. |
| Figure 1 | figures.py evaluates the closed-form ratios from design.py. At zero scale the deterministic limit is used. The two bands display sets of predictions. |
| Section 5.1 and Table S2 | transport.py, bifulco_by_cell.csv, bifulco_means.csv, denant_by_round.csv and denant_means.csv. The coefficient order is intercept then the terms in each model. |
| Table 1 | choices/bandit_scores.csv, with q equal to 10 and bases M, A, B and C. The suffixes in column order are absent, +I, +winner, +S and +U. choices/validate.py checks the optimizer independently. |
| Figure 2A, Section 5.3 and S3 | choices/trial_uncertainty.csv uses nested participant deletion. choices/sensitivity.csv stores refitted subsets. choices/fit_variances.csv and reward_forecasts.csv score point bins. choices/rl.csv contains the reinforcement learner. The recovery analysis for the article is choices/q10. |
| Section 5.4 and Table S3 | choices/transfer_details.csv, terminal_jackknife.csv, terminal_inertia.csv and dynamic_scores.csv. See TERMINAL_INERTIA.md. The additional standardised-gap utility in that file is a sensitivity specification dependent on posterior precision. |
| Figure 2B, Section 5.5 and Table 2 | horizon/results/coefficients.csv, conflict.csv, support.csv, first_lopo.csv and jackknife.csv. In the code L is the article's signed side B. Conflict means the less sampled action is the last instructed action. The paired and predictive columns use different samples and SEs. |
| S4.2–S4.3 and Table S4 | horizon/results/scale.csv, rates.csv and horizon_sign_jackknife.csv. Sign restrictions are imposed separately within horizon. Both zero and signed common baselines are reported. |
| Artwork | artwork contains the two publication-width vector PDF figures and editable SVG versions. Source and all labels are in figures.py. See ALT_TEXT.txt for descriptions. |

## Interpretation

Each person contributes to one test fold in the main participant-level comparisons. The overlapping training folds are accounted for by rerunning validation after each deletion for reported loss SEs. Prediction uses the recorded history. These comparisons condition on the observed task stimuli and on the retrospective model choices. Figure 2 shows pointwise intervals. They have no simultaneous coverage or selection adjustment. The fee experiment is a prediction for a new design.

Additional files document sensitivity to alternative variances, previous choices, later games, alternative target definitions and different subsets. Diagnostic runs described in the individual guides that use q=1 or unit changes in reward variance can be generated separately. They are not additional independent samples. No personal names or raw payoff histories are redistributed in this package.

