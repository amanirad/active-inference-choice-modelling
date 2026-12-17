# Published summaries and additional theory calculations

**Active inference as a generative choice kernel: what can the price of information identify?**

## Reproduction

From the directory containing this file, run

```sh
python3 -B reproduce.py
```

Python 3.9 or later and its standard library suffice. The script runs offline, calls `ozone.py`, prints numerical checks and replaces the CSV files in `results/`. Leave assertions enabled. The calculations are deterministic. All logarithms are natural and losses are in nats. Lower loss indicates a better prediction.

The additional fee-design figure is `results/fees.pdf`. The main manuscript figure is in `../figures/publication/Main/`. To regenerate the vector PDF and SVG and the 600 dpi PNG after the numerical run, use `python3 -B figure.py` with Matplotlib installed. The package was tested with Python 3.12.16 and Matplotlib 3.10.8.

## Additional fee-design figure

Run the figure script from the same directory after generating the tables. The released figure uses IBM Plex Sans. Matplotlib uses DejaVu Sans as a fallback if the first font is absent. The numerical values are independent of the font. The PDF embeds font subsets.

The two panels show the same vertical range. The horizontal position is τ/(τ + 0.20). Tick labels give the original future logit scale τ. Zero denotes deterministic choice. The right endpoint is the limiting fee, v², obtained by expanding Equation (10) at small x. A solid curve gives the normalised instrumental value, a dashed line gives the next-arrival forecast fee and the shaded band spans compatible regime fees. The band shows the identification interval for the specified models.

The script evaluates the ratio in log space. It checks both curves against all 351 stored scales per panel to within 1e−12, checks the large-scale limit, and marks the crossing in panel A and the worked example at τ = 0.10 in panel B. The markers are computed from the model. The script creates all three files under results/.

## Inputs and scope

### Traffic reports

`transport.csv` contains ten rounds from [Denant-Boèmont and Petiot (2003)](https://doi.org/10.1016/S0191-2615(02)00018-8).

- Table 2 (p. 376) gives round, local and highway capacities (`cap_L`, `cap_H`) and road and highway count prices (`price_R`, `price_H`). Rounds 1, 2, 5, 8 and 9 have capacities (2, 4). The remaining rounds have (1, 2), including round 3 as discussed in Section 4.2.1. Only the road price enters the fits.
- Table 1 (p. 375) gives the stand-alone value of the road count (`value_R`) by capacity. Prices and values are in experimental currency units.
- Table 3 (p. 381) gives purchases (`bought_R`). Section 2.2.1 gives 30 offers per round (`offered`). The analysis uses all 300 offers, including five after train choices, and 78 purchases.

The comparisons are descriptive. Value also codes capacity. Leaving out a round reuses participants and may use later observations.

### Advance lottery information

`psychology.csv` records aggregate statistics from [Smillie et al. (2021)](https://doi.org/10.3758/s13415-021-00900-1), Experiment 1 (pp. 996–998, 139 participants). Calibration uses the rounded free and three-cent shares of 0.69 and 0.19. The test statistic is included for reference. The one-cent comparison uses only a visual check that all three bars in Figure 2 (p. 998) lie below 0.40. Cue calculations assume a fair lottery and a complete display, abstracting from masked checks. Predictions for reduced signal accuracy are extrapolations.

### Second gamble

`gamble.csv` records acceptances and group totals from [Ziano et al. (2021), Table 1](https://doi.org/10.1016/j.joep.2020.102350). The three independent groups faced a hypothetical second gamble after a win, a loss or an unknown first outcome. The study involved no information purchase.

### Ozone and report flags

`airquality.csv` is the [Rdatasets export](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/airquality.csv) of [R datasets::airquality](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html), covering 153 days in New York, May–September 1973. The New York State Department of Conservation supplied afternoon ozone and the National Weather Service supplied wind and solar radiation. The script checks the source checksum and retains 111 days complete on those three variables. Flags indicate wind below 10 mph and radiation above 200 Langleys. The two-band model splits ozone above 50 ppb. The three-band model also splits the lower band above 25 ppb.

Unsmoothed frequencies from 59 May–July days score each flag conditional on the observed ozone band on 52 August–September days. Both reports and all retained validation days receive equal weight. The records contain no report choices. Predicted wind shares assume logit precision 2.

## Reading the results

| Files in `results/` | Interpretation |
| --- | --- |
| `fees.csv`, `scale_curves.csv`, `crossings.csv` | Normalised fees by dependence level, action fees by future scale and numerical crossings with the next-outcome fee. Zero scale denotes deterministic choice. The additional fee plot uses `T075` and `T_tuned`. |
| `continuation.csv`, `heterogeneity.csv` | No-report and conditional probabilities, scaled surplus gain K and fee ratio T. The two-type example compares within-type gains with the pooled lower bound. |
| `regimes.csv`, `count_forecasts.csv`, `validation.csv` | Regime moments, information, all-alike and purchase probabilities, probabilities for zero to four successes and exact expected log loss per count by generator and model. |
| `fourth_moment.csv` | Sharp bounds in nats and normalised fees given moments v and w (S2.2). |
| `recovery.csv` | Table S6 selection probabilities. Multiply by 100 for percentages. The single and paired designs enumerate 201 and 10,201 count vectors and split likelihood ties equally. |
| `reversal.csv`, `gamble_contrast.csv` | Retailer information and action values by threshold, then predicted and observed unknown-outcome shares, log-odds contrast, standard error and 95% Wald limits (S5.2). |
| `transport_models.csv`, `transport_predictions.csv` | Table S2a coefficients, all-round fits and omitted-round predictions and losses per offer. The price coefficient multiplies negative price. The net model constrains both slopes to be equal. The trend variants add round number. |
| `cue_prices.csv`, `cue_rounding.csv`, `cue_predictions.csv` | Predictions by price, one-cent bounds under endpoint variation of ±0.005 and hypothetical choices by cue accuracy. |
| `ozone_counts.csv`, `ozone_daily.csv`, `ozone_summary.csv`, `ozone_monthly.csv` | Flag counts, daily validation scores, training information and predicted choices, and monthly and combined loss comparisons. Gain equals pooled loss minus conditional loss. |

