# Analysis guide

Run the commands from the repository root. The main command in the README uses a new working directory. The commands below select one set of participant analyses at a time and also regenerate the theory, aggregate and simulated results.

```bash
python run_all.py --mode choices --choices Raw_inputs/data2.csv --work-dir ../jocm_choices_run
python run_all.py --mode horizon --horizon Raw_inputs --work-dir ../jocm_horizon_run
```

The other participant analysis uses its saved outputs in these runs. For a full rerun, use `--mode full` as shown in the main README.

## Gershman

The [main guide](../Individual_and_Design/choices/BANDIT.md) describes the models, predictors and held-out predictions. The following notes cover the additional fits.

| Analysis | Code | Details |
| --- | --- | --- |
| Main choices | [bandit.py](../Individual_and_Design/choices/bandit.py) | [Guide](../Individual_and_Design/choices/BANDIT.md) |
| Reward variances | [fit_variances.py](../Individual_and_Design/choices/fit_variances.py) | [Guide](../Individual_and_Design/choices/FIT_VARIANCES.md) |
| Individual coefficients | [personal.py](../Individual_and_Design/choices/personal.py) | [Guide](../Individual_and_Design/choices/PERSONAL.md) |
| Flexible information weights | [scaled_bonus.py](../Individual_and_Design/choices/scaled_bonus.py) | [Guide](../Individual_and_Design/choices/SCALED_BONUS.md) |
| Model recovery | [recovery.py](../Individual_and_Design/choices/recovery.py) | [Guide](../Individual_and_Design/choices/RECOVERY.md) |
| Terminal transfer | [terminal_inertia.py](../Individual_and_Design/choices/terminal_inertia.py) | [Guide](../Individual_and_Design/choices/TERMINAL_INERTIA.md) |
| Later decisions | [endcheck.py](../Individual_and_Design/choices/endcheck.py) | [Guide](../Individual_and_Design/choices/ENDCHECK.md) |

## Horizon

See the [Horizon guide](../Individual_and_Design/horizon/README.md) for sample selection, predictors, cross-validation and output files. All three archives use the same analysis code with study-specific input parsers.

## Theory, summaries and simulations

[design.py](../Individual_and_Design/design.py) gives the fee and regime calculations. [reproduce.py](../Aggregate_and_Theory/reproduce.py) runs the additional exact calculations and published-summary analyses. [run_cases.py](../Synthetic_Designs/run_cases.py) generates the simulated choice data and fits the candidate models. [RESULTS_MAP.csv](../RESULTS_MAP.csv) identifies the files used in the paper.
