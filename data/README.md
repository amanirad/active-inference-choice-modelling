# Data

The analyses use published transport and lottery summaries, weather records, four public experimental archives and simulated observations. We recruited no new participants.

## Experimental archives

| Study | Source | File used here | Analysis sample |
| --- | --- | --- | --- |
| [Gershman (2018)](https://doi.org/10.1016/j.cognition.2017.12.014) | [GitHub, fixed revision](https://github.com/sjgershm/exploration/tree/fcdc026528228db61c85e59e2c9fb865db08c699) | `data2.csv` | 44 IDs, 8,800 choices |
| [Mizell et al. (2024)](https://doi.org/10.1037/pag0000791) | [OSF](https://osf.io/z6rm8/) | `lifespan.csv` | 113 IDs, 14,461 games |
| Mizell et al., sensitivity sample | [OSF](https://osf.io/download/2r5pz/) | `age.csv` | 86 IDs, 11,005 games |
| [Wang and Wilson (2026)](https://doi.org/10.1371/journal.pcbi.1014026) | [GitHub, fixed revision](https://github.com/wangxsiyu/Paper_PlosCB_2026_RandomDeterministicNoise/tree/3c945430d3885b53a6b86b316a382e21e4ef2b47) | `wang.csv` | 79 IDs, 12,712 games after the age filter |
| [Zajkowski et al. (2017)](https://doi.org/10.7554/eLife.27430) | [Harvard Dataverse](https://doi.org/10.7910/DVN/CZT6EE) | `TMS.tab` | 31 IDs, 9,600 games |

The 86-ID Mizell sample is a subset of the 113-ID archive. The Wang archive contains 13,341 games before filtering. The analysis keeps games from adults aged 18 or older and groups the two retained files with a common numeric ID in one fold. The Zajkowski analysis keeps sessions from the same ID together. Further details are in the [Gershman guide](../Individual_and_Design/choices/BANDIT.md) and [Horizon guide](../Individual_and_Design/horizon/README.md).

The original files remain with their source repositories. [RAW_MANIFEST.csv](../RAW_MANIFEST.csv) lists the exact source names, dimensions, direct download URLs and SHA-256 digests. From the repository root, run:

```bash
python fetch_inputs.py --mode full --download --raw-dir Raw_inputs
python check_inputs.py --results
```

You can also place local copies of the five files in `Raw_inputs/` and run the second command. The source names in the manifest show how to name local copies. The scripts check the digests before fitting. Follow the terms of the original providers when using their records. The repository keeps the source links rather than redistributing participant records.

## Published summaries and weather records

| Input | Source |
| --- | --- |
| [Transport](../Aggregate_and_Theory/transport.csv) | Denant-Boemont and Petiot (2003), Tables 1–3 |
| [Lottery](../Aggregate_and_Theory/psychology.csv) | Smillie et al. (2021), Experiment 1 |
| [Gamble](../Aggregate_and_Theory/gamble.csv) | Ziano et al. (2021), Table 1 |
| [Air quality](../Aggregate_and_Theory/airquality.csv) | R `datasets::airquality` via Rdatasets |

The Bifulco et al. (2014) route shares are recorded in [transport.py](../Individual_and_Design/transport.py). The [aggregate analysis guide](../Aggregate_and_Theory/README.md) gives the source tables, links and coding details.

## Simulated data

[synthetic_choices.csv](../Synthetic_Designs/results/synthetic_choices.csv) contains the simulated choice observations. [synthetic_forecasts.csv](../Synthetic_Designs/results/synthetic_forecasts.csv) contains the simulated observation-model data. The designs and generating settings are in [run_cases.py](../Synthetic_Designs/run_cases.py).
