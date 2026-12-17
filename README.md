# Active inference as a generative choice kernel: what can the price of information identify?

Jamal Amani Rad, Thomas O. Hancock and Stephane Hess

Research materials for our manuscript submitted to the Journal of Choice Modelling.

## About the study

We examine how information affects choice when people can learn about a hidden state, predict a future outcome or improve a subsequent decision. We derive restrictions on the price people would pay for information and study when choice data can distinguish these motives. We also compare information-sensitive choice models using published transport and lottery summaries and four experimental archives.

The analyses include bounds on information gain, comparisons of information gain and instrumental value, held-out choice prediction, model recovery and checks on alternative learning and choice specifications.

## Data, code and results

| Directory or file | Contents |
| --- | --- |
| [data](data/) | Data sources, sample definitions and instructions for obtaining the original files |
| [Individual_and_Design](Individual_and_Design/) | Choice models, theory calculations, transport comparisons, Gershman and Horizon analyses |
| [Aggregate_and_Theory](Aggregate_and_Theory/) | Published summaries, information-purchase analyses, air quality and exact model comparisons |
| [Synthetic_Designs](Synthetic_Designs/) | Simulated route and consumer choices and state-space checks |
| [results](results/) | Manuscript and supplementary tables |
| [figures](figures/) | Manuscript figures in PNG, PDF and SVG |
| [provenance](provenance/) | Software versions, input hashes and reproduction checks |
| [RESULTS_MAP.csv](RESULTS_MAP.csv) | Code and output files for each result in the paper |

The five original experimental files are available from their respective repositories. The [data guide](data/README.md) and [source manifest](RAW_MANIFEST.csv) give the links and file hashes. The published summaries and simulated observations used in our analyses are supplied here.

## Manuscript and supplementary materials

The two main tables and eleven supplementary tables are available as [CSV files](results/publication_tables/). See the [table index](results/publication_tables/TABLE_MANIFEST.csv) for their analysis outputs. Both manuscript figures are in [figures/publication/Main](figures/publication/Main/).

![Normalised fees for information](figures/publication/Main/Figure_1.png)

Figure 1. Normalised fees for forecasting, learning about the regime and acting on the report.

| Supplement | Analysis | Code and results |
| --- | --- | --- |
| S1–S2 | Information value, fee separation and regime bounds | [Design](Individual_and_Design/design.py), [additional calculations](Aggregate_and_Theory/results/) |
| S3 | Transport, learning targets and model comparisons | [Transport](Individual_and_Design/transport.py), [Gershman](Individual_and_Design/choices/) |
| S4 | Continuation, prior actions and the Horizon Task | [Continuation](Individual_and_Design/choices/continuation.py), [Horizon](Individual_and_Design/horizon/) |
| S5 | Lottery, gamble and air-quality examples | [Aggregate analyses](Aggregate_and_Theory/) |
| S6 | Model discrimination and simulations | [Exact comparison](Aggregate_and_Theory/results/recovery.csv), [simulations](Synthetic_Designs/) |

## Running the code

We used Python 3.13.5 for the full reproduction check. From the repository directory, create an environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_release.py
python verify_all.py
```

To rebuild the theory calculations, published-summary analyses, simulations and figures using the saved participant-level results, run:

```bash
python run_all.py --mode offline --work-dir ../jocm_offline_run
```

To fit all models again from the original experimental records, run:

```bash
python fetch_inputs.py --mode full --download --raw-dir Raw_inputs
python check_inputs.py --results
python run_all.py --mode full --choices Raw_inputs/data2.csv --horizon Raw_inputs --work-dir ../jocm_full_run
```

If you already have the five files, place them in `Raw_inputs/` and start with `check_inputs.py`. The full run includes the original cross-validation, jackknife, bootstrap and model recovery settings. It takes longer than the offline run. Each run writes to a new directory and leaves the supplied results unchanged. The [analysis guide](analyses/README.md) describes individual runs and their outputs.

We reproduced all 90 analysis CSVs and both vector figures using the original inputs. All 396 reported-value checks passed. The [reproduction notes](provenance/README.md) describe the runs and provide the comparison files.

## Citation

Amani Rad, J., Hancock, T. O., & Hess, S. (2026). Active inference as a generative choice kernel: what can the price of information identify? Manuscript submitted to the Journal of Choice Modelling.

See [CITATION.cff](CITATION.cff) for citation details.

## Use of the materials

Please cite the paper and the original studies when using the materials. For reuse of our code and materials, please contact the authors. The terms of the original repositories apply to their data. See [LICENSE](LICENSE).
