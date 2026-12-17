# Reproduction checks

We reran the analyses using the five original source files. Each file matched the SHA-256 digest recorded for the analysis. We used Python 3.13.5 with the versions in `requirements.txt`.

| Check | Result |
| --- | --- |
| Original inputs | 5/5 exact hashes |
| Individual and design analysis CSVs | 62/62 exact matches |
| All regenerated analysis CSVs | 90/90 exact matches |
| Bundled input CSVs | 4/4 unchanged |
| Reported numerical values | 396/396 passed |
| Manuscript figures | 2 PDF and 2 SVG files matched exactly |

The main run and the recovery and Horizon runs used separate working directories. We deleted the expected results before running each set of scripts. After the parallel runs finished, we collected their new outputs, regenerated both figures and compared all results with the saved files. The full serial command in `run_all.py` is also provided. The audit was completed on 17 December 2026.

`CSV_COMPARISON.csv` gives the comparison for each of the 94 core CSVs. `FRESH_R1_COMPARISON.csv` gives the comparison for the individual and design analysis results. `REPORTED_CHECKS.csv` gives the numerical checks for the manuscript and supplement. `INPUT_STATUS.json` records the checked source hashes. The supplied data were checked against previously recorded hashes. We used local copies for this run.

The calculations concern the specified models and samples. The numerical checks accompany the proofs and statistical analyses in the paper.
