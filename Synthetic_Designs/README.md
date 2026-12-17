# Simulated choice and forecast data

`run_cases.py` generates the route and consumer choice datasets, estimates six logit specifications and compares their prediction and recovery. It also generates the state-space forecasting example. All generating settings and random seeds are in the script.

The results are in `results/`. The choice data are simulated, using the designs in Supplement S6. The two recovery tables record the performance of the specified candidate models on those designs.

Run `python run_cases.py` followed by `python validate_results.py` from this directory in a working copy. The root-level `run_all.py` runs both scripts in a separate directory.
