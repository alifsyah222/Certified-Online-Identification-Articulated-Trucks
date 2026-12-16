# Certified online identification of articulated terminal trucks under load switching

Code and simulated dataset for the paper *Certified Online Identification of Articulated Terminal Trucks Under Load
Switching: A Multi-Output, Drift-Aware Data-Driven Lyapunov Audit for Yard Automation* (submitted to the Journal of
Automation and Intelligence). Every number and figure in the paper is produced by the scripts below.

## Requirements

Python 3.13 with the exact library versions used for the paper (NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2). Other platforms or library versions may change the last reported digit; the scripts run on Linux, Windows and macOS.

```
pip install -r requirements.txt
```

## Files

| File | Content |
|---|---|
| `truck_sim.py` | nonlinear single-track tractor-semitrailer model, sensor suite and yard maneuvers |
| `audit_truck.py` | multi-output RLS and EKF identifiers, Tier 1 and Tier 2 certificates, certified detector |
| `run_main.py` | Section 2 facts, Tables 3 to 6, Figs. 1 to 5 |
| `run_extended.py` | Tables 7 and 9, Sections 4.3 to 4.8 |
| `run_vehicle_ml.py` | Table 8 (load transfer, tire relaxation), Fig. 6, Sections 4.1, 4.5 and 4.8 |
| `run_residual.py` | directional radii with the measured decomposition residual, Section 4.8 |
| `truck_dataset.csv` | fifteen simulated records (seeds 1, 101, 3, 103) for readers without Python |

## Reproducing the results

```
python run_main.py          # about 20 min on 2 cores
python run_extended.py      # about 15 min
python run_vehicle_ml.py
python run_residual.py
```

Each script prints its results and writes them to the folder `results/` (set `TRUCK_RESULTS` to move it): a JSON file, a copy of the printed output (`log_<script>.txt`) and, for `run_main.py` and `run_vehicle_ml.py`, the figures as PNG. Simulated records are cached in
`.simcache/` (set `TRUCK_CACHE` to move it); `NPROC` sets the number of worker processes.

## Precomputed results

The folder `results/` holds the output of all four scripts, so every number in the paper can be checked without running the code; `results/README.md` lists the platform on which it was produced.

## Related work

The certificate extends M. A. P. Nasution et al., "A data-driven bounded-disturbance bounded-error (BDBE) Lyapunov
certificate for online EKF-based neural identification of a batch distillation column," *IEEE Access*, vol. 14,
pp. 172349-172372, 2026, doi:10.1109/ACCESS.2026.3749160.

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0.
