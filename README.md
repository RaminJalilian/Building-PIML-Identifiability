# Building-PIML-Identifiability

The code, synthetic data and results that support the paper *Physics-Informed Neural Calibration
of RC Building Energy Models: Prediction Accuracy versus Parameter Identifiability* by Ramin
Jalilian and Ehsan Kamel.

## Layout

```
Building-PIML-Identifiability/
├── src/        simulation, calibration variants, experiments, reference checks, retrofit test,
│               tables and figures
├── data/       synthetic datasets (main building and building with interior mass) and the
│               S1/S2/S3 sensing views
├── results/    run records of the main grid; starting_values/, temperature_weight/, v5_bounds/,
│               reference_checks/, interior_mass/, retrofit/ and tables/
└── figures/    Figures 1 to 8 of the paper
```

## Requirements

```bash
python -m venv .venv && source .venv/bin/activate          # CPython 3.10.12
pip install -r requirements.txt
```

The results were produced on Apple silicon with this SciPy build (wheel tag `macosx_12_0_arm64`):
`pip install --only-binary=:all: -r requirements.txt "scipy @ https://files.pythonhosted.org/packages/a0/6e/0c3bf90fae0e910c274db43304ebe25a6b391327f3f10b5dcc638c090795/scipy-1.15.3-cp310-cp310-macosx_12_0_arm64.whl#sha256=ad3432cb0f9ed87477a8d97f03b763fd1d57709f1bbde3c9369b1dff5503b253"`

## Regenerating

```bash
python src/simulate.py                                     # -> data/, main building (seconds)
python src/simulate_interior_mass.py                       # -> data/, building with interior mass (~20 s)
python src/experiment.py                                   # -> results/, main grid of 270 runs (~25 min)
python src/experiment.py --experiment starting_values      # -> results/starting_values/ (~4 min)
python src/experiment.py --experiment temperature_weight   # -> results/temperature_weight/ (~1 min)
python src/experiment.py --experiment v5_bounds            # -> results/v5_bounds/ (~2 min)
python src/experiment.py --experiment interior_mass        # -> results/interior_mass/ (~1 min)
python src/v5_bounds.py                                    # -> results/v5_bounds/ (seconds)
python src/identifiability.py                              # -> results/reference_checks/ (seconds)
python src/reference_checks.py                             # -> results/reference_checks/ (seconds)
python src/reference_checks.py --building interior_mass    # -> results/interior_mass/ (seconds)
python src/dynamic_calibration.py --data clean             # -> results/reference_checks/ (~25 min)
python src/dynamic_calibration.py --data measured          # -> results/reference_checks/ (~25 min)
python src/dynamic_calibration.py --data measured --building interior_mass   # -> results/interior_mass/ (~30 min)
python src/retrofit.py                                     # -> results/retrofit/ (~1 min)
python src/make_tables.py                                  # -> results/tables/ (seconds)
python src/make_figures.py                                 # -> figures/, Figures 2 to 8 (~10 s)
```

Run the commands in this order: the experiments need the data, the retrofit test needs the main
grid and the dynamic calibration, and the tables and figures need all results. The commands
overwrite the files in `data/`, `results/` and `figures/`. The scripts find their folders from the
repository root and can be run from any working directory. The times are for an Apple silicon
computer; the trained variants run on the PyTorch MPS device when it is available, and the dynamic
calibration uses 8 processes (option `--workers`). Figure 1 is a drawing and is not produced
by the code.

## Integrity

The SHA-256 hash and size of every data, results and figure file are listed in
[`INTEGRITY.md`](INTEGRITY.md), with the command that writes each file. [`PROVENANCE.md`](PROVENANCE.md)
gives the software versions and the device.

## Citation

> Jalilian, R., and Kamel, E. (2026). *Physics-Informed Neural Calibration of RC Building Energy
> Models: Prediction Accuracy versus Parameter Identifiability.*

## License

MIT, see [`LICENSE`](LICENSE). Copyright © 2026 Ramin Jalilian and Ehsan Kamel.

Version 2.0.0. The previous release, v1.0.0, remains available from the repository's releases and its Zenodo record.
