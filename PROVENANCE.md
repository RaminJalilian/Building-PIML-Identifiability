# Provenance

**Paper:** *Physics-Informed Neural Calibration of RC Building Energy Models: Prediction Accuracy
versus Parameter Identifiability*. Ramin Jalilian and Ehsan Kamel, New York Institute of
Technology (2026).

**Version:** 2.0.0

**Export date:** 2026-12-01

## Contents

- `src/`: the code. `simulate.py` and `simulate_interior_mass.py` write the synthetic data;
  `variants.py` and `experiment.py` train the six calibration variants (main grid and the
  additional experiments); `identifiability.py`, `reference_checks.py`, `dynamic_calibration.py`
  and `v5_bounds.py` compute the reference checks and the V5 bound analysis; `retrofit.py` runs the
  retrofit test; `make_tables.py` and `make_figures.py` write the tables and Figures 2 to 8.
  `model.py`, `weather.py` and `steady_operator.py` hold the building model, the weather generator
  and the quasi-static operator.
- `data/`: the synthetic dataset of the main building and its sensing views S1, S2 and S3, and the
  dataset of the building with interior mass with its S1 view.
- `results/`: the run records and summary tables of the main grid (270 runs), the additional
  experiments, the reference checks, the building with interior mass, the retrofit test, and the
  tables of the paper as CSV files.
- `figures/`: Figures 1 to 8 of the paper (PNG, and PDF for Figures 2 to 8).

## Software and device

- Interpreter: CPython 3.10.12.
- Packages: numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, torch 2.11.0, matplotlib 3.10.9; with
  contourpy 1.3.2, cycler 0.12.1, filelock 3.29.0, fonttools 4.62.1, fsspec 2026.4.0, Jinja2 3.1.6,
  kiwisolver 1.5.0, MarkupSafe 3.0.3, mpmath 1.3.0, networkx 3.4.2, packaging 26.2, pillow 12.2.0,
  pyparsing 3.3.2, python-dateutil 2.9.0.post0, pytz 2026.2, six 1.17.0, sympy 1.14.0,
  typing_extensions 4.15.0, tzdata 2026.2.
- SciPy wheel: `scipy-1.15.3-cp310-cp310-macosx_12_0_arm64` (the install command is in the README).
- Device: Apple silicon Mac; the trained variants ran on the PyTorch MPS backend, the dynamic
  calibration and the least-squares fits on the CPU.

The results are deterministic on this setup: every run seeds its own random generators, and
repeated runs give identical values. On other hardware or software builds the trained results may
differ in the last digits.

## Integrity

Every SHA-256 hash and size in [`INTEGRITY.md`](INTEGRITY.md) was verified against the exported
files at export.
