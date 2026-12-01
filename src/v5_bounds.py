"""
v5_bounds.py: the smallest theta_T error that the bounds of each V5 level allow ("forced
Delta theta_T" in Table 7 of the paper). No training, no data.

theta_T = 1/(R_zw + R_wo) + 1/R_inf decreases in every
resistance. Over the box of ALL the resistance bounds of a level (R_zw and R_wo 0.1-5x truth,
R_inf from the level's lower to its upper bound), theta_T therefore ranges from its value at all
upper bounds to its value at all lower bounds; the smallest error is zero if the true theta_T lies
in that range, and the distance to the nearer end otherwise. The wall conductance can partly
compensate for the infiltration conductance, so the minimum depends on all the bounds.

Cross-check: bounded minimization of |theta_T/theta_T* - 1| from 27 starts inside the box (SciPy
L-BFGS-B on the log resistances); the best value must agree with the closed form.

Also listed: each level's R_inf start (bound midpoint) and theta_T at the starting resistances;
theta_I does not depend on R_inf, so its smallest error is the same at every level.

Output: results/v5_bounds/v5_bounds_smallest_error.csv, _report.txt and _summary.json.

Usage:  python src/v5_bounds.py
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import steady_operator as so
from model import BuildingParams

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
LEVELS = [("5x", 0.1, 5.0), ("0.9x", 0.1, 0.9), ("0.8x", 0.1, 0.8), ("0.5x", 0.1, 0.5),
          ("0.2x", 0.1, 0.2), ("0.1x", 1e-6 / P.R_inf, 0.1)]         # R_inf bounds, x truth
RS_LO, RS_HI = 0.1, 5.0                                              # R_zw and R_wo, x truth


def theta_T(rzw, rwo, rinf):
    return 1.0 / (rzw * P.R_zw + rwo * P.R_wo) + 1.0 / (rinf * P.R_inf)


def closed_form(lo, hi):
    t_min = theta_T(RS_HI, RS_HI, hi)
    t_max = theta_T(RS_LO, RS_LO, lo)
    t = TV["theta_T"]
    if t_min <= t <= t_max:
        return 0.0, t_min, t_max
    return (t_min / t - 1.0) * 100.0 if t < t_min else (t_max / t - 1.0) * 100.0, t_min, t_max


def numerical(lo, hi):
    b = [(np.log(RS_LO), np.log(RS_HI))] * 2 + [(np.log(lo), np.log(hi))]
    f = lambda z: (theta_T(*np.exp(z)) / TV["theta_T"] - 1.0) ** 2
    best = None
    for s in itertools.product([0.25, 0.5, 0.75], repeat=3):
        z0 = [bb[0] + q * (bb[1] - bb[0]) for bb, q in zip(b, s)]
        r = minimize(f, z0, method="L-BFGS-B", bounds=b, options=dict(ftol=1e-15, gtol=1e-12, maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    x = np.exp(best.x)
    return (theta_T(*x) / TV["theta_T"] - 1.0) * 100.0, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "results" / "v5_bounds"))
    out = Path(ap.parse_args().outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, lo, hi in LEVELS:
        cf, t_min, t_max = closed_form(lo, hi)
        nm, x = numerical(lo, hi)
        start = (lo + hi) / 2.0
        th_start = theta_T(2.55, 2.55, start)
        rows.append(dict(level=name, R_inf_lo_x=lo, R_inf_hi_x=hi, R_inf_start_x=start,
                         theta_T_min=t_min, theta_T_max=t_max,
                         min_dev_theta_T_pct=cf, min_dev_theta_T_numerical_pct=nm,
                         numerical_argmin_x=f"R_zw {x[0]:.4g}, R_wo {x[1]:.4g}, R_inf {x[2]:.4g}",
                         dev_theta_T_at_start_pct=(th_start / TV["theta_T"] - 1.0) * 100.0,
                         min_err_theta_I_pct=0.0))
    df = pd.DataFrame(rows)
    gap = float(np.max(np.abs(df["min_dev_theta_T_pct"] - df["min_dev_theta_T_numerical_pct"])))
    df.to_csv(out / "v5_bounds_smallest_error.csv", index=False)
    pd.set_option("display.width", 250)
    L = ["V5 bounds: smallest theta_T deviation the bounds allow (given ALL resistance bounds:",
         "R_zw and R_wo 0.1-5x truth, R_inf from the level's lower to upper bound). No training.",
         f"True theta_T = {TV['theta_T']:.3f} W/K (G_s {TV['G_s']:.3f} + G_inf {TV['G_inf']:.3f}).", "",
         df.drop(columns=["numerical_argmin_x"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"), "",
         "numerical minimizers: " + "; ".join(f"{r.level}: {r.numerical_argmin_x}" for r in df.itertuples()),
         f"closed form against numerical minimization: largest difference {gap:.2e} percentage points",
         "R_inf starts at the midpoint of its bounds at every level; dev_theta_T_at_start uses",
         "R_zw and R_wo at their start (2.55x truth). theta_I does not depend on R_inf; its smallest error",
         "is 0 at every level (the true R_zw and R_wo lie inside their bounds)."]
    text = "\n".join(L)
    print(text)
    (out / "v5_bounds_smallest_error_report.txt").write_text(text + "\n")
    (out / "v5_bounds_smallest_error_summary.json").write_text(json.dumps(
        dict(theta_T_true=TV["theta_T"], closed_vs_numerical_max_gap_pp=gap,
             levels=df.drop(columns=["numerical_argmin_x"]).to_dict(orient="records")), indent=2) + "\n")
    if gap > 1e-3:
        raise SystemExit("closed form and numerical minimum disagree")


if __name__ == "__main__":
    main()
