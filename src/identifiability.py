"""
identifiability.py: numerical check of the identifiability of the quasi-static operator (the
rank check of the paper). Reads data/sensing_S1.csv; writes results/reference_checks/
identifiability_report.txt, identifiability_summary.json and equivalence_family.csv. No training,
no randomness.

Checks:
  1. true values of theta_T, theta_I and phi = R_wo/R_s, and the size of each solar term;
  2. the theta form of the operator (steady_operator.q_static) against (a) an independent
     hour-by-hour solve of the two steady node balances and (b) the training operator
     variants.quasi_static_Q_cw (torch, float32), on all 2,160 hourly inputs;
  3. the assumptions of the identifiability result on these inputs: the hours on the unclipped
     branch, and (T_oa - T_sp) and I_sol not collinear (condition number);
  4. the equivalence family at the true coefficients: resistance sets with the same theta_T and
     theta_I reproduce the load exactly;
  5. the ranges of R_s and R_inf over the family, without and with the training bounds of 0.1 to 5
     times truth.

Usage:  python src/identifiability.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import steady_operator as so
from model import BuildingParams

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
LO, HI = 0.1, 5.0                       # training bounds on each resistance, x truth
TRUE_R = {"R_zw": P.R_zw, "R_wo": P.R_wo, "R_inf": P.R_inf}


def bounded_phi_interval(th_T, th_I):
    """Feasible phi interval when R_zw, R_wo and R_inf are each confined to [LO, HI] x truth.
    Dense grid, then each edge refined with brentq on the constraint that becomes active."""
    grid = np.linspace(1e-9, 1 - 1e-9, 2_000_001)

    def margins(phi):
        f = so.family(th_T, th_I, phi)
        out = {}
        for k, t in TRUE_R.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{k} >= {LO}x"] = np.where(f["physical"], np.log(f[k] / (LO * t)), -np.inf)
                out[f"{k} <= {HI}x"] = np.where(f["physical"], np.log(HI * t / f[k]), -np.inf)
        return out

    m = margins(grid)
    ok = np.all(np.vstack([v for v in m.values()]) >= 0, axis=0)
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    if np.any(np.diff(idx) != 1):
        raise RuntimeError("feasible set is not one interval")
    edges = []
    for i, j in [(idx[0], idx[0] - 1), (idx[-1], idx[-1] + 1)]:
        if j < 0 or j >= len(grid):
            edges.append((grid[i], "phi limit"))
            continue
        mj = margins(np.array([grid[j]]))
        active = [k for k, v in mj.items() if v[0] < 0][0]
        fn = lambda x, k=active: float(margins(np.array([x]))[k][0])
        edges.append((brentq(fn, min(grid[i], grid[j]), max(grid[i], grid[j]), xtol=1e-14), active))
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "results" / "reference_checks"))
    out = Path(ap.parse_args().outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data" / "sensing_S1.csv", parse_dates=["timestamp"])
    T_oa = df["T_oa_C"].to_numpy(float)
    I = df["I_sol_Wm2"].to_numpy(float)
    Q_int = df["Q_int_W"].to_numpy(float)
    Q_dyn = df["Q_cw_W"].to_numpy(float)              # clean load from the dynamic generator
    dT = T_oa - P.T_z_sp
    L, S = [], {}

    def say(s=""):
        L.append(s)

    # 1. true values -------------------------------------------------------------------------
    k_win = P.alpha_win * P.A_eff_win
    k_sa = P.alpha_sa * TV["G_s"]
    k_wall = (1 - P.alpha_win) * P.A_eff_win * TV["phi"]
    say("1. True values")
    say(f"   G_s = {TV['G_s']:.2f} W/K, G_inf = {TV['G_inf']:.2f} W/K, phi = R_wo/R_s = {TV['phi']:.4f}")
    say(f"   theta_T = G_s + G_inf = {TV['theta_T']:.2f} W/K")
    say(f"   theta_I = alpha_sa*G_s + (1-alpha_win)*A_eff*phi = {k_sa:.2f} + {k_wall:.2f} "
        f"= {TV['theta_I']:.2f} m2")
    say(f"   known window term alpha_win*A_eff = {k_win:.2f} m2 (enters the zone directly; not estimated)")
    S["true"] = {k: float(v) for k, v in TV.items()}

    # 2. theta form against independent solves ------------------------------------------------
    say("\n2. Theta form against independent calculations (all hours, true resistances)")
    S["verification"] = {}
    q_th = so.q_static(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf, clip=False)
    q_nd = so.q_nodal(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf)
    d = np.max(np.abs(q_th - q_nd))
    say(f"   theta form vs node-balance solve, max |diff| = {d:.2e} W")
    S["verification"]["theta_form_vs_nodal_W"] = float(d)
    import torch
    import variants                                     # the training operator
    rc = {"R_zw": P.R_zw, "R_wo": P.R_wo, "R_inf": P.R_inf, "A_eff_win": P.A_eff_win}
    q_code = variants.quasi_static_Q_cw(
        torch.tensor(Q_int, dtype=torch.float32, device=variants.DEVICE),
        T_oa.astype(np.float32), I.astype(np.float32), rc).cpu().numpy().astype(float)
    q_ref = so.q_static(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf, clip=True)
    rel = np.max(np.abs(q_code - q_ref)) / np.mean(q_ref)
    say(f"   theta form vs variants.quasi_static_Q_cw (float32), max |diff| / mean load = {rel:.2e}")
    S["verification"]["theta_form_vs_training_code_rel"] = float(rel)

    # 3. assumptions --------------------------------------------------------------------------
    say("\n3. Assumptions of the identifiability result on these inputs")
    q = so.q_static(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf, clip=False)
    say(f"   operator at truth, unclipped: min {q.min()/1e3:.2f} kW, hours <= 0: {int((q <= 0).sum())}")
    S["min_unclipped_kW"] = q.min() / 1e3
    S["hours_clipped"] = int((q <= 0).sum())
    for i in np.flatnonzero(q <= 0):
        say(f"      clipped hour {df['timestamp'].iloc[i]} ({df['split'].iloc[i]}): "
            f"T_oa {T_oa[i]:.2f} C, I_sol {I[i]:.1f} W/m2, Q_int {Q_int[i]/1e3:.2f} kW, "
            f"steady load {q[i]/1e3:+.2f} kW")
    say(f"   clean dynamic load: min {Q_dyn.min()/1e3:.2f} kW, max {Q_dyn.max()/1e3:.2f} kW")
    X = np.column_stack([dT, I])
    Xs = X / np.linalg.norm(X, axis=0)
    sv = np.linalg.svd(Xs, compute_uv=False)
    corr = np.corrcoef(dT, I)[0, 1]
    say(f"   corr(T_oa - T_sp, I_sol) = {corr:+.3f}; condition number of the column-normalized "
        f"design [T_oa - T_sp, I_sol] = {sv[0]/sv[-1]:.2f}")
    S["collinearity"] = {"corr": corr, "cond_unit_columns": sv[0] / sv[-1]}

    # 4. equivalence family -------------------------------------------------------------------
    say("\n4. Equivalence family at the true theta")
    say(f"   {'phi':>8s} {'G_s W/K':>9s} {'R_s/R*':>7s} {'G_inf W/K':>10s} {'R_inf/R*':>9s} "
        f"{'R_zw/R*':>8s} {'R_wo/R*':>8s} {'max|Q-Q*| W':>12s}")
    q_true = so.q_static(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf, clip=False)
    rows = []
    for phi in [1e-9, 0.1, 0.25, 0.5, 0.75, TV["phi"], 0.95, 1 - 1e-9]:
        f = so.family(TV["theta_T"], TV["theta_I"], phi)
        R_zw, R_wo, R_inf = float(f["R_zw"]), float(f["R_wo"]), float(f["R_inf"])
        dq = np.nan
        if 1e-6 < phi < 1 - 1e-6:
            dq = np.max(np.abs(so.q_nodal(Q_int, T_oa, I, R_zw, R_wo, R_inf) - q_true))
        label = "-> 0" if phi < 1e-6 else ("-> 1" if phi > 1 - 1e-6 else
                                          ("truth" if phi == TV["phi"] else f"{phi:.2f}"))
        say(f"   {label:>8s} {float(f['G_s']):9.1f} {float(f['R_s'])/TV['R_s']:7.3f} "
            f"{float(f['G_inf']):10.1f} {R_inf/P.R_inf:9.3f} {R_zw/P.R_zw:8.3f} "
            f"{R_wo/P.R_wo:8.3f} {dq:12.2e}")
        rows.append(dict(phi=phi, G_s=float(f["G_s"]), G_inf=float(f["G_inf"]),
                         R_s_ratio=float(f["R_s"]) / TV["R_s"], R_inf_ratio=R_inf / P.R_inf,
                         R_zw_ratio=R_zw / P.R_zw, R_wo_ratio=R_wo / P.R_wo, max_abs_dQ_W=dq))
    say("   (the load is checked with the node-balance solve; at phi -> 0 or 1 one resistance "
        "vanishes, so only the limits are listed)")
    grid = np.linspace(0.001, 0.999, 999)
    fam = so.family(TV["theta_T"], TV["theta_I"], grid)
    pd.DataFrame({"phi": grid, "G_s_W_per_K": fam["G_s"], "G_inf_W_per_K": fam["G_inf"],
                  "R_s_over_true": fam["R_s"] / TV["R_s"], "R_inf_over_true": fam["R_inf"] / P.R_inf,
                  "R_zw_over_true": fam["R_zw"] / P.R_zw, "R_wo_over_true": fam["R_wo"] / P.R_wo}
                 ).to_csv(out / "equivalence_family.csv", index=False)
    S["family_rows"] = rows

    # 5. ranges -------------------------------------------------------------------------------
    say("\n5. Ranges over the family (exact theta, known forcing and solar constants)")
    f0 = so.family(TV["theta_T"], TV["theta_I"], np.array([0.0, 1.0]))
    rs = f0["R_s"] / TV["R_s"]
    ri = f0["R_inf"] / P.R_inf
    say(f"   0 < phi < 1:              R_s/R* in ({rs[0]:.3f}, {rs[1]:.3f}),  "
        f"R_inf/R* in ({ri[1]:.3f}, {ri[0]:.3f})")
    edges = bounded_phi_interval(TV["theta_T"], TV["theta_I"])
    (p_lo, a_lo), (p_hi, a_hi) = edges
    fb = so.family(TV["theta_T"], TV["theta_I"], np.array([p_lo, p_hi]))
    rsb = fb["R_s"] / TV["R_s"]
    rib = fb["R_inf"] / P.R_inf
    say(f"   with 0.1-5x on each R:    phi in [{p_lo:.4f}, {p_hi:.4f}],  "
        f"R_s/R* in [{rsb[0]:.3f}, {rsb[1]:.3f}],  R_inf/R* in [{rib[1]:.3f}, {rib[0]:.3f}]")
    say(f"   active constraint at the lower end: {a_lo}; at the upper end: {a_hi}")
    S["ranges"] = {"unbounded": {"R_s": [rs[0], rs[1]], "R_inf": [ri[1], ri[0]]},
                   "bounded_0.1_5": {"phi": [p_lo, p_hi], "R_s": [rsb[0], rsb[1]],
                                     "R_inf": [rib[1], rib[0]], "active": [a_lo, a_hi]}}

    text = "\n".join(L) + "\n"
    (out / "identifiability_report.txt").write_text(text)
    (out / "identifiability_summary.json").write_text(json.dumps(S, indent=2, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
