"""
make_tables.py: the tables of the paper and the additional tables, as CSV files in
results/tables/, from the result files in results/.

Tables (mean ± standard deviation over seeds 0 to 4 unless stated; CV-RMSE and errors in %;
"deviation" = signed deviation from truth, "error" = absolute error; resistances as multiples
of truth)
  table4_prediction_accuracy.csv   test CV-RMSE against the meter, S1, base noise and 5 and 10 %
                                   added noise, and against the clean load (Table 4)
  table5_coefficient_recovery.csv  S1, base noise: theta_T and theta_I deviations, R_s and R_inf
                                   errors (Table 5)
  table6_reference_checks.csv      (a) matched model, (b) least squares on the noise-free load of
                                   the dynamic building, (c) and (d) the dynamic baseline on
                                   noise-free and measured data (Table 6)
  table7_v5_bounds.csv             V5 at six bounds on R_inf: start, fitted R_inf, smallest
                                   theta_T error the bounds allow, CV-RMSE, deviations (Table 7)
  starting_values.csv              V4 from five starting values and with four prior weights
  temperature_weight.csv           V4 on S3 with the weight of the temperature term x 0.1, 1, 10
  v3_against_v4f.csv               V3 and V4F fitted with one solver, and the trained variants
  interior_mass.csv                the building with interior mass next to the main building
  conditioning.csv                 conditioning of the steady regression

Usage:  python src/make_tables.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import steady_operator as so
from model import BuildingParams

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
SHORT = {"V1_blackbox": "V1", "V2_soft_physics": "V2", "V3_hard_arch": "V3", "V4_neural_forcing": "V4",
         "V4F_fixed_Qint": "V4F", "V5_wrong_constraints": "V5"}
LABEL = {"V1": "V1: Black-box NN", "V2": "V2: Oracle-parameter reference", "V3": "V3: Hard arch.",
         "V4": "V4: Neural forcing", "V4F": "V4F: Known Q_int", "V5": "V5: Wrong constraints"}
ORDER = ["V1", "V2", "V3", "V4", "V4F", "V5"]


def runs(folder) -> pd.DataFrame:
    df = pd.read_csv(Path(folder) / "results_summary_seeds.csv")
    df["v"] = df["variant"].map(SHORT).fillna(df["variant"])
    return df


def jload(p):
    return json.loads(Path(p).read_text())


def ms(s, nd=2, sign=False):
    s = pd.Series(s, dtype=float).dropna()
    if len(s) == 0:
        return "n/a"
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    txt = f.format(s.mean()) + (f" ± {s.std():.{nd}f}" if len(s) > 1 else "")
    return txt + ("" if len(s) in (1, 5) else f" [n={len(s)}]")


# ── tables ──────────────────────────────────────────────────────────────────────────────

def table4(main):
    s1 = main[main["sensing"] == "S1"]
    rows = {}
    for v in ORDER:
        sv = s1[s1["v"] == v]
        nd = 1 if v == "V5" else 2
        rows[LABEL[v]] = {f"Against the meter, {lab}": ms(sv[sv["noise_pct"] == n]["test_cv_rmse"], nd)
                          for n, lab in [(0, "base noise"), (5, "base + 5 %"), (10, "base + 10 %")]}
        rows[LABEL[v]]["Against the clean load, base noise"] = ms(sv[sv["noise_pct"] == 0]["testclean_cv_rmse"], nd)
    return pd.DataFrame(rows).T.rename_axis("Variant")


def table5(main):
    s = main[(main["sensing"] == "S1") & (main["noise_pct"] == 0)]
    rows = {}
    for v in ["V3", "V4", "V4F", "V5"]:
        sv = s[s["v"] == v]
        rows[LABEL[v]] = {"θ_T deviation": ms(sv["dev_theta_T"], 1, True),
                          "θ_I deviation": ms(sv["dev_theta_I"], 1, True),
                          "R_s error": ms(sv["err_R_s"], 1), "R_inf error": ms(sv["err_R_inf"], 1)}
    return pd.DataFrame(rows).T.rename_axis("Variant")


def table6(ref_dir):
    S = jload(Path(ref_dir) / "least_squares_summary.json")
    rows = []
    p1, a0 = S["linear_fit"]["matched_model"], S["bounded_fit"]["matched_model"]
    b = a0["best"]
    rows.append({"Check": "(a) Matched model", "Data": "quasi-static operator output at the true resistances (noise-free)",
                 "Calibration": "quasi-static operator, internal gains known, three resistances fitted (bounds 0.1-5x)",
                 "Fit": f"exact least-squares solution for (θ_T, θ_I); bounded fit: best solution found from {a0['n_starts']} starts",
                 "θ_T deviation": f"{(p1['theta_T'] / TV['theta_T'] - 1) * 100:+.1e}",
                 "θ_I deviation": f"{(p1['theta_I'] / TV['theta_I'] - 1) * 100:+.1e}",
                 "R_zw/R*": "family", "R_wo/R*": "family",
                 "R_s/R*": f"{a0['near_R_s'][0]:.3f} to {a0['near_R_s'][1]:.3f}",
                 "R_inf/R*": f"{a0['near_R_inf'][0]:.3f} to {a0['near_R_inf'][1]:.3f}",
                 "Train CV-RMSE": f"{b['cv_train']:.3g}", "Test CV-RMSE": f"{b['cv_test']:.3g}",
                 "Starts at the best": f"{a0['n_near']} of {a0['n_starts']} (zero residual)"})
    fit_dyn = S["bounded_fit"]["dynamic"]
    b = fit_dyn["best"]
    rows.append({"Check": "(b) Least squares", "Data": "noise-free load of the dynamic 2R2C building",
                 "Calibration": "quasi-static operator, internal gains known, three resistances fitted (bounds 0.1-5x)",
                 "Fit": f"best solution found from {fit_dyn['n_starts']} starts",
                 "θ_T deviation": f"{b['err_theta_T']:+.2f}", "θ_I deviation": f"{b['err_theta_I']:+.2f}",
                 "R_zw/R*": f"{b['R_zw']:.3f}", "R_wo/R*": f"{b['R_wo']:.3f}", "R_s/R*": f"{b['R_s']:.3f}",
                 "R_inf/R*": f"{b['R_inf']:.3f}", "Train CV-RMSE": f"{b['cv_train']:.2f}", "Test CV-RMSE": f"{b['cv_test']:.2f}",
                 "Starts at the best": f"{fit_dyn['n_near']} of {fit_dyn['n_starts']}"})
    for lab, data, txt in [("(c) Dynamic baseline", "clean", "noise-free load of the dynamic 2R2C building"),
                           ("(d) Dynamic baseline", "measured", "measured load (base data: bias, noise, dropout)")]:
        sj = Path(ref_dir) / f"dynamic_baseline_{data}_summary.json"
        s = jload(sj)
        st = pd.read_csv(sj.with_name(sj.name.replace("_summary.json", "_starts.csv")))
        n1 = int((st["cost"] <= st["cost"].min() * 1.01).sum())
        b = s["best"]
        rows.append({"Check": lab, "Data": txt,
                     "Calibration": "dynamic 2R2C, internal gains known, three resistances fitted, heat capacities at true values",
                     "Fit": f"best solution found from {len(st)} starts",
                     "θ_T deviation": f"{b['dev_theta_T']:+.2f}", "θ_I deviation": f"{b['dev_theta_I']:+.2f}",
                     "R_zw/R*": f"{b['R_zw_x']:.3f}", "R_wo/R*": f"{b['R_wo_x']:.3f}", "R_s/R*": f"{b['R_s_x']:.3f}",
                     "R_inf/R*": f"{b['R_inf_x']:.3f}", "Train CV-RMSE": f"{b['train_cv']:.2f}",
                     "Test CV-RMSE": f"{b['test_cv']:.2f}" + ("" if data == "clean" else f" ({b['testclean_cv']:.2f} vs clean)"),
                     "Starts at the best": f"{n1} of {len(st)} within 1 % of the best cost"})
    return pd.DataFrame(rows)


def table7(v5_dir):
    B = pd.read_csv(Path(v5_dir) / "v5_bounds_smallest_error.csv").set_index("level")
    runs_ = runs(v5_dir)
    names = {"5x": "5× (as V4)", "0.2x": "0.2× (V5)"}
    rows = []
    for lvl in ["5x", "0.9x", "0.8x", "0.5x", "0.2x", "0.1x"]:
        s = runs_[runs_["config"] == f"V5_bound_{lvl}"]
        b = B.loc[lvl]
        rows.append({"R_inf upper bound": names.get(lvl, lvl.replace("x", "×")),
                     "R_inf bounds (× truth)": f"{b['R_inf_lo_x']:.3g} to {b['R_inf_hi_x']:.3g}",
                     "R_inf start (× truth)": f"{b['R_inf_start_x']:.3g}",
                     "Fitted R_inf (× truth)": ms(s["rec_R_inf"] / P.R_inf, 3),
                     "Smallest θ_T error the bounds allow": f"{b['min_dev_theta_T_pct']:+.1f}" if b['min_dev_theta_T_pct'] else "0",
                     "Test CV-RMSE": ms(s["test_cv_rmse"], 2),
                     "θ_T deviation": ms(s["dev_theta_T"], 1, True), "θ_I deviation": ms(s["dev_theta_I"], 1, True),
                     "n": len(s)})
    return pd.DataFrame(rows)


def starting_values(sw):
    rows = []
    cols = [("θ_T deviation", "dev_theta_T", 1, True), ("θ_I deviation", "dev_theta_I", 1, True),
            ("R_s error", "err_R_s", 1, False), ("R_inf error", "err_R_inf", 1, False),
            ("R_zw error", "err_R_zw", 1, False), ("R_wo error", "err_R_wo", 1, False),
            ("Test CV-RMSE", "test_cv_rmse", 2, False)]
    for cfg, lab in [("V4_start0.3", "start 0.3×"), ("V4_start0.7", "start 0.7×"), ("V4_start1.5", "start 1.5×"),
                     ("V4_start2.55", "start 2.55× (standard)"), ("V4_start4", "start 4×"),
                     ("V4_prior0", "prior weight 0"), ("V4_prior0.0005", "prior weight 5e-4"),
                     ("V4_prior0.005", "prior weight 5e-3 (standard)"), ("V4_prior0.05", "prior weight 5e-2")]:
        g = sw[sw["config"] == cfg]
        r = {"Setting": lab, "Varied": "start (prior weight 0.005)" if "start" in cfg else "prior weight (start 2.55×)"}
        r.update({c: ms(g[k], nd, sg) for c, k, nd, sg in cols})
        r["n"] = len(g)
        rows.append(r)
    return pd.DataFrame(rows)


def temperature_weight(tz, main):
    rows = []
    m = main[(main["v"] == "V4") & (main["noise_pct"] == 0)]
    for lab, g in [("S1 (no temperature data)", m[m["sensing"] == "S1"]),
                   ("S3, weight × 0.1", tz[tz["config"] == "V4_S3_tzscale0.1"]),
                   ("S3, weight × 1 (main grid)", m[m["sensing"] == "S3"]),
                   ("S3, weight × 10", tz[tz["config"] == "V4_S3_tzscale10"])]:
        rows.append({"V4, base noise": lab, "Test CV-RMSE": ms(g["test_cv_rmse"]),
                     "θ_T deviation": ms(g["dev_theta_T"], 2, True), "θ_I deviation": ms(g["dev_theta_I"], 2, True),
                     "Temperature term (weighted)": ms(g["L_tz"], 6) if "L_tz" in g else "n/a",
                     "Data term": ms(g["L_data"], 6), "n": len(g)})
    return pd.DataFrame(rows)


def v3_against_v4f(ref_dir, main):
    rows = []
    for s in jload(Path(ref_dir) / "one_solver_summary.json"):
        b = s["best"]
        rows.append({"Model": "one solver, data term only, " + ("true Q_int (as V4F)" if s["forcing"] == "true" else "V3 sinusoid"),
                     "Data": s["data"], "Fit": f"best solution found from 64 starts ({s['n_near']} at the best)",
                     "θ_T deviation": f"{b['dev_theta_T']:+.1f}", "θ_I deviation": f"{b['dev_theta_I']:+.1f}",
                     "R_s/R*": f"{b['R_s_x']:.3f}", "R_inf/R*": f"{b['R_inf_x']:.3f}",
                     "Train CV-RMSE": f"{b['train_cv']:.2f}", "Test CV-RMSE": f"{b['test_cv']:.2f}"})
    m = main[(main["sensing"] == "S1") & (main["noise_pct"] == 0)]
    for v in ["V3", "V4F"]:
        g = m[m["v"] == v]
        rows.append({"Model": f"trained {LABEL[v]} (main grid, own loss and prior)", "Data": "measured",
                     "Fit": "600 epochs, seeds 0-4", "θ_T deviation": ms(g["dev_theta_T"], 1, True),
                     "θ_I deviation": ms(g["dev_theta_I"], 1, True), "R_s/R*": ms(g["rec_R_s"] / TV["R_s"], 3),
                     "R_inf/R*": ms(g["rec_R_inf"] / P.R_inf, 3), "Train CV-RMSE": ms(g["train_cv_rmse"]),
                     "Test CV-RMSE": ms(g["test_cv_rmse"])})
    return pd.DataFrame(rows)


def interior_mass(im_dir, ref_dir, main):
    dt = runs(im_dir)
    rows = []
    m = main[(main["sensing"] == "S1") & (main["noise_pct"] == 0)]
    cols = [("θ_T deviation", "dev_theta_T", 1, True), ("θ_I deviation", "dev_theta_I", 1, True),
            ("R_s error", "err_R_s", 1, False), ("R_inf error", "err_R_inf", 1, False),
            ("Train CV-RMSE", "train_cv_rmse", 2, False), ("Test CV-RMSE", "test_cv_rmse", 2, False)]
    for lab, g0, g1 in [("V4, learned forcing (seeds 0-4)", m[m["v"] == "V4"], dt[dt["config"] == "interior_mass_V4"]),
                        ("V4F, known forcing (seed 0)", m[(m["v"] == "V4F") & (m["seed"] == 0)],
                         dt[dt["config"] == "interior_mass_V4F"])]:
        for building, g in [("main building", g0), ("building with interior mass", g1)]:
            r = {"Model": lab, "Building (measured data)": building}
            r.update({c: ms(g[k], nd, sg) for c, k, nd, sg in cols})
            rows.append(r)
    for folder, building in [(ref_dir, "main building"), (im_dir, "building with interior mass")]:
        for s in jload(Path(folder) / "one_solver_summary.json"):
            if s["data"] == "measured" and s["forcing"] == "true":
                b = s["best"]
                rows.append({"Model": "one solver (true Q_int, 64 starts)", "Building (measured data)": building,
                             "θ_T deviation": f"{b['dev_theta_T']:+.1f}", "θ_I deviation": f"{b['dev_theta_I']:+.1f}",
                             "R_s error": f"{b['err_R_s']:.1f}", "R_inf error": f"{b['err_R_inf']:.1f}",
                             "Train CV-RMSE": f"{b['train_cv']:.2f}", "Test CV-RMSE": f"{b['test_cv']:.2f}"})
    for folder, building in [(ref_dir, "main building"), (im_dir, "building with interior mass")]:
        sj = Path(folder) / "dynamic_baseline_measured_summary.json"
        s = jload(sj)
        st = pd.read_csv(sj.with_name(sj.name.replace("_summary.json", "_starts.csv")))
        b = s["best"]
        rows.append({"Model": f"dynamic baseline (gains known, three resistances fitted, heat capacities at true values; "
                              f"best solution found from {len(st)} starts)", "Building (measured data)": building,
                     "θ_T deviation": f"{b['dev_theta_T']:+.1f}", "θ_I deviation": f"{b['dev_theta_I']:+.1f}",
                     "R_s error": f"{b['err_R_s']:.1f}", "R_inf error": f"{b['err_R_inf']:.1f}",
                     "Train CV-RMSE": f"{b['train_cv']:.2f}", "Test CV-RMSE": f"{b['test_cv']:.2f}"})
    return pd.DataFrame(rows)


def conditioning(ref_dir):
    S = jload(Path(ref_dir) / "least_squares_summary.json")
    rows = []
    for t, lab in [("dynamic", "noise-free load of the dynamic building"),
                   ("matched_model", "quasi-static operator output (matched model)")]:
        p = S["linear_fit"][t]
        rows.append({"Target (true Q_int, training split)": lab, "hours used": p["n_used"],
                     "cond [T_oa−T_sp, I_sol] → (θ_T, θ_I)": f"{p['cond_theta']:.2f}",
                     "corr of θ estimates": f"{p['corr_theta']:+.3f}",
                     "singular values (G_s, G_inf, φ)": ", ".join(f"{x:.3g}" for x in p["sv_complete"]),
                     "θ_T dev (unbounded LS)": f"{(p['theta_T'] / TV['theta_T'] - 1) * 100:+.2f}",
                     "θ_I dev (unbounded LS)": f"{(p['theta_I'] / TV['theta_I'] - 1) * 100:+.2f}"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    R = Path(a.results)
    out = R / "tables"
    out.mkdir(parents=True, exist_ok=True)
    main_df = runs(R)
    ref = R / "reference_checks"
    T = {"table4_prediction_accuracy": (table4(main_df), True),
         "table5_coefficient_recovery": (table5(main_df), True),
         "table6_reference_checks": (table6(ref), False),
         "table7_v5_bounds": (table7(R / "v5_bounds"), False),
         "starting_values": (starting_values(runs(R / "starting_values")), False),
         "temperature_weight": (temperature_weight(runs(R / "temperature_weight"), main_df), False),
         "v3_against_v4f": (v3_against_v4f(ref, main_df), False),
         "interior_mass": (interior_mass(R / "interior_mass", ref, main_df), False),
         "conditioning": (conditioning(ref), False)}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, (df, idx) in T.items():
        df.to_csv(out / f"{name}.csv", index=idx)
        print(f"== {name}\n{df.to_string()}\n")


if __name__ == "__main__":
    main()
