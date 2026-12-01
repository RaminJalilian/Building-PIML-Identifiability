"""
retrofit.py: the retrofit test of the paper.

Intervention: a hypothetical insulation layer, an added resistance dR = 2.8e-3 K/W in series with
R_wo (R_wo doubles).

True effect: the dynamic 2R2C generator (model.simulate, the weather and gains of the main
building) run twice over the 90 days, with R_wo and with R_wo + dR, compared over the test period
(432 h). Reported: change in mean cooling load and in peak load (maximum after minus maximum
before).

Predicted effect of each calibrated model (main grid, S1, base noise, seeds 0 to 4): its own
quasi-static operator with R_wo_hat + dR, the same weather, and its internal gains frozen as
calibrated (the learned test-period Q_int of V2, V4 and V5, the V3 sinusoid, the true Q_int of
V4F). For each run with fitted resistances the prediction is also evaluated over its equivalence
family: the same theta_T and theta_I, with phi = R_wo/R_s over the interval inside the bounds of
0.1 to 5 times truth (fam_* columns). The dynamic baseline predicts with its dynamic model, states
carried from the start of the record. V1 has no building parameters and cannot represent the
retrofit.

Each row also gives test_cv_meter, the test CV-RMSE against the S1 meter. For the dynamic
baseline fitted on noise-free data it is computed from its predicted test load, so that every
model has the same x quantity in Figure 8b.

Hot-week series: the hourly load in the first four days of the hottest test week (the 7
consecutive whole days of the test period with the highest mean outdoor temperature): true load
before and after the retrofit (dynamic generator) and the load of one V4 run (seed 0) before and
after, from its operator with its learned internal gains frozen (Figure 8a).

Inputs: results/results_all.json (main grid), results/reference_checks/dynamic_baseline_*_summary.json,
data/sensing_S1.csv. Outputs in results/retrofit/: retrofit_runs.csv (one row per model run),
retrofit_aggregated.csv (mean per model), retrofit_summary.json (true effect), retrofit_report.txt,
retrofit_hot_week.csv and retrofit_hot_week.json.

Usage:  python src/retrofit.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import steady_operator as so
from dynamic_calibration import Forward2R2C
from identifiability import bounded_phi_interval
from model import BuildingParams, simulate
from variants import metrics, v3_schedule
from weather import synthetic_weather

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
DR = 2.8e-3
N_FAMILY = 201
HOT_WEEK_SEED = 0
HOT_DAYS = 4


def true_loads(df):
    """True test-period load before and after the retrofit (dynamic generator), in W."""
    wx = synthetic_weather(start="2023-07-01 00:00", hours=24 * 90, seed=0)
    base = simulate(wx, P, Q_int_peak_W=50_000.0)
    p1 = BuildingParams(R_wo=P.R_wo + DR)
    after = simulate(wx, p1, Q_int_peak_W=50_000.0)
    te = (df["split"] == "test").to_numpy()
    q0, q1 = base["Q_cw_W"].to_numpy()[te], after["Q_cw_W"].to_numpy()[te]
    repro = float(np.max(np.abs(base["Q_cw_W"].to_numpy() - df["Q_cw_W"].to_numpy())))
    return q0, q1, repro


def true_effect(df):
    q0, q1, repro = true_loads(df)
    return dict(mean_before_kW=q0.mean() / 1e3, mean_kW=(q1.mean() - q0.mean()) / 1e3,
                rel_mean_pct=(q1.mean() / q0.mean() - 1) * 100,
                peak_before_kW=q0.max() / 1e3, peak_kW=(q1.max() - q0.max()) / 1e3,
                rel_peak_pct=(q1.max() / q0.max() - 1) * 100, baseline_reproduction_max_abs_W=repro)


def hot_week(df_te):
    """The 7 consecutive whole days of the test period with the highest mean T_oa:
    (mean T_oa, first day, hour mask)."""
    ts = pd.DatetimeIndex(df_te["timestamp"])
    days = sorted(set(ts.normalize()))
    best = None
    for i in range(len(days) - 6):
        m = (ts >= days[i]) & (ts < days[i] + pd.Timedelta(days=7))
        if m.sum() != 168:
            continue
        t = float(df_te.loc[m, "T_oa_C"].mean())
        if best is None or t > best[0]:
            best = (t, days[i], m)
    return best


def static_effect(q_int, T_oa, I_sol, R):
    q0 = so.q_static(q_int, T_oa, I_sol, R[0], R[1], R[2])
    q1 = so.q_static(q_int, T_oa, I_sol, R[0], R[1] + DR, R[2])
    return (q1.mean() - q0.mean()) / 1e3, (q1.max() - q0.max()) / 1e3


def forcing_for(d, df_te):
    v = d["variant"]
    if v.startswith("V3"):
        return v3_schedule(df_te).astype(float)
    if v.startswith("V4F"):
        return df_te["Q_int_W"].to_numpy(np.float32).astype(float)
    if d.get("q_int_pred") is None:
        return None
    return np.asarray(d["q_int_pred"], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "results_all.json"))
    ap.add_argument("--dynamic", default=str(ROOT / "results" / "reference_checks"))
    ap.add_argument("--outdir", default=str(ROOT / "results" / "retrofit"))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "sensing_S1.csv", parse_dates=["timestamp"])
    te = (df["split"] == "test").to_numpy()
    df_te = df[te].reset_index(drop=True)
    T_oa = df_te["T_oa_C"].to_numpy(np.float32).astype(float)
    I_sol = df_te["I_sol_Wm2"].to_numpy(np.float32).astype(float)
    tru = true_effect(df)
    meter_te = df_te["Q_cw_meas_W"].to_numpy(float)
    hw_v4 = None
    L = [f"Retrofit test: dR = {DR:.1e} K/W in series with R_wo; test period ({te.sum()} h).",
         "True effect (dynamic generator): " + ", ".join(f"{k} {v:.4g}" for k, v in tru.items()), ""]
    rows = []
    for d in json.loads(Path(a.runs).read_text()):
        if d["sensing"] != "S1" or abs(d["noise_level"]) > 1e-9:
            continue
        if d["variant"].startswith("V1"):
            continue
        q_int = forcing_for(d, df_te)
        rec = d.get("recovered_rc") or {}
        if "R_zw" in rec:
            R = np.array([rec["R_zw"], rec["R_wo"], rec["R_inf"]])
        else:                                            # V2: resistances fixed at truth
            R = np.array([P.R_zw, P.R_wo, P.R_inf])
        m, pk = static_effect(q_int, T_oa, I_sol, R)
        th_T, th_I = so.theta(*R)
        row = dict(model="quasi-static", config=d.get("config", ""), variant=d["variant"],
                   sensing=d["sensing"], noise_pct=round(d["noise_level"] * 100), seed=d["seed"],
                   test_cv=d["metrics_test"]["cv_rmse"], test_cv_meter=d["metrics_test"]["cv_rmse"],
                   dev_theta_T=(th_T / TV["theta_T"] - 1) * 100, dev_theta_I=(th_I / TV["theta_I"] - 1) * 100,
                   pred_mean_kW=m, err_mean_pct=(m / tru["mean_kW"] - 1) * 100,
                   pred_peak_kW=pk, err_peak_pct=(pk / tru["peak_kW"] - 1) * 100)
        if "R_zw" in rec:
            edges = bounded_phi_interval(th_T, th_I)
            if edges is not None:
                phis = np.linspace(edges[0][0], edges[1][0], N_FAMILY)
                fam = so.family(th_T, th_I, phis)
                eff = np.array([static_effect(q_int, T_oa, I_sol, np.array([x, y, z]))
                                for x, y, z in zip(fam["R_zw"], fam["R_wo"], fam["R_inf"])])
                err = (eff[:, 0] / tru["mean_kW"] - 1) * 100
                row.update(fam_phi_lo=edges[0][0], fam_phi_hi=edges[1][0],
                           fam_mean_min_kW=eff[:, 0].min(), fam_mean_max_kW=eff[:, 0].max(),
                           fam_err_min_pct=err.min(), fam_err_max_pct=err.max())
        rows.append(row)
        if d["variant"].startswith("V4_") and d["seed"] == HOT_WEEK_SEED:
            q_b = so.q_static(q_int, T_oa, I_sol, R[0], R[1], R[2])
            q_a = so.q_static(q_int, T_oa, I_sol, R[0], R[1] + DR, R[2])
            stored = np.asarray(d["q_cw_pred"], float)
            hw_v4 = dict(before=q_b, after=q_a, seed=d["seed"],
                         max_abs_diff_stored_W=float(np.max(np.abs(stored - q_b))))
    f32 = lambda c: df[c].to_numpy(np.float32).astype(float)
    fwd = Forward2R2C(f32("T_oa_C"), f32("I_sol_Wm2"), f32("Q_int_W"))
    for sj in sorted(Path(a.dynamic).glob("dynamic_baseline_*_summary.json")):
        s = json.loads(sj.read_text())
        th = dict(s["best_th"])
        q0, _, _ = fwd.load(th, s["best_Tz0"], s["best_Tw0"])
        q1, _, _ = fwd.load(dict(th, R_wo_extra=DR), s["best_Tz0"], s["best_Tw0"])
        q0, q1 = q0[te], q1[te]
        m, pk = (q1.mean() - q0.mean()) / 1e3, (q1.max() - q0.max()) / 1e3
        rows.append(dict(model="dynamic 2R2C", config=s["data"], variant="dynamic_baseline",
                         sensing="S1", noise_pct=0, seed=-1,
                         test_cv=s["best"]["test_cv"], test_cv_meter=metrics(q0, meter_te)["cv_rmse"],
                         dev_theta_T=s["best"]["dev_theta_T"], dev_theta_I=s["best"]["dev_theta_I"],
                         pred_mean_kW=m, err_mean_pct=(m / tru["mean_kW"] - 1) * 100,
                         pred_peak_kW=pk, err_peak_pct=(pk / tru["peak_kW"] - 1) * 100))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "retrofit_runs.csv", index=False)

    t_mean, day0, wk = hot_week(df_te)
    idx = np.flatnonzero(wk)[: HOT_DAYS * 24]
    q0_true, q1_true, _ = true_loads(df)
    hw = pd.DataFrame(dict(timestamp=df_te.loc[idx, "timestamp"].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                           T_oa_C=df_te.loc[idx, "T_oa_C"].to_numpy(), I_sol_Wm2=df_te.loc[idx, "I_sol_Wm2"].to_numpy(),
                           meter_kW=meter_te[idx] / 1e3,
                           true_before_kW=q0_true[idx] / 1e3, true_after_kW=q1_true[idx] / 1e3,
                           V4_before_kW=hw_v4["before"][idx] / 1e3, V4_after_kW=hw_v4["after"][idx] / 1e3))
    hw.to_csv(out / "retrofit_hot_week.csv", index=False)
    hw_info = dict(rule=f"first {HOT_DAYS} days of the 7 consecutive whole days of the test period with the "
                        "highest mean outdoor temperature",
                   week_first_day=str(day0.date()), week_mean_T_oa_C=t_mean, hours=int(len(idx)),
                   first_hour=hw["timestamp"].iloc[0], last_hour=hw["timestamp"].iloc[-1],
                   V4_seed=hw_v4["seed"],
                   V4_recomputed_vs_stored_prediction_max_abs_W=hw_v4["max_abs_diff_stored_W"],
                   mean_kW={c: float(hw[c].mean()) for c in hw.columns if c.endswith("_kW")})
    (out / "retrofit_hot_week.json").write_text(json.dumps(hw_info, indent=2) + "\n")
    L += [f"Hot-week series: {hw_info['first_hour']} to {hw_info['last_hour']} ({len(idx)} h; the week from "
          f"{hw_info['week_first_day']} has a mean T_oa of {t_mean:.2f} C), V4 seed {hw_v4['seed']}; V4 load "
          f"recomputed in float64 vs its stored prediction: max |diff| {hw_v4['max_abs_diff_stored_W']:.2f} W", ""]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    num = [c for c in ["test_cv", "test_cv_meter", "dev_theta_T", "dev_theta_I", "pred_mean_kW", "err_mean_pct",
                       "pred_peak_kW", "err_peak_pct", "fam_err_min_pct", "fam_err_max_pct"] if c in tab]
    g = tab.groupby(["model", "variant", "config"], sort=False)[num]
    agg = g.mean().round(2)
    agg.insert(0, "n", g.size())
    sd = g.std().round(2)
    L += ["Mean over seeds (kW and %; err = relative error of the predicted change against the true change;",
          "fam_err_min/max = range of that error over the run's equivalence family)", agg.to_string(), "",
          "SD over seeds", sd.to_string(), ""]
    text = "\n".join(L)
    print(text)
    (out / "retrofit_report.txt").write_text(text + "\n")
    (out / "retrofit_summary.json").write_text(json.dumps(dict(true=tru, dR=DR), indent=2) + "\n")
    agg.to_csv(out / "retrofit_aggregated.csv")


if __name__ == "__main__":
    main()
