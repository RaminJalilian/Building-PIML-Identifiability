"""
simulate_interior_mass.py: data of the second building, which adds an interior-mass node
(furniture and floors) that none of the calibration models contains.

The node takes part of the window solar gain and part of the internal gains and releases them to
the zone later:

    zone: C_z dT_z/dt = (T_w - T_z)/R_zw + (T_oa - T_z)/R_inf + (T_m - T_z)/R_zm
                        + (1 - f_sol)*alpha_win*A_eff*I_sol + (1 - f_int)*Q_int - Q_hvac
    mass: C_m dT_m/dt = (T_z - T_m)/R_zm + f_sol*alpha_win*A_eff*I_sol + f_int*Q_int
    wall and controller: as in model.py

Parameters, derived below from illustrative values of the medium class of ISO 13790:
    C_m  = 165,000 J/(m2 K) * 3,000 m2 - (C_z + C_w)                 = 2.6e8 J/K
    H_zm = 1/(1/(3.45*4.5*A_f) + 1/(9.1*2.5*A_f)), A_f = 3,000 m2      = 27,683 W/K
    f_sol = 2.5/4.5, f_int = 0.5*2.5/4.5

Data: weather seed 1, 90 days from Monday 1 July 2024, the occupancy schedule and 50 kW peak of
the main building, measurement seed 43, sensing seed 100, 80/20 chronological split. The
integrator is that of model.simulate (RK45, rtol 1e-6, atol 1e-8, maximum step 900 s, linear
input interpolation). Initial state: T_z = T_sp + 0.5, T_w = (T_sp + T_oa(0))/2 and T_m = T_z(0).

Checks
  1. with f_sol = f_int = 0 and the mass node decoupled, the generator reproduces the true
     columns of data/synthetic_dataset.csv (weather seed 0, start 1 July 2023)
  2. the clean load stays positive at every hour
  3. the energy balance closes over the period
  4. the change the mass node makes to the clean load is reported

Outputs: data/interior_mass_dataset.csv, data/interior_mass_sensing_S1.csv (the energy-only
view used in the paper), results/interior_mass/interior_mass_generator_report.txt and
interior_mass_generator_summary.json.

Usage:  python src/simulate_interior_mass.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from model import BuildingParams, _make_interp, internal_gains_schedule
from simulate import add_measurement_layer, make_sensing_configs
from weather import synthetic_weather

ROOT = Path(__file__).resolve().parents[1]
P = BuildingParams()

# ── inputs ──────────────────────────────────────────────────────────────────────
A_F = 3000.0                 # m2, floor area (BuildingParams)
KAPPA_MEDIUM = 165_000.0     # J/(m2 K) of floor area, ISO 13790 medium class (illustrative)
A_TOT_RATIO = 4.5            # A_tot / A_f, ISO 13790 (illustrative)
A_M_RATIO = 2.5              # A_m / A_f, medium class
H_IS = 3.45                  # W/(m2 K), air to surface
H_MS = 9.1                   # W/(m2 K), surface to mass


def mass_params() -> dict:
    C_m = KAPPA_MEDIUM * A_F - (P.C_z + P.C_w)
    H_air_surf = H_IS * A_TOT_RATIO * A_F
    H_surf_mass = H_MS * A_M_RATIO * A_F
    H_zm = 1.0 / (1.0 / H_air_surf + 1.0 / H_surf_mass)
    f_sol = A_M_RATIO / A_TOT_RATIO
    return dict(C_m=C_m, R_zm=1.0 / H_zm, H_zm=H_zm, f_sol=f_sol, f_int=0.5 * f_sol,
                tau_m_h=C_m / H_zm / 3600.0, inputs=dict(A_f=A_F, kappa_medium=KAPPA_MEDIUM,
                A_tot_ratio=A_TOT_RATIO, A_m_ratio=A_M_RATIO, h_is=H_IS, h_ms=H_MS))


def rhs3(t, x, p, mp, fT, fI, fQ, coupled=True):
    T_z, T_w, T_m = x
    T_oa, I_sol, Q_int = float(fT(t)), float(fI(t)), float(fQ(t))
    Q_hvac = np.clip(p.K_T * (T_z - p.T_z_sp), 0.0, p.Q_max)
    Q_win = p.alpha_win * p.A_eff_win * I_sol
    Q_zm = (T_m - T_z) / mp["R_zm"] if coupled else 0.0
    dTz = ((T_w - T_z) / p.R_zw + (T_oa - T_z) / p.R_inf + Q_zm
           + (1 - mp["f_sol"]) * Q_win + (1 - mp["f_int"]) * Q_int - Q_hvac) / p.C_z
    dTw = ((T_z - T_w) / p.R_zw + (T_oa + p.alpha_sa * I_sol - T_w) / p.R_wo
           + (1 - p.alpha_win) * p.A_eff_win * I_sol) / p.C_w
    dTm = (-Q_zm + mp["f_sol"] * Q_win + mp["f_int"] * Q_int) / mp["C_m"] if coupled else 0.0
    return [dTz, dTw, dTm]


def simulate3(wx, mp, coupled=True, Q_int_peak_W=50_000.0, dense=False):
    ts = pd.DatetimeIndex(wx["timestamp"])
    t = (ts - ts[0]).total_seconds().to_numpy()
    Q_int = internal_gains_schedule(ts, Q_int_peak_W=Q_int_peak_W)
    T_oa, I_sol = wx["T_oa_C"].to_numpy(), wx["I_sol_Wm2"].to_numpy()
    fT, fI, fQ = _make_interp(t, T_oa), _make_interp(t, I_sol), _make_interp(t, Q_int)
    x0 = [P.T_z_sp + 0.5, 0.5 * (P.T_z_sp + T_oa[0]), P.T_z_sp + 0.5]
    if not coupled:
        # mass node decoupled: integrate the zone and wall states only, so that RK45's error
        # norm (an RMS over the state vector) and hence its steps are those of model.simulate
        Tm0 = x0[2]
        fun = lambda tt, x: rhs3(tt, [x[0], x[1], Tm0], P, mp, fT, fI, fQ, False)[:2]
        x0 = x0[:2]
    else:
        fun = lambda tt, x: rhs3(tt, x, P, mp, fT, fI, fQ, coupled)
    sol = solve_ivp(fun, (t[0], t[-1]), x0,
                    t_eval=t, method="RK45", rtol=1e-6, atol=1e-8, max_step=900.0,
                    dense_output=dense)
    if not sol.success:
        raise RuntimeError(sol.message)
    if sol.y.shape[0] == 2:
        T_z, T_w = sol.y
        T_m = np.full_like(T_z, np.nan)
    else:
        T_z, T_w, T_m = sol.y
    Q = np.clip(P.K_T * (T_z - P.T_z_sp), 0.0, P.Q_max)
    out = pd.DataFrame({"timestamp": ts, "T_z": T_z, "T_w": T_w, "T_m": T_m, "Q_hvac_W": Q,
                        "Q_cw_W": Q, "P_elec_W": Q / P.COP_eff + P.P_aux, "Q_int_W": Q_int})
    return out, sol, (fT, fI, fQ)


def energy_balance(sol, mp, fns, t_end):
    """Closure of the heat balance over the period, by quadrature of the flows on a 60 s grid
    of the dense solution: sum of gains - cooling - change in stored heat."""
    fT, fI, fQ = fns
    tt = np.arange(0.0, t_end + 1.0, 60.0)
    T_z, T_w, T_m = sol.sol(tt)
    T_oa, I_sol, Q_int = fT(tt), fI(tt), fQ(tt)
    Q_hvac = np.clip(P.K_T * (T_z - P.T_z_sp), 0.0, P.Q_max)
    gains = (T_oa - T_z) / P.R_inf + (T_oa + P.alpha_sa * I_sol - T_w) / P.R_wo \
        + P.A_eff_win * I_sol + Q_int
    trap = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(tt)))
    E_in, E_cool = trap(gains), trap(Q_hvac)
    dU = P.C_z * (T_z[-1] - T_z[0]) + P.C_w * (T_w[-1] - T_w[0]) + mp["C_m"] * (T_m[-1] - T_m[0])
    resid = E_in - E_cool - dU
    return dict(E_gains_GJ=E_in / 1e9, E_cooling_GJ=E_cool / 1e9, dU_GJ=dU / 1e9,
                residual_GJ=resid / 1e9, residual_rel_to_cooling=resid / E_cool)


def daily_profile(Q, ts):
    d = pd.DataFrame({"Q": Q, "day": ts.normalize(), "hour": ts.hour})
    g = d.groupby("day")
    peak = g["Q"].max()
    hour = d.loc[g["Q"].idxmax(), "hour"].to_numpy()
    return peak.to_numpy(), hour


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "results" / "interior_mass"))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    data_out = ROOT / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    mp = mass_params()
    L = ["Building with an interior-mass node (illustrative ISO 13790 values).",
         "  " + ", ".join(f"{k} {v:.6g}" for k, v in mp.items() if k != "inputs"), ""]
    summary = dict(mass_params=mp)

    # check 1: decoupled generator against the main dataset
    wx0 = synthetic_weather(start="2023-07-01 00:00", hours=24 * 90, seed=0)
    dec, _, _ = simulate3(wx0, dict(mp, f_sol=0.0, f_int=0.0), coupled=False)
    ref = pd.read_csv(ROOT / "data" / "synthetic_dataset.csv")
    diff1 = {c: float(np.max(np.abs(dec[c].to_numpy() - ref[c].to_numpy()))) for c in ["T_z", "T_w", "Q_cw_W"]}
    ok1 = diff1["Q_cw_W"] < 1.0 and diff1["T_z"] < 1e-5 and diff1["T_w"] < 1e-5
    L.append("1. decoupled (f_sol = f_int = 0, no mass coupling; zone and wall states integrated) against "
             "data/synthetic_dataset.csv: " + ", ".join(f"max |diff| {k} {v:.3e}" for k, v in diff1.items())
             + f"  ->  {'PASS' if ok1 else 'FAIL'} (tolerance 1 W, 1e-5 K)")
    summary["check1_max_abs_diff"] = diff1

    # the data of this building
    wx = synthetic_weather(start="2024-07-01 00:00", hours=24 * 90, seed=1)
    df, sol, fns = simulate3(wx, mp, coupled=True, dense=True)
    df["T_oa_C"] = wx["T_oa_C"].values
    df["I_sol_Wm2"] = wx["I_sol_Wm2"].values
    Q = df["Q_cw_W"].to_numpy()
    ok2 = bool(Q.min() > 0)
    L.append(f"2. clean load: min {Q.min()/1e3:.2f} kW, max {Q.max()/1e3:.2f} kW, mean {Q.mean()/1e3:.2f} kW "
             f"->  {'PASS' if ok2 else 'FAIL'} (positive at every hour)")
    eb = energy_balance(sol, mp, fns, (len(df) - 1) * 3600.0)
    ok3 = abs(eb["residual_rel_to_cooling"]) < 1e-3
    L.append("3. energy balance over the period: " + ", ".join(f"{k} {v:.6g}" for k, v in eb.items())
             + f"  ->  {'PASS' if ok3 else 'FAIL'} (|residual| < 0.1 % of the cooling energy)")
    summary.update(check2=dict(min_kW=Q.min() / 1e3, max_kW=Q.max() / 1e3, mean_kW=Q.mean() / 1e3),
                   check3=eb)

    # check 4: what the mass node changes (same weather and gains, 2R2C generator without the node)
    no_mass, _, _ = simulate3(wx, dict(mp, f_sol=0.0, f_int=0.0), coupled=False)
    Q0 = no_mass["Q_cw_W"].to_numpy()
    ts = pd.DatetimeIndex(df["timestamp"])
    pk1, hr1 = daily_profile(Q, ts)
    pk0, hr0 = daily_profile(Q0, ts)
    c4 = dict(mean_kW_with=Q.mean() / 1e3, mean_kW_without=Q0.mean() / 1e3,
              mean_daily_peak_kW_with=pk1.mean() / 1e3, mean_daily_peak_kW_without=pk0.mean() / 1e3,
              mean_peak_hour_with=float(hr1.mean()), mean_peak_hour_without=float(hr0.mean()),
              rms_difference_kW=float(np.sqrt(np.mean((Q - Q0) ** 2)) / 1e3),
              max_abs_difference_kW=float(np.max(np.abs(Q - Q0)) / 1e3),
              cv_rmse_between_pct=float(np.sqrt(np.mean((Q - Q0) ** 2)) / Q0.mean() * 100))
    L.append("4. effect of the mass node on the clean load (same weather and gains, without the node): "
             + ", ".join(f"{k} {v:.4g}" for k, v in c4.items()))
    summary["check4"] = c4

    # measurement layer and sensing views, as simulate.py, with this building's seeds
    df = add_measurement_layer(df, seed=43)
    split = int(0.80 * len(df))
    df["split"] = "train"
    df.loc[df.index >= split, "split"] = "test"
    df.to_csv(data_out / "interior_mass_dataset.csv", index=False)
    s1 = make_sensing_configs(df, sparse_frac=0.10, seed=100)["S1"]
    s1.to_csv(data_out / "interior_mass_sensing_S1.csv", index=False)
    L.append(f"Data written to data/interior_mass_dataset.csv and data/interior_mass_sensing_S1.csv "
             f"(train {(df.split == 'train').sum()} h, test {(df.split == 'test').sum()} h; "
             f"meter dropout {int(df['cw_dropout'].sum())} h)")
    summary["all_checks_pass"] = bool(ok1 and ok2 and ok3)
    L.append(f"ALL CHECKS: {'PASS' if summary['all_checks_pass'] else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    (out / "interior_mass_generator_report.txt").write_text(text + "\n")
    (out / "interior_mass_generator_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    raise SystemExit(0 if summary["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
