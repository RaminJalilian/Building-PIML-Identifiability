"""
reference_checks.py: the least-squares reference checks of the paper. No training, no randomness.

All fits use the quasi-static operator (steady_operator) on the S1 training split (1,728 h); the
test split (432 h) is used only to report out-of-sample fit error.

Part A, main building (results/reference_checks/least_squares_*):
  Targets, both with the true internal gains Q_int and without noise:
    dynamic        the clean load of the dynamic 2R2C building (check (b), least-squares check)
    matched_model  the load of the quasi-static operator at the true resistances, clipped at zero
                   like the operator (check (a), matched model)
  1. Linear least squares in the identifiable coefficients (unbounded):
         Q - Q_int - alpha_win*A_eff*I_sol = theta_T*(T_oa - T_sp) + theta_I*I_sol
     Reported: estimates and errors, fit errors, the condition number of the regression and the
     correlation of the two estimates, the singular values of the three-column design in
     (G_s, G_inf, phi) (rank two), and the resistances the estimates imply.
  2. Bounded nonlinear least squares in the three resistances, 0.1 to 5 times truth as in
     training: MSE/mean(target)^2 of the clipped operator, from the 64 starts that combine 0.2,
     0.7, 2.55 and 4.5 times truth (the truth is never a start); the best solution found and the
     spread over the starts that reach it.

Part B, V3 against V4F with one solver (results/reference_checks/one_solver_* for the main
building, results/interior_mass/one_solver_* with --building interior_mass):
  Bounded nonlinear least squares in the three resistances (scipy least_squares, trust region
  reflective, bounds 0.1 to 5 times truth), data term only, the same 64 starts, tolerances 1e-12
  and at most 2000 evaluations per start. Only the internal gains differ: the true Q_int (as V4F)
  or the sinusoid of V3. Data: the S1 training split, noise-free load and measured load.

Usage:
  python src/reference_checks.py                              # main building, parts A and B
  python src/reference_checks.py --building interior_mass     # second building, part B
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import steady_operator as so
from identifiability import bounded_phi_interval
from model import BuildingParams
from variants import v3_schedule

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
LO, HI = 0.1, 5.0
TRUE_R = np.array([P.R_zw, P.R_wo, P.R_inf])
START_FACTORS = [0.2, 0.7, 2.55, 4.5]               # dispersed; the truth (1.0) is excluded
K_WALL = (1 - P.alpha_win) * P.A_eff_win
DATA_FILES = {"main": "sensing_S1.csv", "interior_mass": "interior_mass_sensing_S1.csv"}
OUT_DIRS = {"main": "reference_checks", "interior_mass": "interior_mass"}


# ── part A: least-squares check and matched model ────────────────────────────

def cv(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)) / np.mean(y) * 100.0)


def corr_from_design(X):
    """Correlation matrix of OLS estimates, from (X'X)^-1 (scale free)."""
    C = np.linalg.inv(X.T @ X)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def svals(X):
    Xs = X / np.linalg.norm(X, axis=0)
    return np.linalg.svd(Xs, compute_uv=False)


def implied(th_T, th_I):
    """Resistances that give (theta_T, theta_I): the family over phi = R_wo/R_s."""
    f = so.family(th_T, th_I, np.linspace(1e-6, 1 - 1e-6, 200_001))
    if f["physical"].any():
        rs = f["R_s"][f["physical"]] / TV["R_s"]
        ri = f["R_inf"][f["physical"]] / P.R_inf
        txt = f"R_s/R* in [{rs.min():.3f}, {rs.max():.3f}], R_inf/R* in [{ri.min():.3f}, {ri.max():.3f}]"
        e = bounded_phi_interval(th_T, th_I)
        if e is None:
            txt += "; no member inside the 0.1-5x bounds"
        else:
            fb = so.family(th_T, th_I, np.array([e[0][0], e[1][0]]))
            rsb, rib = fb["R_s"] / TV["R_s"], fb["R_inf"] / P.R_inf
            txt += (f"; inside 0.1-5x: R_s/R* in [{rsb.min():.3f}, {rsb.max():.3f}], "
                    f"R_inf/R* in [{rib.min():.3f}, {rib.max():.3f}]")
        return txt
    return "no physical member (G_s <= 0 for every phi in (0, 1))"


def fit_set(data):
    """Bounded least squares in the three resistances (x = log(R / truth)) from 64 starts."""
    lo, hi = np.full(3, np.log(LO)), np.full(3, np.log(HI))
    Q_int, T_oa, I, y = data["train"]
    mu, N = np.mean(y), len(y)

    def to_R(x):
        return TRUE_R * np.exp(x)

    def resid(x):
        R = to_R(x)
        q = so.q_static(Q_int, T_oa, I, R[0], R[1], R[2], clip=True)
        return (q - y) / (mu * np.sqrt(N))

    rows = []
    for fac in itertools.product(START_FACTORS, repeat=3):
        x0 = np.log(np.array(fac))
        res = least_squares(resid, x0, bounds=(lo, hi), method="trf", jac="3-point",
                            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=4000)
        R = to_R(res.x)
        th_T, th_I = so.theta(R[0], R[1], R[2])
        q_tr = so.q_static(Q_int, T_oa, I, *R, clip=True)
        Qi_te, To_te, I_te, y_te = data["test"]
        q_te = so.q_static(Qi_te, To_te, I_te, *R, clip=True)
        sv = np.linalg.svd(res.jac[:N], compute_uv=False)
        rows.append(dict(
            target=data["name"], start=fac,
            status=int(res.status), nfev=int(res.nfev), cost=2 * res.cost,
            L_data=float(np.mean((q_tr - y) ** 2) / mu ** 2),
            cv_train=cv(q_tr, y), cv_test=cv(q_te, y_te),
            R_zw=R[0] / P.R_zw, R_wo=R[1] / P.R_wo, R_inf=R[2] / P.R_inf,
            R_s=(R[0] + R[1]) / TV["R_s"], phi=R[1] / (R[0] + R[1]),
            theta_T=th_T, theta_I=th_I,
            err_theta_T=(th_T - TV["theta_T"]) / TV["theta_T"] * 100,
            err_theta_I=(th_I - TV["theta_I"]) / TV["theta_I"] * 100,
            at_bound=int(np.sum(np.isclose(res.x, lo, atol=1e-6) | np.isclose(res.x, hi, atol=1e-6))),
            jac_sv_ratio=float(sv[-1] / sv[0]) if sv[0] > 0 else np.nan,
        ))
    return rows


def least_squares_checks(out: Path):
    df = pd.read_csv(ROOT / "data" / "sensing_S1.csv", parse_dates=["timestamp"])
    parts = {s: df[df["split"] == s] for s in ("train", "test")}

    def arrays(d, target):
        Q_int, T_oa, I = (d[c].to_numpy(float) for c in ("Q_int_W", "T_oa_C", "I_sol_Wm2"))
        if target == "dynamic":
            y = d["Q_cw_W"].to_numpy(float)
        else:
            y = so.q_static(Q_int, T_oa, I, P.R_zw, P.R_wo, P.R_inf, clip=True)
        return Q_int, T_oa, I, y

    datasets = {t: {"name": t, **{s: arrays(parts[s], t) for s in parts}} for t in ("dynamic", "matched_model")}
    L, S = [], {"linear_fit": {}, "bounded_fit": {}}

    def say(s=""):
        L.append(s)

    say(f"True values: theta_T = {TV['theta_T']:.2f} W/K, theta_I = {TV['theta_I']:.2f} m2, "
        f"G_s = {TV['G_s']:.2f} W/K, G_inf = {TV['G_inf']:.2f} W/K, phi = {TV['phi']:.4f}")
    say("All fits: true Q_int, noise-free targets, training split; CV-RMSE in % of the mean target.")
    say("Targets: dynamic = clean load of the dynamic building; matched_model = load of the quasi-static "
        "operator at the true resistances.")

    # 1. linear least squares
    say("\n1. Unbounded linear least squares in (theta_T, theta_I)")
    for t, d in datasets.items():
        Q_int, T_oa, I, y = d["train"]
        use = y > 0                                   # the clipped hours carry no linear information
        dT = T_oa - P.T_z_sp
        X = np.column_stack([dT, I])[use]
        z = (y - Q_int - P.alpha_win * P.A_eff_win * I)[use]
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        th_T, th_I = beta
        q_tr = so.q_theta(Q_int, T_oa, I, th_T, th_I)
        Qi, To, Ie, ye = d["test"]
        q_te = so.q_theta(Qi, To, Ie, th_T, th_I)
        # elementwise product instead of X @ beta: numpy's Accelerate matmul raises spurious
        # floating-point warnings here although the result is finite and correct
        resid_rms = float(np.sqrt(np.mean(((X * beta).sum(axis=1) - z) ** 2)))
        c_th = corr_from_design(X)[0, 1]
        sv_th = svals(X)
        Xc = np.column_stack([dT + P.alpha_sa * I, dT, K_WALL * I])[use]
        sv_c = svals(Xc)
        nclip = int((so.q_theta(Q_int, T_oa, I, th_T, th_I, clip=False) <= 0).sum())
        say(f"\n  target = {t}  ({use.sum()} of {len(y)} training hours used; "
            f"{len(y) - use.sum()} hours with zero target left out)")
        say(f"    theta_T = {th_T:9.2f} W/K   error {100*(th_T/TV['theta_T']-1):+7.2f} %")
        say(f"    theta_I = {th_I:9.2f} m2    error {100*(th_I/TV['theta_I']-1):+7.2f} %")
        say(f"    fit: residual RMS {resid_rms/1e3:.3e} kW; CV-RMSE train {cv(q_tr, y):.3f} %, "
            f"test {cv(q_te, ye):.3f} %; training hours where the fitted operator clips: {nclip}")
        say(f"    conditioning (column-normalized):")
        say(f"      [T_oa-T_sp, I_sol]           -> (theta_T, theta_I): cond {sv_th[0]/sv_th[-1]:6.2f}, "
            f"corr of estimates {c_th:+.3f}")
        say(f"      [T_sa-T_sp, T_oa-T_sp, k*I]  -> (G_s, G_inf, phi): singular values "
            f"{', '.join(f'{s:.3g}' for s in sv_c)} (rank 2: phi is not identifiable)")
        say(f"    implied resistances: {implied(th_T, th_I)}")
        S["linear_fit"][t] = dict(theta_T=th_T, theta_I=th_I, cv_train=cv(q_tr, y), cv_test=cv(q_te, ye),
                                  resid_rms_W=resid_rms, cond_theta=sv_th[0] / sv_th[-1], corr_theta=c_th,
                                  sv_complete=list(sv_c), n_used=int(use.sum()), n_clip_fit=nclip)

    # 2. bounded nonlinear least squares
    say("\n2. Bounded nonlinear least squares in the resistances (0.1-5x truth), clipped operator")
    say(f"  starts: every combination of {START_FACTORS} x truth (64 starts)")
    say("  'near-best' = starts whose final cost is within 1e-8 relative (plus 1e-14) of the best")
    say("  termination status (scipy least_squares): 1 gradient tolerance, 2 cost tolerance, "
        "3 step tolerance, 4 cost and step tolerance; 0 or less would mean not converged")
    all_rows = []
    for t in datasets:
        rows = fit_set(datasets[t])
        all_rows += rows
        r = pd.DataFrame(rows)
        best = r.loc[r["cost"].idxmin()]
        near = r[r["cost"] <= best["cost"] * (1 + 1e-8) + 1e-14]
        say(f"\n  target = {t}")
        say(f"    best solution found from {len(r)} starts: cost {best['cost']:.3e} (data term {best['L_data']:.3e}); "
            f"CV-RMSE train {best['cv_train']:.3f} %, test {best['cv_test']:.3f} %")
        say(f"          R_s/R* {best['R_s']:.3f}  R_inf/R* {best['R_inf']:.3f}  "
            f"R_zw/R* {best['R_zw']:.3f}  R_wo/R* {best['R_wo']:.3f}  phi {best['phi']:.3f}  "
            f"params at a bound: {best['at_bound']}")
        say(f"          theta_T error {best['err_theta_T']:+.2f} %, theta_I error "
            f"{best['err_theta_I']:+.2f} %; Jacobian s_min/s_max {best['jac_sv_ratio']:.2e}")
        say(f"    near-best starts: {len(near)} of {len(r)}; across them R_s/R* "
            f"[{near['R_s'].min():.3f}, {near['R_s'].max():.3f}], R_inf/R* "
            f"[{near['R_inf'].min():.3f}, {near['R_inf'].max():.3f}], phi "
            f"[{near['phi'].min():.3f}, {near['phi'].max():.3f}], max |theta error| "
            f"{max(near['err_theta_T'].abs().max(), near['err_theta_I'].abs().max()):.2e} %")
        st = r["status"].value_counts().to_dict()
        say(f"    termination status counts (scipy least_squares): {st}")
        S["bounded_fit"][t] = dict(
            best={k: (float(best[k]) if not isinstance(best[k], tuple) else list(best[k]))
                  for k in best.index if k not in ("target",)},
            n_near=int(len(near)), n_starts=int(len(r)),
            near_R_s=[float(near["R_s"].min()), float(near["R_s"].max())],
            near_R_inf=[float(near["R_inf"].min()), float(near["R_inf"].max())],
            near_phi=[float(near["phi"].min()), float(near["phi"].max())],
            status_counts={str(k): int(v) for k, v in st.items()})

    # matched model: exact coefficients and a family of exact fits
    p1 = S["linear_fit"]["matched_model"]
    a0 = S["bounded_fit"]["matched_model"]
    ok1 = (abs(p1["theta_T"] / TV["theta_T"] - 1) < 1e-9 and abs(p1["theta_I"] / TV["theta_I"] - 1) < 1e-9
           and a0["best"]["cost"] < 1e-20)
    say("\nMATCHED MODEL")
    say(f"  1. Noise-free fit: linear residual RMS {p1['resid_rms_W']:.1e} W, theta errors "
        f"{100*(p1['theta_T']/TV['theta_T']-1):+.1e} % and {100*(p1['theta_I']/TV['theta_I']-1):+.1e} %; "
        f"bounded fit cost {a0['best']['cost']:.1e} -> {'PASS' if ok1 else 'FAIL'}")
    say(f"  2. Equivalence family: {a0['n_near']} of {a0['n_starts']} starts reach zero "
        f"residual, at R_s/R* from {a0['near_R_s'][0]:.3f} to {a0['near_R_s'][1]:.3f}, R_inf/R* from "
        f"{a0['near_R_inf'][0]:.3f} to {a0['near_R_inf'][1]:.3f} and phi from {a0['near_phi'][0]:.3f} to "
        f"{a0['near_phi'][1]:.3f} (identifiability.py gives the bounded family range).")
    S["matched_model_exact"] = bool(ok1)

    ms = pd.DataFrame(all_rows)
    ms["start"] = ms["start"].apply(lambda s: "x".join(str(f) for f in s))
    ms.to_csv(out / "least_squares_multistart.csv", index=False)
    text = "\n".join(L) + "\n"
    (out / "least_squares_report.txt").write_text(text)
    (out / "least_squares_summary.json").write_text(json.dumps(S, indent=2, default=float) + "\n")
    print(text)


# ── part B: V3 against V4F with one solver ───────────────────────────────────

R_LO, R_HI = 0.1 * TRUE_R, 5.0 * TRUE_R
TOL, MAX_NFEV = 1e-12, 2000


def cv_obs(p, y):
    m = np.isfinite(y)
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)) / y[m].mean() * 100)


def solve(df, forcing, data):
    tr = df["split"].to_numpy() == "train"
    f32 = lambda c: df[c].to_numpy(np.float32).astype(float)
    T_oa, I_sol = f32("T_oa_C"), f32("I_sol_Wm2")
    q_int = f32("Q_int_W") if forcing == "true" else v3_schedule(df).astype(float)
    y_all = df["Q_cw_W"].to_numpy(float) if data == "clean" else df["Q_cw_meas_W"].to_numpy(float)
    clean = df["Q_cw_W"].to_numpy(float)
    y = y_all[tr]
    m = np.isfinite(y)
    mu, n = y[m].mean(), m.sum()

    def model(R, sel=slice(None)):
        return so.q_static(q_int[sel], T_oa[sel], I_sol[sel], R[0], R[1], R[2], clip=True)

    def resid(R):
        return (model(R, tr)[m] - y[m]) / (mu * np.sqrt(n))

    runs = []
    for fct in itertools.product(START_FACTORS, repeat=3):
        x0 = np.array(fct) * TRUE_R
        s = least_squares(resid, x0, bounds=(R_LO, R_HI), x_scale=TRUE_R, method="trf",
                          ftol=TOL, xtol=TOL, gtol=TOL, max_nfev=MAX_NFEV)
        runs.append((fct, s))
    costs = np.array([2 * s.cost for _, s in runs])
    rows = []
    for (fct, s), c in zip(runs, costs):
        R = s.x
        th_T, th_I = so.theta(*R)
        q = model(R)
        rows.append(dict(start=str(fct), cost=c, status=s.status, nfev=s.nfev,
                         R_zw_x=R[0] / P.R_zw, R_wo_x=R[1] / P.R_wo, R_inf_x=R[2] / P.R_inf,
                         R_s_x=(R[0] + R[1]) / TV["R_s"],
                         err_R_s=abs((R[0] + R[1]) / TV["R_s"] - 1) * 100,
                         err_R_inf=abs(R[2] / P.R_inf - 1) * 100,
                         dev_theta_T=(th_T / TV["theta_T"] - 1) * 100,
                         dev_theta_I=(th_I / TV["theta_I"] - 1) * 100,
                         train_cv=cv_obs(q[tr], y_all[tr]), test_cv=cv_obs(q[~tr], y_all[~tr]),
                         testclean_cv=cv_obs(q[~tr], clean[~tr]),
                         at_bound=int(np.sum(np.isclose(R, R_LO, rtol=1e-6) | np.isclose(R, R_HI, rtol=1e-6)))))
    tab = pd.DataFrame(rows)
    best = tab.iloc[int(np.argmin(costs))]
    near = tab[tab["cost"] <= costs.min() * (1 + 1e-6)]
    spread = {k: (float(near[k].min()), float(near[k].max()))
              for k in ["R_s_x", "R_inf_x", "dev_theta_T", "dev_theta_I"]}
    return tab, best, len(near), spread


def one_solver(out: Path, building: str):
    df = pd.read_csv(ROOT / "data" / DATA_FILES[building], parse_dates=["timestamp"])
    L = [f"V3 against V4F with one solver ({building} building, {DATA_FILES[building]}): data term only, "
         "bounds 0.1-5x, 64 dispersed starts, tolerance 1e-12, at most 2000 evaluations; only the "
         "internal gains differ.", ""]
    summary, all_rows = [], []
    for data in ["clean", "measured"]:
        for forcing in ["true", "v3"]:
            tab, best, n_near, spread = solve(df, forcing, data)
            tag = f"{data} data / {'true Q_int (as V4F)' if forcing == 'true' else 'V3 sinusoid'}"
            L.append(f"== {tag}")
            L.append(f"  best solution found from 64 starts: cost {best['cost']:.6e}; {n_near} starts within "
                     f"1e-6 of it; status codes {sorted(set(tab['status']))}")
            L.append(f"  R_zw {best['R_zw_x']:.3f}x  R_wo {best['R_wo_x']:.3f}x  R_inf {best['R_inf_x']:.3f}x  "
                     f"R_s {best['R_s_x']:.3f}x  (errors R_s {best['err_R_s']:.1f} %, R_inf {best['err_R_inf']:.1f} %); "
                     f"theta_T {best['dev_theta_T']:+.1f} %, theta_I {best['dev_theta_I']:+.1f} %; "
                     f"resistances at a bound: {int(best['at_bound'])}")
            L.append(f"  CV-RMSE: train {best['train_cv']:.2f} %, test {best['test_cv']:.2f} %, "
                     f"test against the clean load {best['testclean_cv']:.2f} %")
            L.append("  spread over the starts that reach the best cost: "
                     + ", ".join(f"{k} {lo:.3f} to {hi:.3f}" for k, (lo, hi) in spread.items()))
            L.append("")
            summary.append(dict(data=data, forcing=forcing, n_near=n_near,
                                spread=spread, best={k: (v.item() if hasattr(v, "item") else v)
                                                     for k, v in best.items()}))
            tab.insert(0, "forcing", forcing)
            tab.insert(0, "data", data)
            all_rows.append(tab)
    text = "\n".join(L)
    print(text)
    (out / "one_solver_report.txt").write_text(text + "\n")
    (out / "one_solver_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    pd.concat(all_rows).to_csv(out / "one_solver_starts.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", choices=list(DATA_FILES), default="main")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    out = Path(a.outdir) if a.outdir else ROOT / "results" / OUT_DIRS[a.building]
    out.mkdir(parents=True, exist_ok=True)
    if a.building == "main":
        least_squares_checks(out)
    one_solver(out, a.building)


if __name__ == "__main__":
    main()
