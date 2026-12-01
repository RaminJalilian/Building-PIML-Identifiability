"""
dynamic_calibration.py: the dynamic baseline, a conventional calibration of the full 2R2C model
(reference checks (c) and (d) of the paper, and the building with interior mass).

The forward model is a separate implementation of the 2R2C building of model.py: zone and wall
nodes, the clipped proportional controller, inputs interpolated linearly between the hourly
values, integrated by scipy solve_ivp (Radau, analytic Jacobian of the right-hand side, maximum
step 900 s, rtol 1e-8, atol 1e-10).

The fit estimates R_zw, R_wo and R_inf (log scale, bounds 0.1 to 5 times truth) with the internal
gains known and the heat capacities C_z and C_w at their true values, plus the initial wall
temperature T_w(0). T_z(0) comes from the first meter reading through the controller,
T_sp + Q(0)/K_T; on measured data it is estimated as well, started from that reading. The
objective is the data term of the trained variants, (Q_model - y)/(mean(y)*sqrt(n)) over the
observed training hours, so 2*cost = MSE/mean(y)^2. It is minimized by scipy least_squares (trust
region reflective) from 16 starts; the finite-difference step of each parameter is chosen by a
step scan at two starts. The test period continues the training simulation.

Steps
  1. Forward-model check (main building only): at the true parameters and the generator's initial
     state the forward model reproduces the clean load (CV-RMSE below 0.1 %).
  2. Finite-difference step scan.
  3. All 16 starts; for each, the termination status, cost, estimates, coefficient errors and
     training and test CV-RMSE. The truth is never a start; the objective at the truth is reported
     for reference.

Outputs (results/reference_checks/ for the main building, results/interior_mass/ for the building
with interior mass): dynamic_baseline_<data>_report.txt, _summary.json, _starts.csv and
_best_load.npy (hourly load of the best fit), with <data> clean or measured.

Usage:
  python src/dynamic_calibration.py --data clean       # noise-free load, main building
  python src/dynamic_calibration.py --data measured    # measured load, main building
  python src/dynamic_calibration.py --data measured --building interior_mass
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

import steady_operator as so
from model import BuildingParams

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
TRUE5 = dict(R_zw=P.R_zw, R_wo=P.R_wo, R_inf=P.R_inf, C_z=P.C_z, C_w=P.C_w)
EST = ("R_zw", "R_wo", "R_inf")
DATA_FILES = {"main": "sensing_S1.csv", "interior_mass": "interior_mass_sensing_S1.csv"}
OUT_DIRS = {"main": "reference_checks", "interior_mass": "interior_mass"}


class Forward2R2C:
    """2R2C building with the clipped proportional controller. Times in seconds from the first
    hourly sample; inputs given hourly and interpolated linearly (held at the end values
    outside the record, as in model._make_interp)."""

    def __init__(self, T_oa, I_sol, Q_int, p: BuildingParams = P, rtol=1e-8, atol=1e-10,
                 max_step=900.0, method="Radau"):
        self.p = p
        self.T_oa = np.asarray(T_oa, float)
        self.I_sol = np.asarray(I_sol, float)
        self.Q_int = np.asarray(Q_int, float)
        self.n = len(self.T_oa)
        self.rtol, self.atol, self.max_step, self.method = rtol, atol, max_step, method
        # hourly drive terms that do not depend on the parameters
        self.zone_in = p.alpha_win * p.A_eff_win * self.I_sol + self.Q_int
        self.wall_sol = (1.0 - p.alpha_win) * p.A_eff_win * self.I_sol
        self.T_sa = self.T_oa + p.alpha_sa * self.I_sol

    def _interp(self, a, t):
        x = t / 3600.0
        if x <= 0.0:
            return a[0]
        if x >= self.n - 1:
            return a[-1]
        i = int(x)
        w = x - i
        return a[i] + w * (a[i + 1] - a[i])

    def simulate(self, th: dict, Tz0: float, Tw0: float, hours: int | None = None, rtol=None):
        """States at the hourly samples 0..hours-1. th holds R_zw, R_wo, R_inf, C_z, C_w and
        optionally R_wo_extra (an added series resistance, for the retrofit test)."""
        p = self.p
        hours = self.n if hours is None else hours
        R_zw, R_inf, C_z, C_w = th["R_zw"], th["R_inf"], th["C_z"], th["C_w"]
        R_wo = th["R_wo"] + th.get("R_wo_extra", 0.0)
        K, Tsp, Qmax = p.K_T, p.T_z_sp, p.Q_max
        a_zw, a_inf, a_wo = 1.0 / R_zw, 1.0 / R_inf, 1.0 / R_wo
        zi, Toa, Tsa, ws = self.zone_in, self.T_oa, self.T_sa, self.wall_sol
        ip = self._interp

        def rhs(t, x):
            Tz, Tw = x
            q = K * (Tz - Tsp)
            q = 0.0 if q < 0.0 else (Qmax if q > Qmax else q)
            dTz = ((Tw - Tz) * a_zw + (ip(Toa, t) - Tz) * a_inf + ip(zi, t) - q) / C_z
            dTw = ((Tz - Tw) * a_zw + (ip(Tsa, t) - Tw) * a_wo + ip(ws, t)) / C_w
            return np.array([dTz, dTw])

        def jac(t, x):
            q = K * (x[0] - Tsp)
            act = K if 0.0 < q < Qmax else 0.0
            return np.array([[(-a_zw - a_inf - act) / C_z, a_zw / C_z],
                             [a_zw / C_w, (-a_zw - a_wo) / C_w]])

        t_eval = np.arange(hours) * 3600.0
        sol = solve_ivp(rhs, (0.0, t_eval[-1]), [Tz0, Tw0], method=self.method, t_eval=t_eval,
                        rtol=self.rtol if rtol is None else rtol, atol=self.atol,
                        max_step=self.max_step, jac=jac if self.method in ("Radau", "BDF", "LSODA") else None)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[0], sol.y[1]

    def load(self, th, Tz0, Tw0, hours=None, rtol=None):
        Tz, Tw = self.simulate(th, Tz0, Tw0, hours, rtol)
        return np.clip(self.p.K_T * (Tz - self.p.T_z_sp), 0.0, self.p.Q_max), Tz, Tw


# ── fit problem ──────────────────────────────────────────────────────────────

class FitProblem:
    """One fit of the three resistances (log scale) and T_w(0) on a training record.
    est_Tz0: also estimate T_z(0) (measured data)."""

    LOG_BOUNDS = dict(R_zw=(0.1, 5.0), R_wo=(0.1, 5.0), R_inf=(0.1, 5.0))
    TW0_BOUNDS = (0.0, 60.0)
    TZ0_HALF_WIDTH = 5.0

    def __init__(self, fwd: Forward2R2C, y, n_train: int, est_Tz0=False):
        self.fwd = fwd
        self.y = np.asarray(y, float)[:n_train]
        self.n_train = n_train
        self.obs = np.isfinite(self.y)
        self.mu = float(self.y[self.obs].mean())
        self.scale = self.mu * np.sqrt(self.obs.sum())
        self.est = EST
        self.est_Tz0 = est_Tz0
        self.fixed = dict(TRUE5)
        y0 = self.y[0] if np.isfinite(self.y[0]) else self.y[self.obs][0]
        self.Tz0_reading = P.T_z_sp + y0 / P.K_T
        lo = [np.log(self.LOG_BOUNDS[k][0] * TRUE5[k]) for k in self.est] + [self.TW0_BOUNDS[0]]
        hi = [np.log(self.LOG_BOUNDS[k][1] * TRUE5[k]) for k in self.est] + [self.TW0_BOUNDS[1]]
        if est_Tz0:
            lo.append(self.Tz0_reading - self.TZ0_HALF_WIDTH)
            hi.append(self.Tz0_reading + self.TZ0_HALF_WIDTH)
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.nfev = 0

    def unpack(self, x):
        th = dict(self.fixed)
        for k, v in zip(self.est, x[:len(self.est)]):
            th[k] = float(np.exp(v))
        Tw0 = float(x[len(self.est)])
        Tz0 = float(x[len(self.est) + 1]) if self.est_Tz0 else self.Tz0_reading
        return th, Tz0, Tw0

    def pack(self, th, Tw0, Tz0=None):
        x = [np.log(th[k]) for k in self.est] + [Tw0]
        if self.est_Tz0:
            x.append(self.Tz0_reading if Tz0 is None else Tz0)
        return np.array(x, float)

    def resid(self, x):
        self.nfev += 1
        th, Tz0, Tw0 = self.unpack(x)
        q, _, _ = self.fwd.load(th, Tz0, Tw0, hours=self.n_train)
        return (q[self.obs] - self.y[self.obs]) / self.scale

    def cost(self, x):
        r = self.resid(x)
        return float(r @ r)          # = MSE/mean(y)^2

    def starts(self, factors=(0.3, 2.55)):
        T_oa0 = float(self.fwd.T_oa[0])
        out = []
        for f in itertools.product(factors, repeat=len(self.est)):
            for Tw0 in (P.T_z_sp, T_oa0):
                th = dict(self.fixed)
                for k, fk in zip(self.est, f):
                    th[k] = fk * TRUE5[k]
                out.append((f, Tw0, self.pack(th, Tw0)))
        return out


def fd_step_scan(prob: FitProblem, points, steps=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)):
    """Forward-difference Jacobians at fixed points for a range of relative steps (scipy's
    rel_step convention: h = step * max(1, |x|)). For each parameter (column) and each pair of
    neighbouring steps, the largest relative change of that column over the points."""
    from scipy.optimize._numdiff import approx_derivative
    J = {}
    for s in steps:
        J[s] = [approx_derivative(prob.resid, x0, method="2-point", rel_step=s,
                                  bounds=(prob.lo, prob.hi)) for x0 in points]
    ncol = J[steps[0]][0].shape[1]
    change = {}
    for a, b in zip(steps[:-1], steps[1:]):
        change[(a, b)] = [max(float(np.linalg.norm(Ja[:, j] - Jb[:, j]) / np.linalg.norm(Jb[:, j]))
                              for Ja, Jb in zip(J[a], J[b])) for j in range(ncol)]
    return J, change


def pick_steps(change: dict) -> np.ndarray:
    """Per parameter, the step in the flattest part of the scan: of the neighbouring pair with
    the smallest relative change of that parameter's Jacobian column, the larger step (less
    exposed to integration noise)."""
    pairs = list(change)
    ncol = len(change[pairs[0]])
    out = []
    for j in range(ncol):
        a, b = min(pairs, key=lambda k: change[k][j])
        out.append(a)
    return np.array(out)


def fit_one(prob: FitProblem, x0, diff_step, max_nfev=300, tol=1e-10):
    prob.nfev = 0
    s = least_squares(prob.resid, x0, bounds=(prob.lo, prob.hi), method="trf",
                      diff_step=diff_step, ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
    th, Tz0, Tw0 = prob.unpack(s.x)
    return dict(x=s.x.tolist(), cost=float(2 * s.cost), status=int(s.status), message=s.message,
                nfev=int(s.nfev), njev=int(s.njev) if s.njev is not None else None,
                n_resid_calls=prob.nfev, th=th, Tz0=Tz0, Tw0=Tw0,
                active_mask=s.active_mask.tolist())


# ── driver ───────────────────────────────────────────────────────────────────

def load_data(building):
    df = pd.read_csv(ROOT / "data" / DATA_FILES[building], parse_dates=["timestamp"])
    n_train = int((df["split"] == "train").sum())
    f32 = lambda c: df[c].to_numpy(np.float32).astype(float)     # as the trained variants see them
    return df, n_train, f32("T_oa_C"), f32("I_sol_Wm2"), f32("Q_int_W")


def build(args):
    df, n_train, T_oa, I_sol, Q_int = load_data(args["building"])
    fwd = Forward2R2C(T_oa, I_sol, Q_int)
    y = df["Q_cw_W"].to_numpy(float) if args["data"] == "clean" else df["Q_cw_meas_W"].to_numpy(float)
    prob = FitProblem(fwd, y, n_train, est_Tz0=(args["data"] != "clean"))
    return df, n_train, fwd, prob


def _worker(job):
    _, _, _, prob = build(job["args"])
    res = fit_one(prob, np.array(job["x0"]), np.array(job["diff_step"]), max_nfev=job["max_nfev"])
    res["start"] = job["start"]
    return res


def evaluate(df, n_train, fwd, th, Tz0, Tw0, data):
    q, Tz, Tw = fwd.load(th, Tz0, Tw0)
    yq = df["Q_cw_W"].to_numpy(float) if data == "clean" else df["Q_cw_meas_W"].to_numpy(float)
    clean = df["Q_cw_W"].to_numpy(float)

    def cv(p, y):
        m = np.isfinite(y)
        return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)) / y[m].mean() * 100)

    th_T, th_I = so.theta(th["R_zw"], th["R_wo"], th["R_inf"])
    R_s = th["R_zw"] + th["R_wo"]
    return dict(train_cv=cv(q[:n_train], yq[:n_train]), test_cv=cv(q[n_train:], yq[n_train:]),
                testclean_cv=cv(q[n_train:], clean[n_train:]),
                dev_theta_T=(th_T / TV["theta_T"] - 1) * 100, dev_theta_I=(th_I / TV["theta_I"] - 1) * 100,
                R_zw_x=th["R_zw"] / P.R_zw, R_wo_x=th["R_wo"] / P.R_wo, R_inf_x=th["R_inf"] / P.R_inf,
                R_s_x=R_s / TV["R_s"], err_R_s=abs(R_s / TV["R_s"] - 1) * 100,
                err_R_inf=abs(th["R_inf"] / P.R_inf - 1) * 100,
                C_z_x=th["C_z"] / P.C_z, C_w_x=th["C_w"] / P.C_w), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["clean", "measured"], required=True)
    ap.add_argument("--building", choices=list(DATA_FILES), default="main")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-nfev", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.outdir) if a.outdir else ROOT / "results" / OUT_DIRS[a.building]
    out.mkdir(parents=True, exist_ok=True)
    label = f"dynamic_baseline_{a.data}"
    args_dict = dict(building=a.building, data=a.data)
    df, n_train, fwd, prob = build(args_dict)
    L = [f"Dynamic baseline, {a.building} building, {a.data} data ({DATA_FILES[a.building]})",
         f"estimated: {prob.est}" + (" + T_w(0) + T_z(0)" if prob.est_Tz0 else " + T_w(0); T_z(0) from the first reading")
         + "; C_z and C_w at their true values", ""]
    summary = dict(label=label, building=a.building, data=a.data, estimated=list(prob.est))

    # 1. forward-model check
    Tz0_gen = P.T_z_sp + 0.5
    Tw0_gen = 0.5 * (P.T_z_sp + float(fwd.T_oa[0]))
    if a.building == "main":
        clean = df["Q_cw_W"].to_numpy(float)
        chk = {}
        for rt in (1e-6, 1e-8, 1e-10):
            q, _, _ = fwd.load(TRUE5, Tz0_gen, Tw0_gen, rtol=rt)
            chk[rt] = float(np.sqrt(np.mean((q - clean) ** 2)) / clean.mean() * 100)
        q8, _, _ = fwd.load(TRUE5, Tz0_gen, Tw0_gen, rtol=1e-8)
        q10, _, _ = fwd.load(TRUE5, Tz0_gen, Tw0_gen, rtol=1e-10)
        d810 = float(np.max(np.abs(q8 - q10)))
        L.append(f"1. forward model at truth against the clean load: CV-RMSE {chk[1e-8]:.4f} % (rtol 1e-8, "
                 f"working), {chk[1e-10]:.4f} % (1e-10), {chk[1e-6]:.4f} % (1e-6); requirement < 0.1 %. "
                 f"Largest load difference between rtol 1e-8 and 1e-10: {d810:.3f} W")
        summary["truth_check_cv"] = {str(k): v for k, v in chk.items()}
        summary["max_abs_diff_rtol8_vs_10_W"] = d810
        if chk[1e-8] >= 0.1:
            L.append("STOP: forward model does not reproduce the generator")
            (out / f"{label}_report.txt").write_text("\n".join(L) + "\n")
            print("\n".join(L))
            raise SystemExit(1)
    else:
        L.append("1. forward-model check skipped: the generator of this building has an interior-mass node")

    # reference: objective at the truth (never used as a start)
    x_true = prob.pack(TRUE5, Tw0_gen)
    cost_true = prob.cost(x_true)
    summary["cost_at_truth"] = cost_true
    L.append(f"   objective at the truth (generator's initial wall temperature; reference only): {cost_true:.6e}")

    # 2. finite-difference step scan
    starts = prob.starts()
    pts = [starts[0][2], starts[-1][2]]
    _, change = fd_step_scan(prob, pts)
    step = pick_steps(change)
    names = list(prob.est) + ["T_w0"] + (["T_z0"] if prob.est_Tz0 else [])
    L.append("2. finite-difference step scan at the starts "
             f"{starts[0][0]}/T_w0={starts[0][1]:.2f} and {starts[-1][0]}/T_w0={starts[-1][1]:.2f}; "
             f"largest relative change of each Jacobian column ({', '.join(names)}):")
    for k, v in change.items():
        L.append(f"     {k[0]:.0e} -> {k[1]:.0e}: " + "  ".join(f"{x:.2e}" for x in v))
    L.append("   steps used: " + ", ".join(f"{n} {s:.0e}" for n, s in zip(names, step)))
    summary["fd_scan"] = {f"{k[0]:.0e}->{k[1]:.0e}": v for k, v in change.items()}
    summary["diff_step"] = dict(zip(names, step.tolist()))

    # 3. all starts (the first alone, the others in parallel processes)
    jobs = [dict(args=args_dict, x0=x0.tolist(), start=dict(factors=list(f), Tw0=Tw0),
                 diff_step=step.tolist(), max_nfev=a.max_nfev) for f, Tw0, x0 in starts]
    first = _worker(jobs[0])
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs) - 1)) as pool:
        rest = pool.map(_worker, jobs[1:])
    results = [first] + rest
    L.append(f"3. {len(results)} starts")

    rows, best = [], None
    for r in results:
        ev, q = evaluate(df, n_train, fwd, r["th"], r["Tz0"], r["Tw0"], a.data)
        row = dict(start_factors=str(r["start"]["factors"]), start_Tw0=r["start"]["Tw0"],
                   cost=r["cost"], cost_over_truth=r["cost"] / cost_true, status=r["status"],
                   message=r["message"], nfev=r["nfev"], njev=r["njev"],
                   model_runs=r["n_resid_calls"], Tw0=r["Tw0"], Tz0=r["Tz0"], **ev)
        rows.append(row)
        if best is None or r["cost"] < best[0]["cost"]:
            best = (r, ev, q)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / f"{label}_starts.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["start_factors", "start_Tw0", "cost", "cost_over_truth", "status", "nfev", "model_runs",
            "R_zw_x", "R_wo_x", "R_inf_x", "R_s_x", "dev_theta_T", "dev_theta_I",
            "train_cv", "test_cv", "testclean_cv", "Tw0", "Tz0"]
    L += ["", "4. All starts", tab[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"), ""]
    r, ev, q = best
    costs = tab["cost"].to_numpy()
    n_best = int(np.sum(costs <= costs.min() * (1 + 1e-6)))
    L += [f"Best start {r['start']}: cost {r['cost']:.6e} ({r['cost'] / cost_true:.4f} x the cost at the truth); "
          f"{n_best} of {len(costs)} starts within 1e-6 relative of it",
          "  " + ", ".join(f"{k} {v:.4g}" for k, v in ev.items())]
    summary.update(best_start=r["start"], best_cost=r["cost"], n_starts_at_best=n_best,
                   best=ev, best_th=r["th"], best_Tz0=r["Tz0"], best_Tw0=r["Tw0"],
                   statuses=sorted(set(tab["status"].tolist())))
    np.save(out / f"{label}_best_load.npy", q)
    text = "\n".join(L)
    (out / f"{label}_report.txt").write_text(text + "\n")
    (out / f"{label}_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
