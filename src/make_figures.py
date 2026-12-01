"""
make_figures.py: Figures 2 to 8 of the paper, from the files in data/ and results/. Every plotted
value is read from a data or results file. Figure 1 is a drawing (figures/Figure1.drawio).

Figures (PNG at 600 dpi and PDF, in figures/)
  fig2_synthetic_data          outdoor temperature, solar irradiance and cooling load over a
                               representative two-week window
  fig3_prediction_accuracy     test CV-RMSE by variant and noise level, S1 (seed means); V5 capped
  fig4_prediction_residuals    residuals of V4, V4F, V3 (S1, base noise, seed 0): first 5 test days
                               and full-test distributions
  fig5_coefficient_recovery    (a) mean coefficient error (mean of |theta_T| and |theta_I|
                               deviations) by noise level; (b) signed theta_T and theta_I deviations
                               at base noise
  fig6_accuracy_vs_recovery    test CV-RMSE against the mean coefficient error, error bars = SD over
                               seeds, V5 marked off scale
  fig7_sensing                 V4: (a) test CV-RMSE and (b) mean coefficient error by sensing
                               configuration and noise level
  fig8_retrofit                (a) four days of the hottest test week, true load and V4 before and
                               after the retrofit; (b) meter error against the error of the predicted
                               saving for every physics-based variant, V4's range over equally good
                               resistance sets, and the dynamic baseline on noise-free and measured
                               data. V1 (black box) cannot represent the retrofit and is not plotted.

Usage:  python src/make_figures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import BuildingParams

P = BuildingParams()
ROOT = Path(__file__).resolve().parents[1]

# ---- design ------------------------------------------------------------------------------
# Figure 2: representative two-week window, as an offset in days from the first timestamp
WINDOW_START_DAY = 28
WINDOW_DAYS = 14
VARIANTS_ALL = ["V1", "V2", "V3", "V4", "V4F", "V5"]
VARIANTS_RC = ["V3", "V4", "V4F", "V5"]
RUN = {"V1": "V1_blackbox", "V2": "V2_soft_physics", "V3": "V3_hard_arch", "V4": "V4_neural_forcing",
       "V4F": "V4F_fixed_Qint", "V5": "V5_wrong_constraints"}
SHORT = {v: k for k, v in RUN.items()}
LABELS = {"V1": "V1 Black-box", "V2": "V2 Oracle-param ref", "V3": "V3 Hard arch.", "V4": "V4 Neural forcing",
          "V4F": r"V4F Known $Q_{int}$", "V5": "V5 Wrong constraints"}
COLORS = {"V1": "#67437F", "V2": "#DF9B3D", "V3": "#D6504F", "V4": "#296AAD", "V4F": "#32A671", "V5": "#BEBEBE"}
HATCHES = ["", "///", "xx"]
ALPHAS = [0.95, 0.72, 0.52]
NOISE_LABELS = ["base", "+5% noise", "+10% noise"]
NOISES = [0, 5, 10]
SENSING = ["S1", "S2", "S3"]
PRED_VARIANTS = ["V4", "V4F", "V3"]
PRED_LINESTYLE = {"V4": "-", "V4F": "--", "V3": "-."}
PRED_ZORDER = {"V4": 6, "V4F": 5, "V3": 4}
PRED_LW = 1.15
PRED_WINDOW_DAYS = 5
PRED_SEED = 0
PRED_FIGW = 7.4
PRED_LEFT, PRED_RIGHT = 0.088, 0.985
DYN_STYLE = {"clean": dict(marker="D", color="#555555", label="Dynamic baseline, clean data"),
            "base": dict(marker="s", color="#999999", label="Dynamic baseline, base data")}


def apply_style():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "figure.dpi": 160,
        "savefig.dpi": 600, "axes.linewidth": 0.75, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.75,
        "ytick.major.width": 0.75, "ytick.major.size": 3.0, "xtick.major.size": 3.0, "axes.grid": True,
        "grid.color": "#D7D7D7", "grid.linewidth": 0.45, "grid.alpha": 0.55, "grid.linestyle": "-",
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "hatch.linewidth": 0.45, "pdf.fonttype": 42})


def text_color(v, min_contrast=4.0):
    rgb = np.array(matplotlib.colors.to_rgb(COLORS[v]))
    for _ in range(40):
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        if (1.05) / (float(lin @ np.array([0.2126, 0.7152, 0.0722])) + 0.05) >= min_contrast:
            break
        rgb *= 0.93
    return matplotlib.colors.to_hex(rgb)


def variant_legend(variants):
    return [mpatches.Patch(facecolor=COLORS[v], edgecolor="#333333", linewidth=0.5, label=LABELS[v]) for v in variants]


def noise_legend_patches(base_color="#808080"):
    return [mpatches.Patch(facecolor=base_color, edgecolor="#333333", linewidth=0.5, hatch=HATCHES[i],
                           alpha=ALPHAS[i], label=NOISE_LABELS[i]) for i in range(3)]


def zigzag(ax, xpos, width, y):
    zx = np.linspace(xpos - width * 0.42, xpos + width * 0.42, 10)
    zy = y + np.array([0, 1, -1, 1, -1, 1, -1, 1, -1, 0]) * (abs(y) * 0.017 + 0.4)
    ax.plot(zx, zy, color="white", lw=2.5, zorder=5, solid_capstyle="butt")
    ax.plot(zx, zy, color="#333333", lw=0.6, zorder=6, solid_capstyle="butt")


# ---- inputs and output -------------------------------------------------------------------

def load_runs(folder):
    df = pd.read_csv(Path(folder) / "results_summary_seeds.csv")
    df["v"] = df["variant"].map(SHORT).fillna(df["variant"])
    df["coef_err"] = (df["err_theta_T"] + df["err_theta_I"]) / 2.0    # mean of |dev theta_T|, |dev theta_I|
    return df


def cell(df, v, sensing, noise, col):
    s = df[(df["v"] == v) & (df["sensing"] == sensing) & (df["noise_pct"] == noise)][col].dropna()
    return (float(s.mean()), float(s.std()) if len(s) > 1 else 0.0) if len(s) else (np.nan, 0.0)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote {out / name}.png and .pdf")


# ---- figures -----------------------------------------------------------------------------

def _window(dfd):
    """Slice the shared representative two-week window from the forward simulation."""
    ts = pd.DatetimeIndex(dfd["timestamp"])
    t0 = ts[0] + pd.Timedelta(days=WINDOW_START_DAY)
    t1 = t0 + pd.Timedelta(days=WINDOW_DAYS)
    return dfd[(ts >= t0) & (ts < t1)].copy()


def _shade_daytime(axes, wk):
    """Light daytime band (sunrise 06:00 - sunset 18:30) to show the daily timing of T_oa and solar."""
    ts = pd.DatetimeIndex(wk["timestamp"])
    for a in axes:
        for day in pd.date_range(ts[0].normalize(), ts[-1], freq="D"):
            a.axvspan(day + pd.Timedelta(hours=6), day + pd.Timedelta(hours=18.5),
                      color="#F1C40F", alpha=0.05, lw=0)


def fig2_synthetic_data(dfd, out):
    """Figure 2: the synthetic benchmark data.

    Three panels on a shared time axis over a representative two-week window:
      (a) outdoor dry-bulb temperature T_oa, with the cooling setpoint reference line;
      (b) global horizontal solar irradiance I_sol (peaks at solar noon);
      (c) chilled-water cooling load Q_cw (tracks temperature and solar).
    """
    wk = _window(dfd)
    ts = pd.DatetimeIndex(wk["timestamp"])
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 5.8), sharex=True, constrained_layout=True)

    ax[0].plot(ts, wk["T_oa_C"], color="#C0392B", lw=1.1)
    ax[0].axhline(P.T_z_sp, color="#2E9E6B", ls="--", lw=0.8, label=f"setpoint {P.T_z_sp:.0f} °C")
    ax[0].set_ylabel("T$_{oa}$ [°C]"); ax[0].legend(fontsize=7.5, loc="upper right")

    ax[1].plot(ts, wk["I_sol_Wm2"], color="#E67E22", lw=1.1)
    ax[1].set_ylabel("I$_{sol}$ [W/m²]")

    ax[2].plot(ts, wk["Q_cw_W"] / 1e3, color="#2B6CB0", lw=1.1)
    ax[2].set_ylabel("Q$_{cw}$ [kW]"); ax[2].set_xlabel("Time")

    _shade_daytime(ax, wk)
    fig.suptitle("Synthetic benchmark: outdoor temperature, solar irradiance, and cooling load "
                 "over a representative two-week window", fontsize=9.5, y=1.02)
    fig.autofmt_xdate(rotation=20)
    save(fig, out, "fig2_synthetic_data")


def fig3_prediction_accuracy(df, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    x = np.arange(len(VARIANTS_ALL))
    width, cap = 0.22, 50
    for i, n in enumerate(NOISES):
        vals = [cell(df, v, "S1", n, "test_cv_rmse")[0] for v in VARIANTS_ALL]
        ax.bar(x + (i - 1) * width, [min(v, cap) for v in vals], width, color=[COLORS[v] for v in VARIANTS_ALL],
               edgecolor="#333333", linewidth=0.45, hatch=HATCHES[i], alpha=ALPHAS[i], zorder=3)
    v5 = VARIANTS_ALL.index("V5")
    for i, n in enumerate(NOISES):
        xpos = x[v5] + (i - 1) * width
        actual = cell(df, "V5", "S1", n, "test_cv_rmse")[0]
        ax.text(xpos, cap + 1.2, f"{actual:.0f}%", ha="center", va="bottom", fontsize=6.8, color="#333333")
        zigzag(ax, xpos, width, cap - 2.0)
    ax.set_ylabel("Test CV-RMSE [%]")
    ax.set_ylim(0, 57)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels(["0", "10", "20", "30", "40", r"$\geq$50"])
    ax.set_xticks(x)
    ax.set_xticklabels(VARIANTS_ALL, fontsize=9)
    ax.set_xlabel("Model variant")
    ax.text(0.995, 0.97, "V5 bars capped at 50%; actual values shown above", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color="#666666")
    leg1 = ax.legend(handles=noise_legend_patches(), loc="upper left", frameon=True, edgecolor="#BBBBBB", framealpha=0.95)
    ax.add_artist(leg1)
    ax.legend(handles=variant_legend(VARIANTS_ALL), loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
              frameon=True, edgecolor="#BBBBBB", framealpha=0.95)
    save(fig, out, "fig3_prediction_accuracy")


def load_predictions(main_dir):
    runs = json.loads((Path(main_dir) / "results_all.json").read_text())
    s1 = pd.read_csv(ROOT / "data" / "sensing_S1.csv", parse_dates=["timestamp"])
    test = s1[s1["split"] == "test"].reset_index(drop=True)
    ts = pd.DatetimeIndex(test["timestamp"])
    win = np.asarray((ts >= ts[0]) & (ts < ts[0] + pd.Timedelta(days=PRED_WINDOW_DAYS)))
    meas_kW = test["Q_cw_meas_W"].to_numpy() / 1e3
    pred, resid, cv_full = {}, {}, {}
    for v in PRED_VARIANTS:
        rec = next(r for r in runs if r["variant"] == RUN[v] and r["sensing"] == "S1"
                   and r["noise_level"] == 0.0 and r["seed"] == PRED_SEED and r.get("data", "main") == "main")
        p = np.asarray(rec["q_cw_pred"], float) / 1e3
        if len(p) != len(test):
            raise SystemExit(f"{v}: {len(p)} predictions for {len(test)} test hours")
        pred[v], resid[v] = p, p - meas_kW
        ok = np.isfinite(meas_kW)
        cv_full[v] = float(np.sqrt(np.mean((p[ok] - meas_kW[ok]) ** 2)) / meas_kW[ok].mean() * 100)
        if abs(cv_full[v] - rec["metrics_test"]["cv_rmse"]) > 1e-6:
            raise SystemExit(f"{v}: recomputed CV-RMSE {cv_full[v]} differs from stored {rec['metrics_test']['cv_rmse']}")
    return dict(ts=ts, win=win, meas_kW=meas_kW, pred=pred, resid=resid, cv_full=cv_full)


def fig4_prediction_residuals(D, out):
    ts, win = D["ts"], D["win"]
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(PRED_FIGW, 5.3), gridspec_kw=dict(height_ratios=[2.05, 1.0]))
    fig.subplots_adjust(left=PRED_LEFT, right=PRED_RIGHT, top=0.945, bottom=0.115, hspace=0.42)
    ax_a.axhline(0.0, color="#8C8C8C", lw=0.8, zorder=2)
    for v in PRED_VARIANTS:
        ax_a.plot(ts[win], D["resid"][v][win], color=COLORS[v], lw=PRED_LW, ls=PRED_LINESTYLE[v],
                  zorder=PRED_ZORDER[v], solid_joinstyle="round", dash_capstyle="round", label=LABELS[v])
    rmax = max(np.nanmax(np.abs(D["resid"][v][win])) for v in PRED_VARIANTS)
    ax_a.set_ylim(-1.08 * rmax, 1.08 * rmax)
    ax_a.set_xlim(ts[win][0], ts[win][-1])
    ax_a.xaxis.set_major_locator(mdates.DayLocator())
    ax_a.xaxis.set_minor_locator(mdates.HourLocator(byhour=[12]))
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_a.set_ylabel("Residual, predicted − measured [kW]")
    ax_a.set_xlabel("Time")
    ax_a.set_title("(a) Prediction residuals over the selected test interval", loc="left", fontsize=9.5)
    ax_a.legend(fontsize=7.5, loc="upper right", ncol=3, frameon=True, edgecolor="#BBBBBB", framealpha=0.95,
                handlelength=2.4, columnspacing=1.2)
    ax_b.axvline(0.0, color="#8C8C8C", lw=0.8, zorder=2)
    data = [D["resid"][v][np.isfinite(D["resid"][v])] for v in PRED_VARIANTS]
    pos = [3, 2, 1]
    bp = ax_b.boxplot(data, positions=pos, vert=False, widths=0.55, whis=1.5, patch_artist=True, showfliers=True, zorder=3)
    for i, v in enumerate(PRED_VARIANTS):
        edge = text_color(v)
        bp["boxes"][i].set(facecolor=COLORS[v], alpha=0.35, edgecolor=edge, linewidth=0.9, linestyle=PRED_LINESTYLE[v])
        bp["medians"][i].set(color=edge, linewidth=1.5)
        for w in bp["whiskers"][2 * i:2 * i + 2]:
            w.set(color=edge, linewidth=0.9)
        for c in bp["caps"][2 * i:2 * i + 2]:
            c.set(color=edge, linewidth=0.9)
        bp["fliers"][i].set(marker=".", markersize=2.4, markerfacecolor=COLORS[v], markeredgecolor="none", alpha=0.35)
    ax_b.set_yticks(pos)
    ax_b.set_yticklabels(PRED_VARIANTS)
    ax_b.set_ylim(0.4, 3.6)
    ax_b.set_xlabel("Residual, predicted − measured [kW]")
    ax_b.set_title("(b) Full-test residual distributions", loc="left", fontsize=9.5)
    n_full = int(np.isfinite(D["resid"][PRED_VARIANTS[0]]).sum())
    fig.text(0.5, 0.012, f"all {n_full} finite hourly residuals of the held-out test period; "
             f"box = median and IQR, whiskers = 1.5×IQR, faint points beyond", ha="center", va="bottom",
             fontsize=6.8, color="#666666")
    save(fig, out, "fig4_prediction_residuals")


def fig5_coefficient_recovery(df, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8), constrained_layout=True)
    x = np.arange(len(VARIANTS_RC))
    width, cap1 = 0.22, 150
    for i, n in enumerate(NOISES):
        vals = [cell(df, v, "S1", n, "coef_err")[0] for v in VARIANTS_RC]
        ax1.bar(x + (i - 1) * width, [min(v, cap1) for v in vals], width, color=[COLORS[v] for v in VARIANTS_RC],
                edgecolor="#333333", linewidth=0.45, hatch=HATCHES[i], alpha=ALPHAS[i], zorder=3)
        for j, v in enumerate(vals):
            if v > cap1:
                xpos = x[j] + (i - 1) * width
                zigzag(ax1, xpos, width, cap1 - 4)
                ax1.text(xpos, cap1 + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#333333",
                         rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(VARIANTS_RC)
    ax1.set_xlabel("Model variant")
    ax1.set_ylabel("Mean coefficient error [%]")
    ax1.set_ylim(0, cap1 * 1.15)
    ax1.set_title(r"(a) Mean coefficient error (mean of $|\Delta\theta_T|$, $|\Delta\theta_I|$)", loc="left", fontsize=9.5)
    ax1.legend(handles=noise_legend_patches(), loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
               frameon=True, edgecolor="#BBBBBB", framealpha=0.95)
    params = [("dev_theta_T", r"$\theta_T$ (total heat loss)"), ("dev_theta_I", r"$\theta_I$ (solar)")]
    xp = np.arange(len(params))
    w = 0.18
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(VARIANTS_RC))
    cap2 = 150
    for j, v in enumerate(VARIANTS_RC):
        for k, (col, _) in enumerate(params):
            m, sd = cell(df, v, "S1", 0, col)
            h = float(np.clip(m, -cap2, cap2))
            ax2.bar(xp[k] + offsets[j], h, w, color=COLORS[v], alpha=0.9, edgecolor="#333333", linewidth=0.45, zorder=3)
            if abs(m) > cap2:
                zigzag(ax2, xp[k] + offsets[j], w, h - np.sign(h) * 4)
                ax2.text(xp[k] + offsets[j], h + np.sign(h) * 3, f"{m:+.0f}%", ha="center",
                         va="bottom" if h > 0 else "top", fontsize=6.6, color="#333333")
            else:
                ax2.errorbar(xp[k] + offsets[j], m, yerr=sd, color="#333333", lw=0.7, capsize=1.8, zorder=4)
    ax2.axhline(0, color="#555555", lw=0.7)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[1] for p in params], fontsize=9.5)
    ax2.set_ylabel("Deviation from truth [%]")
    ax2.set_ylim(-cap2 * 0.75, cap2 * 1.15)
    ax2.set_title("(b) Signed deviation of each coefficient (base case)", loc="left", fontsize=9.5)
    ax2.legend(handles=variant_legend(VARIANTS_RC), loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
               frameon=True, edgecolor="#BBBBBB", framealpha=0.95, fontsize=7.5)
    save(fig, out, "fig5_coefficient_recovery")


def fig6_accuracy_vs_recovery(df, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.2), constrained_layout=True)
    xmax, ymax = 45.0, 80.0
    for v in VARIANTS_RC:
        cv, cv_sd = cell(df, v, "S1", 0, "test_cv_rmse")
        ce, ce_sd = cell(df, v, "S1", 0, "coef_err")
        if v == "V5" or cv > xmax or ce > ymax:
            xp, yp = min(cv, xmax), min(ce, ymax)
            ax.scatter(xp, yp, s=210, color=COLORS[v], edgecolor="#222222", linewidth=0.8, zorder=5, clip_on=False)
            ax.annotate("V5", (xp, yp), xytext=(-12, -26), textcoords="offset points", fontsize=8.5,
                        fontweight="bold", color=text_color(v))
            ax.annotate(f"V5 off scale (plotted at the corner):\nCV-RMSE {cv:.0f}% (SD {cv_sd:.2f}),\n"
                        f"coefficient error {ce:.0f}% (SD {ce_sd:.2f})",
                        xy=(xp - 0.9, yp - 1.6), xytext=(xmax * 0.42, ymax * 0.70), fontsize=7.3, color="#555555",
                        arrowprops=dict(arrowstyle="->", lw=0.7, color="#777777"))
            continue
        ax.errorbar(cv, ce, xerr=cv_sd, yerr=ce_sd, fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2.5, zorder=4)
        ax.scatter(cv, ce, s=210, color=COLORS[v], edgecolor="#222222", linewidth=0.8, zorder=5)
        ax.annotate(v, (cv, ce), xytext=(10, 8), textcoords="offset points", fontsize=8.5, fontweight="bold",
                    color=text_color(v))
    ax.text(0.02, 0.03, "Lower-left is ideal:\nlow prediction error + low coefficient error", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, color="#777777")
    ax.set_xlabel("Test CV-RMSE [%]  (lower = better prediction)")
    ax.set_ylabel(r"Mean coefficient error [%] (mean of $|\Delta\theta_T|$, $|\Delta\theta_I|$)")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.legend(handles=variant_legend(VARIANTS_RC), loc="upper left", ncol=1, frameon=True, edgecolor="#BBBBBB",
              framealpha=0.95, fontsize=7.5)
    ax.text(0.99, 0.01, "S1, base noise; error bars: SD over 5 seeds\n(hidden by the marker where the SD is small)",
            transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6.8, color="#777777")
    save(fig, out, "fig6_accuracy_vs_recovery")


def fig7_sensing(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), constrained_layout=False)
    fig.subplots_adjust(top=0.80, wspace=0.35)
    labels = [r"$Q_{cw}$ only", r"$Q_{cw}$ + sparse $T_z$", r"$Q_{cw}$ + full $T_z$"]
    for ax, col, ylab, title in [(axes[0], "test_cv_rmse", "Test CV-RMSE [%]", "(a) V4: prediction"),
                                 (axes[1], "coef_err", "Mean coefficient error [%]", "(b) V4: coefficient recovery")]:
        x = np.arange(len(SENSING))
        width = 0.22
        top = 0
        for i, n in enumerate(NOISES):
            vals = [cell(df, "V4", s, n, col) for s in SENSING]
            m = [a for a, _ in vals]
            ax.bar(x + (i - 1) * width, m, width, color=COLORS["V4"], edgecolor="#333333", linewidth=0.45,
                   hatch=HATCHES[i], alpha=ALPHAS[i], zorder=3)
            ax.errorbar(x + (i - 1) * width, m, yerr=[b for _, b in vals], fmt="none", ecolor="#333333",
                        elinewidth=0.6, capsize=1.5, zorder=4)
            top = max(top, max(a + b for a, b in vals))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(0, top * 1.15)
        ax.legend(handles=noise_legend_patches(COLORS["V4"]), loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3,
                  frameon=True, edgecolor="#BBBBBB", framealpha=0.95)
    save(fig, out, "fig7_sensing")


def fig8_retrofit(retro, hw, out):
    title_a = "(a) Hourly cooling load over four days of the hottest test week, before and after the retrofit"
    fig = plt.figure(figsize=(7.4, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.45)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ts = pd.to_datetime(hw["timestamp"])
    ax_a.plot(ts, hw["true_before_kW"], color="#222222", lw=1.1, label="true load, before")
    ax_a.plot(ts, hw["true_after_kW"], color="#222222", lw=1.0, ls="--", label="true load, after retrofit")
    ax_a.plot(ts, hw["V4_before_kW"], color=COLORS["V4"], lw=1.1, label="V4, before")
    ax_a.plot(ts, hw["V4_after_kW"], color=COLORS["V4"], lw=1.0, ls="--", label="V4, after retrofit")
    ax_a.set_xlim(ts.iloc[0], ts.iloc[-1])
    ax_a.xaxis.set_major_locator(mdates.DayLocator())
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_a.set_ylabel(r"Q$_{cw}$ [kW]")
    ax_a.set_title(title_a, loc="left", fontsize=9.5)
    ax_a.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=True,
                edgecolor="#BBBBBB", framealpha=0.95)
    xmax = 45.0
    r = retro[retro["variant"].isin([RUN[v] for v in ["V2", "V3", "V4", "V4F", "V5"]])].copy()
    r["v"] = r["variant"].map(SHORT)
    for v in ["V2", "V3", "V4", "V4F", "V5"]:
        s = r[r["v"] == v]
        x, xsd = s["test_cv_meter"].mean(), s["test_cv_meter"].std()
        y, ysd = s["err_mean_pct"].mean(), s["err_mean_pct"].std()
        off = x > xmax
        xp = min(x, xmax)
        if v == "V4" and s["fam_err_min_pct"].notna().any():
            # range over all equally good resistance sets of the five runs
            fam = s[["fam_err_min_pct", "fam_err_max_pct"]].to_numpy(float)
            lo, hi = float(np.nanmin(fam)), float(np.nanmax(fam))
            xr = xp + 1.3                                   # beside the marker, so the whole range is visible
            ax_b.plot([xr, xr], [lo, hi], color=COLORS["V4"], lw=1.6, zorder=3,
                      label="V4, range over equally good resistance sets")
            for yy in (lo, hi):
                ax_b.plot([xr - 0.35, xr + 0.35], [yy, yy], color=COLORS["V4"], lw=1.6, zorder=3)
        if not off:
            ax_b.errorbar(xp, y, xerr=xsd, yerr=ysd, fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2.5, zorder=4)
        ax_b.scatter(xp, y, s=150, color=COLORS[v], edgecolor="#222222", linewidth=0.8, zorder=5, clip_on=False)
        if off:
            ax_b.annotate(f"V5 off scale (plotted at the edge):\nCV-RMSE {x:.0f}%, saving error {y:+.0f}%",
                          xy=(xp - 0.9, y - 1), xytext=(xmax * 0.66, -45), fontsize=7.3, color="#555555",
                          arrowprops=dict(arrowstyle="->", lw=0.7, color="#777777"))
            ax_b.annotate("V5", (xp, y), xytext=(-6, 13), textcoords="offset points", fontsize=8.5,
                          fontweight="bold", color=text_color(v))
        else:
            ax_b.annotate(v, (xp, y), xytext=(-26, 9) if v == "V4" else (8, 6), textcoords="offset points",
                          fontsize=8.5, fontweight="bold", color=text_color(v))
    dyn = retro[retro["variant"] == "dynamic_baseline"].sort_values("config", ascending=False)  # measured, then clean
    for _, e in dyn.iterrows():
        kind = "clean" if e["config"].endswith("clean") else "base"
        st = DYN_STYLE[kind]
        ax_b.scatter(e["test_cv_meter"], e["err_mean_pct"], s=90, marker=st["marker"], color=st["color"],
                     edgecolor="#222222", linewidth=0.8, zorder=6, label=st["label"])
    ax_b.axhline(0, color="#555555", lw=0.8)
    ax_b.set_xlim(0, xmax)
    yall = np.concatenate([r["err_mean_pct"].to_numpy(), dyn["err_mean_pct"].to_numpy(),
                           r["fam_err_min_pct"].dropna().to_numpy(), r["fam_err_max_pct"].dropna().to_numpy()])
    ax_b.set_ylim(min(-100, np.nanmin(yall) * 1.1), max(60, np.nanmax(yall) * 1.25))
    ax_b.set_xlabel("Test CV-RMSE against the meter [%]")
    ax_b.set_ylabel("Error of the predicted saving [%]")
    ax_b.set_title("(b) Meter error against the error of the predicted mean saving", loc="left", fontsize=9.5)
    ax_b.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True,
                edgecolor="#BBBBBB", framealpha=0.95)
    ax_b.text(0.30, 0.97, "S1, base noise; trained variants: mean ± SD over 5 seeds.\n"
              "V1 (black box) has no building values and cannot represent the retrofit.",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=6.8, color="#666666")
    save(fig, out, "fig8_retrofit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--outdir", default=str(ROOT / "figures"))
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    fig2_synthetic_data(pd.read_csv(ROOT / "data" / "synthetic_dataset.csv", parse_dates=["timestamp"]), out)
    df = load_runs(R)
    fig3_prediction_accuracy(df, out)
    fig4_prediction_residuals(load_predictions(R), out)
    fig5_coefficient_recovery(df, out)
    fig6_accuracy_vs_recovery(df, out)
    fig7_sensing(df, out)
    fig8_retrofit(pd.read_csv(R / "retrofit" / "retrofit_runs.csv"),
                  pd.read_csv(R / "retrofit" / "retrofit_hot_week.csv"), out)


if __name__ == "__main__":
    main()
