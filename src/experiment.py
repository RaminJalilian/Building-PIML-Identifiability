"""
experiment.py: train the calibration variants and write the run records.

Experiments (option --experiment):
  main                the main grid: V1, V2, V3, V4, V4F, V5 x sensing S1, S2, S3 x added noise
                      0, 5, 10 % x seeds 0 to 4 (270 runs), written to results/
  starting_values     V4 from starting values 0.3, 0.7, 1.5, 2.55 and 4 times truth for all
                      three resistances (prior weight 0.005), and with prior weights 0, 5e-4,
                      5e-3 and 5e-2 (start 2.55 times truth); S1, seeds 0 to 4
  temperature_weight  V4 on S3 with the weight of the zone-temperature term times 0.1 and 10;
                      seeds 0 to 4 (times 1 is the main grid)
  v5_bounds           V5 with the upper bound on R_inf at 5, 0.9, 0.8, 0.5, 0.2 and 0.1 times
                      truth; S1, seeds 0 to 4
  interior_mass       V4 (seeds 0 to 4) and V4F (seed 0) on the building with interior mass
                      (data/interior_mass_sensing_S1.csv, written by simulate_interior_mass.py)
All runs use base data and, unless stated, S1 and 0 % added noise. The added noise is drawn
on top of the base measurement errors, from a generator seeded by the noise level and the
run seed. Each run seeds its own random generators, so the order of runs does not matter.

Outputs (results/ for main, results/<experiment>/ otherwise):
  results_all.json            every run: metrics, fitted parameters, test and training
                              predictions, learned internal gains, loss curve, loss terms and
                              gradient norms, settings
  results_summary_seeds.csv   one row per run
  results_aggregated.csv      mean, standard deviation and count per variant, sensing and noise
  results_summary.csv         main grid only: the seed-0 rows of results_summary_seeds.csv

Usage:
  python src/experiment.py                                  # main grid
  python src/experiment.py --experiment starting_values     # one additional experiment
  python src/experiment.py --experiment all                 # main grid and all others
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import steady_operator as so
import variants as V
from model import BuildingParams

P = BuildingParams()
TV = so.true_values()
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]


# ── experiments ──────────────────────────────────────────────────────────────

def blk(config, variants, seeds=SEEDS, cfg=None, sensing=("S1",), noise=(0.0,), data="main"):
    return dict(config=config, variants=list(variants), sensing=list(sensing), noise=list(noise),
                seeds=list(seeds), cfg=cfg or {}, data=data)


def experiments() -> dict:
    E = {}
    E["main"] = [blk("main", ["V1", "V2", "V3", "V4", "V4F", "V5"], sensing=("S1", "S2", "S3"),
                     noise=(0.0, 0.05, 0.10))]
    sv = []
    for s in [0.3, 0.7, 1.5, 2.55, 4.0]:
        sv.append(blk(f"V4_start{s:g}", ["V4"], cfg={"r_start": {"R_zw": s, "R_wo": s, "R_inf": s},
                                                      "w_prior": 0.005}))
    for w in [0.0, 5e-4, 5e-3, 5e-2]:
        sv.append(blk(f"V4_prior{w:g}", ["V4"], cfg={"r_start": {"R_zw": 2.55, "R_wo": 2.55, "R_inf": 2.55},
                                                      "w_prior": w}))
    E["starting_values"] = sv
    E["temperature_weight"] = [blk(f"V4_S3_tzscale{t:g}", ["V4"], cfg={"tz_scale": t}, sensing=("S3",))
                               for t in [0.1, 10.0]]
    E["v5_bounds"] = [blk(f"V5_bound_{lvl:g}x", ["V5"], cfg={"v5_level": lvl})
                      for lvl in [5.0, 0.9, 0.8, 0.5, 0.2, 0.1]]
    E["interior_mass"] = [blk("interior_mass_V4", ["V4"], data="interior_mass"),
                          blk("interior_mass_V4F", ["V4F"], seeds=[0], data="interior_mass")]
    return E


# ── data ─────────────────────────────────────────────────────────────────────

def inject_noise(df: pd.DataFrame, noise_level: float, seed: int = 0) -> pd.DataFrame:
    """Added noise = noise_level x true load, on top of the base measurement errors."""
    if noise_level == 0.0:
        return df.copy()
    rng    = np.random.default_rng(seed)
    df     = df.copy()
    Q_true = df["Q_cw_W"].to_numpy()
    extra  = rng.normal(0, noise_level * Q_true, len(df))
    valid  = df["Q_cw_meas_W"].notna()
    df.loc[valid, "Q_cw_meas_W"] = df.loc[valid, "Q_cw_meas_W"] + extra[valid]
    return df


def sensing_file(data: str, sensing: str) -> Path:
    if data == "main":
        return DATA_DIR / f"sensing_{sensing}.csv"
    if data == "interior_mass" and sensing == "S1":
        return DATA_DIR / "interior_mass_sensing_S1.csv"
    raise ValueError(f"no sensing view {sensing} for data '{data}'")


# ── records ──────────────────────────────────────────────────────────────────

def theta_metrics(rec: dict) -> dict:
    """The run's two identifiable coefficients and their errors against the true ones."""
    if not rec or "R_zw" not in rec:
        return {}
    th_T, th_I = so.theta(rec["R_zw"], rec["R_wo"], rec["R_inf"])
    out = dict(theta_T=th_T, theta_I=th_I,
               dev_theta_T=(th_T / TV["theta_T"] - 1.0) * 100.0,
               dev_theta_I=(th_I / TV["theta_I"] - 1.0) * 100.0)
    out["err_theta_T"] = abs(out["dev_theta_T"])
    out["err_theta_I"] = abs(out["dev_theta_I"])
    R_s = rec["R_zw"] + rec["R_wo"]
    out["rec_R_s"] = R_s
    out["err_R_s"] = abs(R_s / TV["R_s"] - 1.0) * 100.0
    out["err_G_s"] = abs(TV["R_s"] / R_s - 1.0) * 100.0
    out["err_G_inf"] = abs(P.R_inf / rec["R_inf"] - 1.0) * 100.0
    out["phi"] = rec["R_wo"] / R_s
    return out


def _r(v, nd=6):
    return v if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def result_row(r, seed: int, config: str, data: str) -> dict:
    row = dict(config=config, data=data, variant=r.variant, sensing=r.sensing,
               noise_pct=round(r.noise_level * 100), seed=seed, epochs=r.epochs_trained)
    for k, v in r.metrics_test.items():
        row[f"test_{k}"] = _r(v)
    for k, v in r.metrics_train.items():
        row[f"train_{k}"] = _r(v)
    for k, v in (r.metrics_test_clean or {}).items():
        row[f"testclean_{k}"] = _r(v)
    for k, v in (r.metrics_train_clean or {}).items():
        row[f"trainclean_{k}"] = _r(v)
    for k, v in r.param_errors.items():
        row[k] = _r(v, 4)
    for k, v in r.recovered_rc.items():
        row[f"rec_{k}"] = v
    row.update(theta_metrics(r.recovered_rc))
    for k, v in (r.diag or {}).items():
        row[k] = v
    row["L_final_best"] = float(min(r.train_losses)) if r.train_losses else np.nan
    row["cfg_json"] = json.dumps(r.cfg, sort_keys=True, default=str)
    return row


def result_dict(r, seed: int, config: str, data: str) -> dict:
    arr = lambda a: None if a is None else np.asarray(a, dtype=float).tolist()
    return dict(config=config, data=data, variant=r.variant, sensing=r.sensing, seed=seed,
                noise_level=r.noise_level, metrics_train=r.metrics_train,
                metrics_test=r.metrics_test, metrics_train_clean=r.metrics_train_clean,
                metrics_test_clean=r.metrics_test_clean, param_errors=r.param_errors,
                recovered_rc=r.recovered_rc, epochs_trained=r.epochs_trained,
                train_losses=r.train_losses, diag=r.diag, cfg=r.cfg,
                q_int_pred=arr(r.q_int_pred), q_cw_pred=arr(r.q_cw_pred),
                q_int_pred_train=arr(r.q_int_pred_train), q_cw_pred_train=arr(r.q_cw_pred_train))


AGG_METRICS = ["test_cv_rmse", "train_cv_rmse", "testclean_cv_rmse", "trainclean_cv_rmse",
               "test_nmbe", "err_theta_T", "err_theta_I", "dev_theta_T", "dev_theta_I",
               "err_R_s", "err_G_s", "err_R_inf", "err_G_inf", "err_R_zw", "err_R_wo",
               "phi", "n_off_train", "n_off_test", "n_off_tz_obs", "epochs"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in AGG_METRICS if c in df.columns]
    g = df.groupby(["config", "data", "variant", "sensing", "noise_pct"], sort=False)
    agg = g[cols].agg(["mean", "std", "count"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    return agg


# ── driver ────────────────────────────────────────────────────────────────────

def expand(block: dict):
    for seed in block["seeds"]:
        for s in block["sensing"]:
            for noise in block["noise"]:
                for v in block["variants"]:
                    yield seed, s, float(noise), v


def run_blocks(blocks, outdir: Path, main_grid: bool) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    total = sum(len(list(expand(b))) for b in blocks)
    print(f"{total} runs in {len(blocks)} block(s); device {V.DEVICE}", flush=True)
    rows, dicts, k, t0 = [], [], 0, time.time()
    for b in blocks:
        data = b["data"]
        cfg = V.make_cfg(b["cfg"])
        dfs = {s: pd.read_csv(sensing_file(data, s), parse_dates=["timestamp"]) for s in b["sensing"]}
        print(f"\n== block '{b['config']}' (data={data}) cfg={json.dumps(cfg, default=str)}", flush=True)
        for seed, s, noise, v in expand(b):
            base = dfs[s]
            tr = base[base["split"] == "train"].reset_index(drop=True)
            te = base[base["split"] == "test"].reset_index(drop=True)
            tr = inject_noise(tr, noise, seed=int(noise * 100) + 1000 * seed)
            te = inject_noise(te, noise, seed=int(noise * 100) + 1000 * seed + 1)
            k += 1
            print(f"[{k}/{total}] {b['config']}:", end=" ")
            r = V.run_variant(v, tr, te, noise, s, seed=seed, cfg=cfg)
            rows.append(result_row(r, seed, b["config"], data))
            dicts.append(result_dict(r, seed, b["config"], data))
    print(f"\nAll {total} runs done in {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "results_summary_seeds.csv", index=False)
    aggregate(df).to_csv(outdir / "results_aggregated.csv", index=False)
    if main_grid:
        df[df["seed"] == df["seed"].min()].to_csv(outdir / "results_summary.csv", index=False)
    with open(outdir / "results_all.json", "w") as f:
        json.dump(dicts, f)
    return df


def main():
    E = experiments()
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="main", choices=list(E) + ["all"])
    ap.add_argument("--outdir", default=None, help="output folder (default results/ or results/<experiment>/)")
    a = ap.parse_args()
    names = list(E) if a.experiment == "all" else [a.experiment]
    for name in names:
        out = Path(a.outdir) if a.outdir and len(names) == 1 else \
            (RESULTS_DIR if name == "main" else RESULTS_DIR / name)
        print(f"\n######## experiment '{name}' -> {out}", flush=True)
        run_blocks(E[name], out, main_grid=(name == "main"))


if __name__ == "__main__":
    main()
