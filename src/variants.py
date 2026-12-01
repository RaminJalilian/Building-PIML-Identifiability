"""
The six calibration variants of the benchmark.

Each variant is a function that takes the training and test parts of one sensing view
(from simulate.py), trains on the training part and returns its predictions and fitted
parameters in a VariantResult.

Variants
--------
V1  Black-box network
    A network maps weather and calendar features to the cooling load Q_cw. No physics.

V2  Oracle-parameter reference
    A network learns the internal gains Q_int(t); Q_cw follows from the quasi-static
    operator with the resistances fixed at their true values. The only extra loss term is
    a smoothness penalty on Q_int. It shows the accuracy reachable when the physical
    parameters are known; it is not a calibration method.

V3  Hard architectural constraint
    The three resistances are trained inside bounds; Q_int is a fixed sinusoidal schedule
    that differs from the true one.

V4  Neural forcing with correct bounds
    The three resistances are trained inside bounds of 0.1 to 5 times truth, and a network
    learns Q_int(t). V4 also uses the zone-temperature term when temperature readings exist
    (sensing S2 and S3).

V4F Known forcing
    As V4, with Q_int fixed at its true schedule. Only the three resistances are trained.

V5  Wrong constraints
    As V4 without the prior and the temperature term, with a wrong bound on the
    infiltration resistance R_inf: 0.1 to 0.2 times truth by default (see V5_LEVELS).

All trained variants use the quasi-static operator with the wall solar term, the same
network architecture, Adam with a cosine learning-rate schedule over 600 epochs, and early
stopping on the training loss (patience 80 epochs).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model import BuildingParams

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ── Ground-truth parameter values (for recovery error computation) ────────────
GT = BuildingParams()
GT_RC = {
    "C_z":   GT.C_z,
    "C_w":   GT.C_w,
    "R_zw":  GT.R_zw,
    "R_wo":  GT.R_wo,
    "R_inf": GT.R_inf,
}

# ── Fixed physics constants ───────────────────────────────────────────────────
ALPHA_WIN  = GT.alpha_win
ALPHA_SA   = GT.alpha_sa
T_SP       = GT.T_z_sp
K_T_FIXED  = GT.K_T        # used in quasi-static model
A_EFF_WIN  = GT.A_eff_win

# ── Training hyperparameters ──────────────────────────────────────────────────
N_EPOCHS  = 600
LR_START  = 2e-3
LR_MIN    = 1e-5
PATIENCE  = 80
GRAD_CLIP = 1.0

# ── Run settings ──────────────────────────────────────────────────────────────
# A run takes its settings from run_variant(..., cfg=...); keys not listed here are refused.
RUN_DEFAULTS = dict(
    tz_scale=1.0,       # multiplier on the weight of the zone-temperature term (V4)
    v5_level=0.2,       # V5: upper bound on R_inf as a multiple of truth (see V5_LEVELS)
    r_start=None,       # starting resistances as multiples of truth, e.g. {"R_inf": 0.3};
                        # a resistance not listed starts at the midpoint of its bounds
    w_prior=0.005,      # weight of the resistance prior in V4 and V4F
)

# Measurement model of simulate.add_measurement_layer, used only for the weight of the
# zone-temperature term
SIGMA_CW_ABS_W = 2000.0
SIGMA_CW_REL   = 0.03
SIGMA_TZ_C     = 0.3

# Variants that use the zone-temperature term
TZ_VARIANTS = ("V4",)


def make_cfg(cfg: Optional[dict] = None) -> dict:
    out = dict(RUN_DEFAULTS)
    for k, v in (cfg or {}).items():
        if k not in RUN_DEFAULTS:
            raise KeyError(f"unknown run setting '{k}'")
        out[k] = v
    return out


# ============================================================================
# Shared utilities
# ============================================================================

def metrics(pred: np.ndarray, meas: np.ndarray) -> dict:
    """CV-RMSE, NMBE, R², MAE (kW) on finite pairs."""
    mask = np.isfinite(pred) & np.isfinite(meas)
    if mask.sum() < 2:
        return dict(cv_rmse=np.nan, nmbe=np.nan, r2=np.nan, mae_kW=np.nan, n=0)
    p, m   = pred[mask], meas[mask]
    resid  = p - m
    mu     = m.mean()
    rmse   = np.sqrt((resid**2).mean())
    ss_res = (resid**2).sum()
    ss_tot = ((m - mu)**2).sum()
    return dict(
        cv_rmse = rmse / max(mu, 1e-8) * 100.0,
        nmbe    = resid.mean() / max(mu, 1e-8) * 100.0,
        r2      = 1.0 - ss_res / max(ss_tot, 1e-8),
        mae_kW  = float(np.abs(resid).mean() / 1e3),
        n       = int(mask.sum()),
    )


def param_recovery_error(recovered: dict) -> dict:
    """Relative error |recovered - truth| / truth for each RC parameter."""
    errors = {}
    for k, gt_val in GT_RC.items():
        rec_val = recovered.get(k, np.nan)
        errors[f"err_{k}"] = abs(rec_val - gt_val) / abs(gt_val) * 100.0
    return errors


def build_features(df: pd.DataFrame,
                   T_oa_min: float, T_oa_range: float) -> torch.Tensor:
    """6 features: sin/cos hour, sin/cos dow, T_oa_norm, I_sol_norm."""
    ts   = pd.DatetimeIndex(df["timestamp"])
    h    = ts.hour.to_numpy(dtype=np.float32)
    dow  = ts.dayofweek.to_numpy(dtype=np.float32)
    T_oa = df["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol = df["I_sol_Wm2"].to_numpy(dtype=np.float32)
    feat = np.stack([
        np.sin(2 * np.pi * h   / 24.0),
        np.cos(2 * np.pi * h   / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        (T_oa  - T_oa_min)  / (T_oa_range  + 1e-8),
        I_sol  / 1000.0,
    ], axis=1)
    return torch.tensor(feat, dtype=torch.float32, device=DEVICE)


def quasi_static_Q_cw(Q_int: torch.Tensor,
                      T_oa: np.ndarray,
                      I_sol: np.ndarray,
                      rc: dict) -> torch.Tensor:
    """Quasi-static cooling load clamp(N, 0), with N from quasi_static_net."""
    return torch.clamp(quasi_static_net(Q_int, T_oa, I_sol, rc), min=0.0)


def quasi_static_net(Q_int: torch.Tensor,
                     T_oa: np.ndarray,
                     I_sol: np.ndarray,
                     rc: dict) -> torch.Tensor:
    """Unclipped net static load N = Q_int + Q_ext with the zone at its setpoint T_sp.

    Q_ext = window solar + infiltration + wall conduction. The wall node is in steady state
    and receives the wall share (1 - alpha_win) of the solar input through its outer
    resistance R_wo. RC values in `rc` may be torch tensors (with gradients) or floats; all
    arithmetic stays in torch so that gradients reach the trained resistances.
    """
    T_oa_t  = torch.tensor(T_oa,  dtype=torch.float32, device=DEVICE)
    I_sol_t = torch.tensor(I_sol, dtype=torch.float32, device=DEVICE)

    def _t(v):
        """Ensure value is a scalar tensor on DEVICE."""
        if isinstance(v, torch.Tensor):
            return v.squeeze()
        return torch.tensor(float(v), dtype=torch.float32, device=DEVICE)

    R_zw    = _t(rc["R_zw"])
    R_wo    = _t(rc["R_wo"])
    R_inf   = _t(rc["R_inf"])
    A_eff   = _t(rc["A_eff_win"])

    T_sa    = T_oa_t + ALPHA_SA * I_sol_t
    inv_zw  = 1.0 / R_zw
    inv_wo  = 1.0 / R_wo
    Q_sol_wall = (1.0 - ALPHA_WIN) * A_eff * I_sol_t
    T_w_qs  = (T_SP * inv_zw + T_sa * inv_wo + Q_sol_wall) / (inv_zw + inv_wo)

    Q_sol   = ALPHA_WIN * A_eff * I_sol_t
    Q_inf   = (T_oa_t - T_SP) / R_inf
    Q_wall  = (T_w_qs - T_SP) / R_zw

    Q_ext   = Q_sol + Q_inf + Q_wall
    return Q_int + Q_ext


# ============================================================================
# Zone-temperature term, starts, diagnostics
# ============================================================================

class TzTerm:
    """Zone-temperature loss term of one run.

    Active only for the variants in TZ_VARIANTS and only when the training data hold
    temperature readings. Which hours count depends only on whether a reading exists. The
    zone temperature is reconstructed from the predicted net load N (Equation 9 of the
    paper): T_sp + N/K_T where N >= 0, else T_sp + N/theta_T. Each squared residual is
    weighted by the inverse measurement variances of the meter and the thermometer:
    (sigma_Q/Q_bar)^2 * (1/N_Q) * sum((r_T/sigma_T)^2), times tz_scale.
    """

    def __init__(self, variant: str, df_train: pd.DataFrame, noise_level: float, cfg: dict):
        self.cfg = cfg
        T_obs = df_train["T_z_obs"].to_numpy(dtype=np.float32) \
            if "T_z_obs" in df_train.columns else None
        has = T_obs is not None and np.isfinite(T_obs).any()
        self.active = bool(has and variant in TZ_VARIANTS)
        self.n_obs = int(np.isfinite(T_obs).sum()) if has else 0
        self.w2 = float("nan")
        self.sigma_Q = float("nan")
        if not self.active:
            return
        self.T_obs = torch.tensor(np.nan_to_num(T_obs, nan=T_SP),
                                  dtype=torch.float32, device=DEVICE)
        self.mask = torch.tensor(np.isfinite(T_obs), device=DEVICE)
        # representative random meter noise at this run's noise level, from the meter
        # noise model evaluated on the measured training loads (never the true loads)
        q = df_train["Q_cw_meas_W"].dropna().to_numpy(dtype=np.float64)
        var = SIGMA_CW_ABS_W**2 + (SIGMA_CW_REL * q)**2 + (noise_level * q)**2
        self.sigma_Q = float(np.sqrt(var.mean()))
        q_bar, n_q = float(q.mean()), int(len(q))
        self.w2 = (self.sigma_Q / q_bar)**2 / n_q / SIGMA_TZ_C**2 * float(cfg["tz_scale"])

    def predict(self, Q_int, N_hat, rc):
        th_T = 1.0 / (rc["R_zw"] + rc["R_wo"]) + 1.0 / rc["R_inf"]
        T_on = T_SP + N_hat / K_T_FIXED
        T_off = T_SP + N_hat / th_T
        return torch.where(N_hat >= 0, T_on, T_off)

    def loss(self, Q_int, N_hat, rc):
        T_pred = self.predict(Q_int, N_hat, rc)
        r = T_pred[self.mask] - self.T_obs[self.mask]
        return self.w2 * torch.sum(r**2)

    def info(self) -> dict:
        return dict(tz_active=self.active, tz_n_obs=self.n_obs,
                    tz_w2_per_K2=self.w2, sigma_Q_W=self.sigma_Q)


def raw_init(name: str, lo: float, hi: float, cfg: dict) -> torch.Tensor:
    """Unconstrained start of one sigmoid-bounded resistance. Default: bound midpoint."""
    starts = cfg.get("r_start") or {}
    if name not in starts:
        return torch.zeros(1, device=DEVICE)
    m = float(starts[name]) * GT_RC[name]
    u = (m - lo) / (hi - lo)
    if not 0.0 < u < 1.0:
        raise ValueError(f"start {starts[name]}x for {name} lies outside ({lo}, {hi})")
    return torch.full((1,), float(np.log(u / (1.0 - u))), device=DEVICE)


def term_diagnostics(terms: dict, groups: dict) -> dict:
    """Value of each weighted loss term and the norm of its gradient with respect to each
    parameter group, at the restored (best) state. Output only; no parameter changes."""
    out = {}
    for tname, L in terms.items():
        out[f"L_{tname}"] = float(L.detach().item()) if isinstance(L, torch.Tensor) else float(L)
        for gname, params in groups.items():
            norm = 0.0
            if isinstance(L, torch.Tensor) and L.requires_grad and params:
                gs = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
                norm = float(np.sqrt(sum(float((g.detach().cpu().double()**2).sum()) for g in gs if g is not None)))
            out[f"g_{tname}_{gname}"] = norm
    return out


def clip_counts(N_tr: torch.Tensor, N_te: torch.Tensor, tz: "TzTerm") -> dict:
    """Hours the model places on the off (clipped) branch."""
    off_tr = (N_tr < 0)
    out = dict(n_off_train=int(off_tr.sum().item()), n_off_test=int((N_te < 0).sum().item()))
    out["n_off_tz_obs"] = int((off_tr & tz.mask).sum().item()) if tz.active else 0
    return out


def clean_metrics(pred_tr, pred_te, df_train, df_test) -> dict:
    """CV-RMSE etc. against the clean (noise-free) load."""
    return dict(metrics_train_clean=metrics(pred_tr, df_train["Q_cw_W"].to_numpy()),
                metrics_test_clean=metrics(pred_te, df_test["Q_cw_W"].to_numpy()))


def softplus_param(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Map an unconstrained raw value into (lo, hi) with a sigmoid."""
    return lo + (hi - lo) * torch.sigmoid(raw)


# ============================================================================
# Shared MLP (ForcingNet)
# ============================================================================

class ForcingNet(nn.Module):
    """Maps weather/calendar features → Q_int(t) ∈ [0, Q_int_max]."""

    def __init__(self, q_int_max: float, n_features: int = 6, hidden: int = 64):
        super().__init__()
        self.q_int_max = float(q_int_max)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),     nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_int_max * torch.sigmoid(self.net(x)).squeeze(-1)


class BlackBoxNet(nn.Module):
    """Direct Q_cw predictor: features → Q_cw (no physics)."""

    def __init__(self, q_cw_max: float, n_features: int = 6, hidden: int = 64):
        super().__init__()
        self.q_cw_max = float(q_cw_max)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),     nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_cw_max * torch.sigmoid(self.net(x)).squeeze(-1)


# ============================================================================
# Result container
# ============================================================================

@dataclass
class VariantResult:
    variant:        str
    sensing:        str
    noise_level:    float
    metrics_train:  dict
    metrics_test:   dict
    param_errors:   dict          # relative RC recovery errors
    recovered_rc:   dict          # actual recovered values
    train_losses:   list
    train_time_s:   float
    epochs_trained: int
    q_int_pred:     Optional[np.ndarray] = None   # test-period Q_int (if available)
    q_cw_pred:      Optional[np.ndarray] = None   # test-period Q_cw prediction
    metrics_train_clean: Optional[dict] = None    # against the clean load
    metrics_test_clean:  Optional[dict] = None
    diag:           Optional[dict] = None         # loss terms, gradient norms, off-branch hours
    q_int_pred_train: Optional[np.ndarray] = None # training-period Q_int (if available)
    q_cw_pred_train:  Optional[np.ndarray] = None # training-period Q_cw prediction
    cfg:            Optional[dict] = None         # run settings


# ============================================================================
# Training loop (shared)
# ============================================================================

def _train_loop(model: nn.Module,
                loss_fn,
                n_epochs: int = N_EPOCHS,
                lr: float = LR_START,
                patience: int = PATIENCE) -> tuple[list, float, int]:
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs, eta_min=LR_MIN
    )
    best_loss  = np.inf
    best_state = None
    patience_ct = 0
    losses = []
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()

        lv = loss.item()
        losses.append(lv)

        if lv < best_loss:
            best_loss   = lv
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return losses, time.time() - t0, len(losses)


# ============================================================================
# V1: Black-box NN
# ============================================================================

def run_V1(df_train: pd.DataFrame,
           df_test:  pd.DataFrame,
           noise_level: float,
           sensing: str,
           cfg: Optional[dict] = None) -> VariantResult:
    """Pure black-box MLP: features → Q_cw.  No physics."""
    cfg = make_cfg(cfg)
    q_cw_max = float(df_train["Q_cw_meas_W"].dropna().max()) * 1.1

    T_oa_min   = float(df_train["T_oa_C"].min())
    T_oa_range = float(df_train["T_oa_C"].max() - df_train["T_oa_C"].min())

    feats_tr = build_features(df_train, T_oa_min, T_oa_range)
    feats_te = build_features(df_test,  T_oa_min, T_oa_range)

    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    model = BlackBoxNet(q_cw_max=q_cw_max).to(DEVICE)

    def loss_fn(m):
        pred = m(feats_tr)
        return torch.mean((pred[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)

    losses, t_train, epochs = _train_loop(model, loss_fn)

    model.eval()
    with torch.no_grad():
        q_cw_pred_tr = model(feats_tr).cpu().numpy()
        q_cw_pred_te = model(feats_te).cpu().numpy()

    diag = term_diagnostics({"data": loss_fn(model)}, {"net": list(model.parameters())})

    return VariantResult(
        variant="V1_blackbox",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(q_cw_pred_tr, df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(q_cw_pred_te, df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = {f"err_{k}": np.nan for k in GT_RC},
        recovered_rc   = {},
        train_losses   = losses,
        train_time_s   = t_train,
        epochs_trained = epochs,
        q_int_pred     = None,
        q_cw_pred      = q_cw_pred_te,
        **clean_metrics(q_cw_pred_tr, q_cw_pred_te, df_train, df_test),
        diag           = diag,
        q_cw_pred_train = q_cw_pred_tr,
        cfg            = cfg,
    )


# ============================================================================
# V2: Oracle-parameter reference
# ============================================================================

def run_V2(df_train: pd.DataFrame,
           df_test:  pd.DataFrame,
           noise_level: float,
           sensing: str,
           cfg: Optional[dict] = None) -> VariantResult:
    """Oracle-parameter reference: NN predicts Q_int; Q_cw via the quasi-static operator
    with the resistances FIXED AT TRUTH. The only extra loss term is a Q_int smoothness
    penalty."""
    cfg = make_cfg(cfg)
    q_int_max  = 80_000.0
    T_oa_min   = float(df_train["T_oa_C"].min())
    T_oa_range = float(df_train["T_oa_C"].max() - df_train["T_oa_C"].min())

    feats_tr = build_features(df_train, T_oa_min, T_oa_range)
    feats_te = build_features(df_test,  T_oa_min, T_oa_range)

    T_oa_tr  = df_train["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_tr = df_train["I_sol_Wm2"].to_numpy(dtype=np.float32)
    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    # RC parameters FIXED AT TRUTH (oracle-parameter reference; not RC recovery)
    rc_true = {
        "C_z": GT.C_z, "C_w": GT.C_w,
        "R_zw": GT.R_zw, "R_wo": GT.R_wo, "R_inf": GT.R_inf,
        "A_eff_win": GT.A_eff_win,
    }
    tz = TzTerm("V2", df_train, noise_level, cfg)

    model = ForcingNet(q_int_max=q_int_max).to(DEVICE)
    W_PHYS = 0.01   # weight of the smoothness penalty

    def terms(m):
        Q_int = m(feats_tr)
        N = quasi_static_net(Q_int, T_oa_tr, I_sol_tr, rc_true)
        Q_cw_qs = torch.clamp(N, min=0.0)

        L_data = torch.mean((Q_cw_qs[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)

        # smoothness penalty on the learned internal gains
        L_phys = torch.mean(torch.diff(Q_int)**2) / (q_int_max**2 + 1e-8)

        t = {"data": L_data, "smooth": W_PHYS * L_phys}
        if tz.active:
            t["tz"] = tz.loss(Q_int, N, rc_true)
        return t

    def loss_fn(m):
        t = terms(m)
        loss = t["data"] + t["smooth"]
        if "tz" in t:
            loss = loss + t["tz"]
        return loss

    losses, t_train, epochs = _train_loop(model, loss_fn)

    model.eval()
    diag = term_diagnostics(terms(model), {"net": list(model.parameters())})
    with torch.no_grad():
        Q_int_te = model(feats_te)
        T_oa_te  = df_test["T_oa_C"].to_numpy(dtype=np.float32)
        I_sol_te = df_test["I_sol_Wm2"].to_numpy(dtype=np.float32)
        N_te = quasi_static_net(Q_int_te, T_oa_te, I_sol_te, rc_true)
        q_cw_pred_te = torch.clamp(N_te, min=0.0).cpu().numpy()

        Q_int_tr = model(feats_tr)
        N_tr = quasi_static_net(Q_int_tr, T_oa_tr, I_sol_tr, rc_true)
        q_cw_pred_tr = torch.clamp(N_tr, min=0.0).cpu().numpy()
    diag.update(clip_counts(N_tr, N_te, tz))
    diag.update(tz.info())

    return VariantResult(
        variant="V2_soft_physics",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(q_cw_pred_tr, df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(q_cw_pred_te, df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = {f"err_{k}": np.nan for k in GT_RC},
        recovered_rc   = {},
        train_losses   = losses,
        train_time_s   = t_train,
        epochs_trained = epochs,
        q_int_pred     = Q_int_te.cpu().numpy(),
        q_cw_pred      = q_cw_pred_te,
        **clean_metrics(q_cw_pred_tr, q_cw_pred_te, df_train, df_test),
        diag           = diag,
        q_int_pred_train = Q_int_tr.cpu().numpy(),
        q_cw_pred_train  = q_cw_pred_tr,
        cfg            = cfg,
    )


# ============================================================================
# V3: Hard architectural constraint, fixed sinusoidal Q_int
# ============================================================================

def v3_schedule(df: pd.DataFrame) -> np.ndarray:
    """The fixed sinusoidal Q_int of V3 (W), float32 as in training."""
    hod = pd.DatetimeIndex(df["timestamp"]).hour.to_numpy(dtype=np.float32)
    return 25000.0 * (0.5 + 0.5 * np.sin(2 * np.pi * hod / 24.0 - np.pi / 2))


def run_V3(df_train: pd.DataFrame,
           df_test:  pd.DataFrame,
           noise_level: float,
           sensing: str,
           cfg: Optional[dict] = None) -> VariantResult:
    """Bounded resistances with a fixed sinusoidal Q_int and no network.

    Tests whether architectural constraints alone (without a learned forcing)
    are sufficient for RC parameter recovery.
    """
    cfg = make_cfg(cfg)
    T_oa_tr  = df_train["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_tr = df_train["I_sol_Wm2"].to_numpy(dtype=np.float32)
    T_oa_te  = df_test["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_te = df_test["I_sol_Wm2"].to_numpy(dtype=np.float32)

    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    # Fixed sinusoidal Q_int (not the true schedule; no network)
    Q_int_fixed_tr = torch.tensor(v3_schedule(df_train), dtype=torch.float32, device=DEVICE)
    Q_int_fixed_te = torch.tensor(v3_schedule(df_test),  dtype=torch.float32, device=DEVICE)

    # Learnable RC parameters in unconstrained space
    # Bounds: capacitances 0.2x-3.0x truth; resistances 0.1x-5.0x truth
    # (sigmoid-midpoint initialisation therefore starts C at 1.6x and R at 2.55x truth)
    bounds = {
        "C_z":   (GT.C_z  * 0.2, GT.C_z  * 3.0),
        "C_w":   (GT.C_w  * 0.2, GT.C_w  * 3.0),
        "R_zw":  (GT.R_zw * 0.1, GT.R_zw * 5.0),
        "R_wo":  (GT.R_wo * 0.1, GT.R_wo * 5.0),
        "R_inf": (GT.R_inf* 0.1, GT.R_inf* 5.0),
    }
    raw = nn.ParameterDict({
        k: nn.Parameter(raw_init(k, lo, hi, cfg) if k.startswith("R_")
                        else torch.zeros(1, device=DEVICE))
        for k, (lo, hi) in bounds.items()
    })
    tz = TzTerm("V3", df_train, noise_level, cfg)

    def get_rc(raw_params):
        rc = {}
        for k, (lo, hi) in bounds.items():
            rc[k] = softplus_param(raw_params[k], lo, hi).squeeze()
        rc["A_eff_win"] = torch.tensor(A_EFF_WIN, device=DEVICE)
        return rc

    def terms(rc):
        N = quasi_static_net(Q_int_fixed_tr, T_oa_tr, I_sol_tr, rc)
        Q_cw_qs = torch.clamp(N, min=0.0)
        t = {"data": torch.mean((Q_cw_qs[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)}
        if tz.active:
            t["tz"] = tz.loss(Q_int_fixed_tr, N, rc)
        return t

    opt   = torch.optim.Adam(raw.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=LR_MIN)
    best_loss, best_state, patience_ct = np.inf, None, 0
    losses = []
    t0 = time.time()

    for epoch in range(N_EPOCHS):
        raw.train()
        opt.zero_grad()
        rc = get_rc(raw)   # dict of tensors; gradients intact
        t = terms(rc)
        loss = t["data"]
        if "tz" in t:
            loss = loss + t["tz"]
        loss.backward()
        opt.step(); sched.step()
        lv = loss.item(); losses.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.clone() for k, v in raw.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= PATIENCE: break

    if best_state: raw.load_state_dict(best_state)

    diag = term_diagnostics(terms(get_rc(raw)),
                            {"rc": [raw[k] for k in ("R_zw", "R_wo", "R_inf")]})
    with torch.no_grad():
        rc_final = get_rc(raw)
        N_tr = quasi_static_net(Q_int_fixed_tr, T_oa_tr, I_sol_tr, rc_final)
        N_te = quasi_static_net(Q_int_fixed_te, T_oa_te, I_sol_te, rc_final)
        Q_cw_qs_tr = torch.clamp(N_tr, min=0.0)
        Q_cw_qs_te = torch.clamp(N_te, min=0.0)
    diag.update(clip_counts(N_tr, N_te, tz))
    diag.update(tz.info())

    recovered = {k: rc_final[k].item() for k in GT_RC}

    return VariantResult(
        variant="V3_hard_arch",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(Q_cw_qs_tr.cpu().numpy(), df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(Q_cw_qs_te.cpu().numpy(), df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = param_recovery_error(recovered),
        recovered_rc   = recovered,
        train_losses   = losses,
        train_time_s   = time.time() - t0,
        epochs_trained = len(losses),
        q_int_pred     = None,
        q_cw_pred      = Q_cw_qs_te.cpu().numpy(),
        **clean_metrics(Q_cw_qs_tr.cpu().numpy(), Q_cw_qs_te.cpu().numpy(), df_train, df_test),
        diag           = diag,
        q_cw_pred_train = Q_cw_qs_tr.cpu().numpy(),
        cfg            = cfg,
    )


# ============================================================================
# V4: Neural forcing + correct bounds
# ============================================================================

def run_V4(df_train: pd.DataFrame,
           df_test:  pd.DataFrame,
           noise_level: float,
           sensing: str,
           cfg: Optional[dict] = None) -> VariantResult:
    """Learnable resistance parameters + ForcingNet learns Q_int(t).

    The capacitances C_z and C_w are fixed at their true values: they do not enter the
    quasi-static load, so the meter cannot identify them.

    With known internal gains the quasi-static load depends on the three resistances only
    through the two coefficients theta_T = 1/R_s + 1/R_inf and theta_I (Equations 6 and 7 of
    the paper), with R_s = R_zw + R_wo. The individual resistances are therefore not
    identified; their final values depend on the start and the prior.

    Loss: data term + 0.005 x smoothness of Q_int + w_prior x prior (mean squared relative
    deviation of each resistance from the midpoint of its bounds) + the zone-temperature
    term when temperature readings exist.
    """
    cfg = make_cfg(cfg)
    bounds = {
        "R_zw":  (GT.R_zw * 0.1, GT.R_zw * 5.0),
        "R_wo":  (GT.R_wo * 0.1, GT.R_wo * 5.0),
        "R_inf": (GT.R_inf* 0.1, GT.R_inf* 5.0),
    }
    q_int_max  = 80_000.0
    T_oa_min   = float(df_train["T_oa_C"].min())
    T_oa_range = float(df_train["T_oa_C"].max() - df_train["T_oa_C"].min())

    feats_tr = build_features(df_train, T_oa_min, T_oa_range)
    feats_te = build_features(df_test,  T_oa_min, T_oa_range)

    T_oa_tr  = df_train["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_tr = df_train["I_sol_Wm2"].to_numpy(dtype=np.float32)
    T_oa_te  = df_test["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_te = df_test["I_sol_Wm2"].to_numpy(dtype=np.float32)

    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    # Only resistances are learnable; capacitances are fixed at the physics prior
    prior_centers = {k: torch.tensor((lo + hi) / 2.0, dtype=torch.float32, device=DEVICE)
                     for k, (lo, hi) in bounds.items()}

    forcing_net = ForcingNet(q_int_max=q_int_max).to(DEVICE)
    raw_rc = nn.ParameterDict({
        k: nn.Parameter(raw_init(k, lo, hi, cfg)) for k, (lo, hi) in bounds.items()
    })

    all_params = list(forcing_net.parameters()) + list(raw_rc.parameters())
    opt   = torch.optim.Adam(all_params, lr=LR_START)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=LR_MIN)
    best_loss, best_state, patience_ct = np.inf, None, 0
    losses = []
    t0 = time.time()

    # T_z observations (available for S2, S3)
    tz = TzTerm("V4", df_train, noise_level, cfg)
    W_TZ = 1.0 if tz.active else 0.0

    W_PRIOR = float(cfg["w_prior"])

    def get_rc():
        rc_t = {}
        for k, (lo, hi) in bounds.items():
            rc_t[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        # Fixed capacitances, not learnable
        rc_t["C_z"]      = torch.tensor(GT.C_z,      dtype=torch.float32, device=DEVICE)
        rc_t["C_w"]      = torch.tensor(GT.C_w,      dtype=torch.float32, device=DEVICE)
        rc_t["A_eff_win"] = torch.tensor(A_EFF_WIN,  dtype=torch.float32, device=DEVICE)
        return rc_t

    def terms():
        rc_t = get_rc()
        Q_int    = forcing_net(feats_tr)
        N        = quasi_static_net(Q_int, T_oa_tr, I_sol_tr, rc_t)
        Q_cw_qs  = torch.clamp(N, min=0.0)
        L_data   = torch.mean((Q_cw_qs[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)
        L_smooth = torch.mean(torch.diff(Q_int)**2) / (q_int_max**2 + 1e-8)
        L_prior  = sum(((rc_t[k] - prior_centers[k]) / prior_centers[k])**2
                       for k in bounds) / len(bounds)

        if tz.active:
            L_tz = tz.loss(Q_int, N, rc_t)
        else:
            L_tz = torch.tensor(0.0, device=DEVICE)
        return {"data": L_data, "smooth": 0.005 * L_smooth, "prior": W_PRIOR * L_prior,
                "tz": W_TZ * L_tz}

    for epoch in range(N_EPOCHS):
        forcing_net.train()
        opt.zero_grad()

        t = terms()
        loss = t["data"] + t["smooth"] + t["prior"] + t["tz"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP)
        opt.step(); sched.step()

        lv = loss.item(); losses.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_state = {
                "forcing": {k: v.clone() for k, v in forcing_net.state_dict().items()},
                "rc":      {k: v.clone() for k, v in raw_rc.state_dict().items()},
            }
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= PATIENCE: break

    if best_state:
        forcing_net.load_state_dict(best_state["forcing"])
        raw_rc.load_state_dict(best_state["rc"])

    diag = term_diagnostics(terms(), {"net": list(forcing_net.parameters()),
                                      "rc": list(raw_rc.parameters())})
    with torch.no_grad():
        rc_final = {}
        for k, (lo, hi) in bounds.items():
            rc_final[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        rc_final["A_eff_win"] = torch.tensor(A_EFF_WIN, device=DEVICE)
        rc_final["C_z"] = torch.tensor(GT.C_z, device=DEVICE)
        rc_final["C_w"] = torch.tensor(GT.C_w, device=DEVICE)

        Q_int_te   = forcing_net(feats_te)
        N_te       = quasi_static_net(Q_int_te, T_oa_te, I_sol_te, rc_final)
        Q_cw_qs_te = torch.clamp(N_te, min=0.0)
        Q_int_tr_  = forcing_net(feats_tr)
        N_tr       = quasi_static_net(Q_int_tr_, T_oa_tr, I_sol_tr, rc_final)
        Q_cw_qs_tr = torch.clamp(N_tr, min=0.0)
    diag.update(clip_counts(N_tr, N_te, tz))
    diag.update(tz.info())

    # Report recovery for the three learnable resistances
    recovered = {k: rc_final[k].item() for k in ["R_zw", "R_wo", "R_inf"]}
    # Capacitances reported as fixed-at-prior (0% error by construction)
    recovered["C_z"] = GT.C_z
    recovered["C_w"] = GT.C_w

    return VariantResult(
        variant="V4_neural_forcing",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(Q_cw_qs_tr.cpu().numpy(), df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(Q_cw_qs_te.cpu().numpy(), df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = param_recovery_error(recovered),
        recovered_rc   = recovered,
        train_losses   = losses,
        train_time_s   = time.time() - t0,
        epochs_trained = len(losses),
        q_int_pred     = Q_int_te.cpu().numpy(),
        q_cw_pred      = Q_cw_qs_te.cpu().numpy(),
        **clean_metrics(Q_cw_qs_tr.cpu().numpy(), Q_cw_qs_te.cpu().numpy(), df_train, df_test),
        diag           = diag,
        q_int_pred_train = Q_int_tr_.cpu().numpy(),
        q_cw_pred_train  = Q_cw_qs_tr.cpu().numpy(),
        cfg            = cfg,
    )


# ============================================================================
# V5: Neural forcing + mis-specified constraints
# ============================================================================

# Upper bound on R_inf as a multiple of truth. The lower bound is 0.1 times truth, except at
# the level 0.1, where the bounds are 1e-6 K/W to 0.1 times truth. R_inf starts at the
# midpoint of its bounds at every level. The default level is 0.2.
V5_LEVELS = (5.0, 0.9, 0.8, 0.5, 0.2, 0.1)


def run_V5(df_train: pd.DataFrame,
           df_test:  pd.DataFrame,
           noise_level: float,
           sensing: str,
           cfg: Optional[dict] = None) -> VariantResult:
    """As V4 but with a wrong bound on the infiltration resistance R_inf, no prior and no
    temperature term (loss = data term + 0.005 x smoothness of Q_int).

    The bound on R_inf is set by cfg["v5_level"] (V5_LEVELS): by default 0.1 to 0.2 times
    truth, so the infiltration conductance 1/R_inf is at least five times too large. R_zw and
    R_wo keep the bounds of V4 (0.1 to 5 times truth). C_z and C_w have bounds as well but do
    not enter the quasi-static load, so they do not affect training.
    """
    cfg = make_cfg(cfg)
    lvl = float(cfg["v5_level"])
    if lvl not in V5_LEVELS:
        raise ValueError(f"v5_level {cfg['v5_level']!r}: one of {V5_LEVELS}")

    q_int_max  = 80_000.0
    T_oa_min   = float(df_train["T_oa_C"].min())
    T_oa_range = float(df_train["T_oa_C"].max() - df_train["T_oa_C"].min())

    feats_tr = build_features(df_train, T_oa_min, T_oa_range)
    feats_te = build_features(df_test,  T_oa_min, T_oa_range)

    T_oa_tr  = df_train["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_tr = df_train["I_sol_Wm2"].to_numpy(dtype=np.float32)
    T_oa_te  = df_test["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_te = df_test["I_sol_Wm2"].to_numpy(dtype=np.float32)

    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    # ── wrong bounds ──────────────────────────────────────────────────────────
    bounds_wrong = {
        "C_z":   (GT.C_z  * 0.2, GT.C_z  * 0.6),   # true C_z unreachable
        "C_w":   (GT.C_w  * 0.2, GT.C_w  * 3.0),
        "R_zw":  (GT.R_zw * 0.1, GT.R_zw * 5.0),
        "R_wo":  (GT.R_wo * 0.1, GT.R_wo * 5.0),
        "R_inf": (1e-6,           GT.R_inf * 0.1),
    }
    if lvl != 0.1:
        bounds_wrong["R_inf"] = (GT.R_inf * 0.1, GT.R_inf * lvl)

    forcing_net = ForcingNet(q_int_max=q_int_max).to(DEVICE)
    raw_rc = nn.ParameterDict({
        k: nn.Parameter(raw_init(k, lo, hi, cfg) if k.startswith("R_")
                        else torch.zeros(1, device=DEVICE))
        for k, (lo, hi) in bounds_wrong.items()
    })
    tz = TzTerm("V5", df_train, noise_level, cfg)

    all_params = list(forcing_net.parameters()) + list(raw_rc.parameters())
    opt   = torch.optim.Adam(all_params, lr=LR_START)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=LR_MIN)
    best_loss, best_state, patience_ct = np.inf, None, 0
    losses = []
    t0 = time.time()

    def get_rc():
        rc_t = {}
        for k, (lo, hi) in bounds_wrong.items():
            rc_t[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        rc_t["A_eff_win"] = torch.tensor(A_EFF_WIN, device=DEVICE)
        return rc_t

    def terms():
        rc_t = get_rc()
        Q_int    = forcing_net(feats_tr)
        N        = quasi_static_net(Q_int, T_oa_tr, I_sol_tr, rc_t)
        Q_cw_qs  = torch.clamp(N, min=0.0)
        L_data   = torch.mean((Q_cw_qs[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)
        L_smooth = torch.mean(torch.diff(Q_int)**2) / (q_int_max**2 + 1e-8)
        t = {"data": L_data, "smooth": 0.005 * L_smooth}
        if tz.active:
            t["tz"] = tz.loss(Q_int, N, rc_t)
        return t

    for epoch in range(N_EPOCHS):
        forcing_net.train()
        opt.zero_grad()

        t = terms()
        loss     = t["data"] + t["smooth"]
        if "tz" in t:
            loss = loss + t["tz"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP)
        opt.step(); sched.step()

        lv = loss.item(); losses.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_state = {
                "forcing": {k: v.clone() for k, v in forcing_net.state_dict().items()},
                "rc":      {k: v.clone() for k, v in raw_rc.state_dict().items()},
            }
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= PATIENCE: break

    if best_state:
        forcing_net.load_state_dict(best_state["forcing"])
        raw_rc.load_state_dict(best_state["rc"])

    diag = term_diagnostics(terms(), {"net": list(forcing_net.parameters()),
                                      "rc": [raw_rc[k] for k in ("R_zw", "R_wo", "R_inf")]})
    with torch.no_grad():
        rc_final = {}
        for k, (lo, hi) in bounds_wrong.items():
            rc_final[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        rc_final["A_eff_win"] = torch.tensor(A_EFF_WIN, device=DEVICE)

        Q_int_te   = forcing_net(feats_te)
        N_te       = quasi_static_net(Q_int_te, T_oa_te, I_sol_te, rc_final)
        Q_cw_qs_te = torch.clamp(N_te, min=0.0)
        Q_int_tr_  = forcing_net(feats_tr)
        N_tr       = quasi_static_net(Q_int_tr_, T_oa_tr, I_sol_tr, rc_final)
        Q_cw_qs_tr = torch.clamp(N_tr, min=0.0)
    diag.update(clip_counts(N_tr, N_te, tz))
    diag.update(tz.info())

    recovered = {k: rc_final[k].item() for k in GT_RC}

    return VariantResult(
        variant="V5_wrong_constraints",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(Q_cw_qs_tr.cpu().numpy(), df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(Q_cw_qs_te.cpu().numpy(), df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = param_recovery_error(recovered),
        recovered_rc   = recovered,
        train_losses   = losses,
        train_time_s   = time.time() - t0,
        epochs_trained = len(losses),
        q_int_pred     = Q_int_te.cpu().numpy(),
        q_cw_pred      = Q_cw_qs_te.cpu().numpy(),
        **clean_metrics(Q_cw_qs_tr.cpu().numpy(), Q_cw_qs_te.cpu().numpy(), df_train, df_test),
        diag           = diag,
        q_int_pred_train = Q_int_tr_.cpu().numpy(),
        q_cw_pred_train  = Q_cw_qs_tr.cpu().numpy(),
        cfg            = cfg,
    )


# ============================================================================
# V4F: Known forcing
# ============================================================================

def run_V4F(df_train: pd.DataFrame,
            df_test:  pd.DataFrame,
            noise_level: float,
            sensing: str,
            cfg: Optional[dict] = None) -> VariantResult:
    """Resistance estimation with Q_int fixed at the true schedule.

    Answers whether the resistances can be recovered when the internal gains are known. In
    practice Q_int is not known; in the synthetic benchmark the true schedule is available.

    Only the three resistances are trained, with the bounds and prior of V4. The
    capacitances stay fixed because they do not enter the quasi-static load.
    """
    cfg = make_cfg(cfg)
    T_oa_tr  = df_train["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_tr = df_train["I_sol_Wm2"].to_numpy(dtype=np.float32)
    T_oa_te  = df_test["T_oa_C"].to_numpy(dtype=np.float32)
    I_sol_te = df_test["I_sol_Wm2"].to_numpy(dtype=np.float32)

    Q_cw_tr  = torch.tensor(df_train["Q_cw_meas_W"].fillna(0).to_numpy(dtype=np.float32),
                             device=DEVICE)
    mask_tr  = torch.tensor(df_train["Q_cw_meas_W"].notna().to_numpy(), device=DEVICE)
    mu_tr    = Q_cw_tr[mask_tr].mean()

    # Ground-truth Q_int, known because the data are synthetic
    Q_int_tr = torch.tensor(df_train["Q_int_W"].to_numpy(dtype=np.float32), device=DEVICE)
    Q_int_te = torch.tensor(df_test["Q_int_W"].to_numpy(dtype=np.float32),  device=DEVICE)

    # Only resistances learnable (same as V4)
    bounds = {
        "R_zw":  (GT.R_zw * 0.1, GT.R_zw * 5.0),
        "R_wo":  (GT.R_wo * 0.1, GT.R_wo * 5.0),
        "R_inf": (GT.R_inf* 0.1, GT.R_inf* 5.0),
    }
    prior_centers = {k: torch.tensor((lo + hi) / 2.0, dtype=torch.float32, device=DEVICE)
                     for k, (lo, hi) in bounds.items()}

    raw_rc = nn.ParameterDict({
        k: nn.Parameter(raw_init(k, lo, hi, cfg)) for k, (lo, hi) in bounds.items()
    })
    tz = TzTerm("V4F", df_train, noise_level, cfg)

    opt   = torch.optim.Adam(raw_rc.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=LR_MIN)
    best_loss, best_state, patience_ct = np.inf, None, 0
    losses = []
    t0 = time.time()

    W_PRIOR = float(cfg["w_prior"])

    def terms():
        rc_t = {}
        for k, (lo, hi) in bounds.items():
            rc_t[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        rc_t["A_eff_win"] = torch.tensor(A_EFF_WIN, dtype=torch.float32, device=DEVICE)

        N        = quasi_static_net(Q_int_tr, T_oa_tr, I_sol_tr, rc_t)
        Q_cw_qs  = torch.clamp(N, min=0.0)
        L_data   = torch.mean((Q_cw_qs[mask_tr] - Q_cw_tr[mask_tr])**2) / (mu_tr**2 + 1e-8)
        L_prior  = sum(((rc_t[k] - prior_centers[k]) / prior_centers[k])**2
                       for k in bounds) / len(bounds)
        t = {"data": L_data, "prior": W_PRIOR * L_prior}
        if tz.active:
            t["tz"] = tz.loss(Q_int_tr, N, rc_t)
        return t

    for epoch in range(N_EPOCHS):
        raw_rc.train()
        opt.zero_grad()

        t = terms()
        loss = t["data"] + t["prior"]
        if "tz" in t:
            loss = loss + t["tz"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_rc.parameters(), GRAD_CLIP)
        opt.step(); sched.step()

        lv = loss.item(); losses.append(lv)
        if lv < best_loss:
            best_loss  = lv
            best_state = {k: v.clone() for k, v in raw_rc.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= PATIENCE: break

    if best_state:
        raw_rc.load_state_dict(best_state)

    diag = term_diagnostics(terms(), {"rc": list(raw_rc.parameters())})
    with torch.no_grad():
        rc_final = {}
        for k, (lo, hi) in bounds.items():
            rc_final[k] = softplus_param(raw_rc[k], lo, hi).squeeze()
        rc_final["A_eff_win"] = torch.tensor(A_EFF_WIN, device=DEVICE)

        N_tr = quasi_static_net(Q_int_tr, T_oa_tr, I_sol_tr, rc_final)
        N_te = quasi_static_net(Q_int_te, T_oa_te, I_sol_te, rc_final)
        Q_cw_qs_tr = torch.clamp(N_tr, min=0.0)
        Q_cw_qs_te = torch.clamp(N_te, min=0.0)
    diag.update(clip_counts(N_tr, N_te, tz))
    diag.update(tz.info())

    recovered = {k: rc_final[k].item() for k in ["R_zw", "R_wo", "R_inf"]}
    recovered["C_z"] = GT.C_z   # fixed at prior
    recovered["C_w"] = GT.C_w   # fixed at prior

    return VariantResult(
        variant="V4F_fixed_Qint",
        sensing=sensing,
        noise_level=noise_level,
        metrics_train  = metrics(Q_cw_qs_tr.cpu().numpy(), df_train["Q_cw_meas_W"].to_numpy()),
        metrics_test   = metrics(Q_cw_qs_te.cpu().numpy(), df_test["Q_cw_meas_W"].to_numpy()),
        param_errors   = param_recovery_error(recovered),
        recovered_rc   = recovered,
        train_losses   = losses,
        train_time_s   = time.time() - t0,
        epochs_trained = len(losses),
        q_int_pred     = None,
        q_cw_pred      = Q_cw_qs_te.cpu().numpy(),
        **clean_metrics(Q_cw_qs_tr.cpu().numpy(), Q_cw_qs_te.cpu().numpy(), df_train, df_test),
        diag           = diag,
        q_cw_pred_train = Q_cw_qs_tr.cpu().numpy(),
        cfg            = cfg,
    )


# ============================================================================
# Dispatch
# ============================================================================

VARIANT_FNS = {
    "V1":  run_V1,
    "V2":  run_V2,
    "V3":  run_V3,
    "V4":  run_V4,
    "V4F": run_V4F,
    "V5":  run_V5,
}


def run_variant(name: str,
                df_train: pd.DataFrame,
                df_test:  pd.DataFrame,
                noise_level: float,
                sensing: str,
                seed: int = 0,
                cfg: Optional[dict] = None) -> VariantResult:
    """Dispatch to the appropriate variant function.

    `seed` controls PyTorch weight initialization and any numpy randomness
    inside the variant, so repeated calls with different seeds produce
    independent training runs for mean +/- std reporting.

    `cfg` holds the run settings (see RUN_DEFAULTS); without it every variant runs with
    the settings of the paper.
    """
    cfg = make_cfg(cfg)
    if name not in VARIANT_FNS:
        raise ValueError(f"Unknown variant '{name}'. Choose from {list(VARIANT_FNS)}")
    # Seed all RNGs that affect weight init / training stochasticity
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"  Running {name} | sensing={sensing} | noise={noise_level:.0%} | seed={seed} ...",
          flush=True, end=" ")
    result = VARIANT_FNS[name](df_train, df_test, noise_level, sensing, cfg=cfg)
    print(f"CV-RMSE={result.metrics_test['cv_rmse']:.2f}%  "
          f"epochs={result.epochs_trained}  t={result.train_time_s:.1f}s")
    return result
