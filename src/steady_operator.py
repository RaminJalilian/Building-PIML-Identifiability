"""
steady_operator.py: the quasi-static cooling-load operator in float64, for the analysis scripts.

The trained variants use variants.quasi_static_Q_cw (torch, float32); this module gives the same
operator in float64, written through its two identifiable coefficients.

With the zone at its setpoint T_sp and the wall node in steady state, the zone balance gives

    Q = Q_int + alpha_win*A_eff*I_sol + (T_oa - T_sp)/R_inf + Q_wall
    Q_wall = (T_sa - T_sp)/R_s + (1 - alpha_win)*A_eff*I_sol*R_wo/R_s

with R_s = R_zw + R_wo and T_sa = T_oa + alpha_sa*I_sol. Writing G_s = 1/R_s, G_inf = 1/R_inf
and phi = R_wo/R_s, the load is linear in two regressors (Equations 6 and 7 of the paper):

    Q - Q_int - alpha_win*A_eff*I_sol = theta_T*(T_oa - T_sp) + theta_I*I_sol
    theta_T = G_s + G_inf
    theta_I = alpha_sa*G_s + (1 - alpha_win)*A_eff*phi
"""
from __future__ import annotations

import numpy as np

from model import BuildingParams

P = BuildingParams()


def true_values(p: BuildingParams = P) -> dict:
    R_s = p.R_zw + p.R_wo
    G_s, G_inf, phi = 1.0 / R_s, 1.0 / p.R_inf, p.R_wo / R_s
    return dict(R_s=R_s, G_s=G_s, G_inf=G_inf, phi=phi,
                theta_T=G_s + G_inf,
                theta_I=p.alpha_sa * G_s + (1.0 - p.alpha_win) * p.A_eff_win * phi)


def theta(R_zw, R_wo, R_inf, p: BuildingParams = P):
    """(theta_T, theta_I) of a resistance set."""
    R_s = R_zw + R_wo
    G_s = 1.0 / R_s
    th_T = G_s + 1.0 / R_inf
    th_I = p.alpha_sa * G_s
    th_I = th_I + (1.0 - p.alpha_win) * p.A_eff_win * R_wo / R_s
    return th_T, th_I


def q_theta(Q_int, T_oa, I_sol, th_T, th_I, clip: bool = True, p: BuildingParams = P):
    """Cooling load from the two identifiable coefficients."""
    q = Q_int + p.alpha_win * p.A_eff_win * I_sol + th_T * (T_oa - p.T_z_sp) + th_I * I_sol
    return np.maximum(q, 0.0) if clip else q


def q_static(Q_int, T_oa, I_sol, R_zw, R_wo, R_inf, clip: bool = True, p: BuildingParams = P):
    """Cooling load from the resistances, through the theta form."""
    th_T, th_I = theta(R_zw, R_wo, R_inf, p)
    return q_theta(Q_int, T_oa, I_sol, th_T, th_I, clip, p)


def q_nodal(Q_int, T_oa, I_sol, R_zw, R_wo, R_inf, p: BuildingParams = P):
    """Independent check: solve the two steady node balances for (T_w, Q) with the zone at
    T_sp, hour by hour, as a linear system. Unclipped. Used only to verify q_static."""
    T_sp = p.T_z_sp
    T_sa = T_oa + p.alpha_sa * I_sol
    # zone:  (T_w - T_sp)/R_zw + (T_oa - T_sp)/R_inf + a_win*A*I + Q_int - Q = 0
    # wall:  (T_sp - T_w)/R_zw + (T_sa - T_w)/R_wo + (1 - a_win)*A*I        = 0
    A = np.array([[1.0 / R_zw, -1.0],
                  [-(1.0 / R_zw + 1.0 / R_wo), 0.0]])
    rhs = np.column_stack([
        T_sp / R_zw - (T_oa - T_sp) / R_inf - p.alpha_win * p.A_eff_win * I_sol - Q_int,
        -T_sp / R_zw - T_sa / R_wo - (1.0 - p.alpha_win) * p.A_eff_win * I_sol,
    ])
    sol = np.linalg.solve(A, rhs.T).T
    return sol[:, 1]


def family(th_T: float, th_I: float, phi, p: BuildingParams = P) -> dict:
    """Resistance sets that give exactly (th_T, th_I), as a function of phi = R_wo/R_s.
    Entries with G_s <= 0 or G_inf <= 0 are not physical."""
    phi = np.asarray(phi, dtype=float)
    G_s = (th_I - (1.0 - p.alpha_win) * p.A_eff_win * phi) / p.alpha_sa
    G_inf = th_T - G_s
    with np.errstate(divide="ignore", invalid="ignore"):
        R_s = 1.0 / G_s
        R_inf = 1.0 / G_inf
    return dict(phi=phi, G_s=G_s, G_inf=G_inf, R_s=R_s, R_inf=R_inf,
                R_zw=(1.0 - phi) * R_s, R_wo=phi * R_s,
                physical=(G_s > 0) & (G_inf > 0) & (phi > 0) & (phi < 1))
