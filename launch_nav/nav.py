"""Loosely coupled GNSS/INS navigation with an error-state EKF (2D).

Nominal state (propagated by the INS mechanisation at 100 Hz)
    p = [x, h], v = [vx, vh], theta, b_a = [b_ax, b_az], b_g

Error state (10): dx = [dp(2), dv(2), dtheta, db_a(2), db_g, db_p(2)]
(dx = true - nominal). b_p is the slowly varying GNSS position error,
modelled as first-order Gauss-Markov so the filter does not "average
it away" and stay overconfident.

Error dynamics (continuous):
    dp'     = dv
    dv'     = dR/dtheta (f_m - b_a) dtheta - R db_a + dg/dh dh e_h - R n_a
    dtheta' = -db_g - n_g
    db_a'   = w_ba,  db_g' = w_bg            (random walks)
    db_p'   = -db_p / tau + w_bp             (Gauss-Markov)

GNSS position + velocity fixes (10 Hz) are fused with a linear update
z = [p_gnss - (p + b_p), v_gnss - v].  After each update the error
estimate is injected into the nominal state and reset to zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sensors import GnssSpec, ImuSpec, Measurements, rot
from .trajectory import R_EARTH, gravity

N_STATE = 10
IP, IV, ITH, IBA, IBG, IBP = slice(0, 2), slice(2, 4), 4, slice(5, 7), 7, slice(8, 10)


@dataclass(frozen=True)
class FilterConfig:
    init_pos_sd: float = 0.5                    # surveyed launch pad
    init_vel_sd: float = 0.1
    init_theta_sd: float = np.radians(0.2)     # pad alignment
    q_scale: float = 1.0                        # process-noise inflation
    use_gnss: bool = True


@dataclass
class NavResult:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    theta: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    gnss_bias: np.ndarray
    P_diag: np.ndarray        # [N, 10] variance of each error state
    P_pvt: np.ndarray         # [N, 5, 5] covariance of (p, v, theta)
    nis: np.ndarray           # NIS at each GNSS update (nan otherwise)


def _drot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[-s, -c], [c, -s]])


def run_filter(meas: Measurements, theta0: float, pos0, vel0,
               rng: np.random.Generator, imu: ImuSpec | None = None,
               gnss: GnssSpec | None = None,
               cfg: FilterConfig | None = None) -> NavResult:
    imu = imu or ImuSpec()
    gnss = gnss or GnssSpec()
    cfg = cfg or FilterConfig()
    n = len(meas.t)
    dt = meas.t[1] - meas.t[0]

    # --- initialisation (pad: position from survey/GNSS, attitude aligned)
    p = np.asarray(pos0, float) + rng.normal(0, cfg.init_pos_sd, 2)
    v = np.asarray(vel0, float) + rng.normal(0, cfg.init_vel_sd, 2)
    th = theta0 + rng.normal(0, cfg.init_theta_sd)
    ba = np.zeros(2)
    bg = 0.0
    bp = np.zeros(2)
    gm_var = np.asarray(gnss.pos_gm_sd) ** 2
    P = np.diag([cfg.init_pos_sd**2] * 2 + [cfg.init_vel_sd**2] * 2
                + [cfg.init_theta_sd**2] + [imu.accel_bias_sd**2] * 2
                + [imu.gyro_bias_sd**2] + list(gm_var))

    qs = cfg.q_scale
    Qd = np.zeros((N_STATE, N_STATE))
    Qd[IV, IV] = np.eye(2) * (imu.accel_noise_sd * dt) ** 2 * qs
    Qd[ITH, ITH] = (imu.gyro_noise_sd * dt) ** 2 * qs
    Qd[IBA, IBA] = np.eye(2) * imu.accel_bias_rw**2 * dt * qs
    Qd[IBG, IBG] = imu.gyro_bias_rw**2 * dt * qs
    Qd[IBP, IBP] = np.diag(2 * gm_var / gnss.pos_gm_tau * dt)

    R_gnss = np.diag([gnss.pos_sd[0]**2, gnss.pos_sd[1]**2,
                      gnss.vel_sd**2, gnss.vel_sd**2])
    H = np.zeros((4, N_STATE))
    H[:, :4] = np.eye(4)
    H[0:2, IBP] = np.eye(2)
    I8 = np.eye(N_STATE)
    bp_decay = 1.0 - dt / gnss.pos_gm_tau

    gnss_at = {int(k): j for j, k in enumerate(meas.gnss_idx)} if cfg.use_gnss else {}

    out_p = np.empty((n, 2)); out_v = np.empty((n, 2)); out_th = np.empty(n)
    out_ba = np.empty((n, 2)); out_bg = np.empty(n); out_bp = np.empty((n, 2))
    out_Pd = np.empty((n, N_STATE)); out_P5 = np.empty((n, 5, 5))
    nis = np.full(n, np.nan)

    for k in range(n):
        if k > 0:
            # --- INS mechanisation (nominal state) -----------------------
            f_b = meas.f[k] - ba
            w = meas.w[k] - bg
            th_mid = th + 0.5 * w * dt                  # attitude mid-interval
            R = rot(th_mid)
            g = gravity(p[1] + 0.5 * v[1] * dt)
            a = R @ f_b + np.array([0.0, -g])
            if p[1] <= 0.0 and a[1] < 0.0 and meas.t[k] < 1.0:
                a[:] = 0.0                              # held on the pad
            p = p + v * dt + 0.5 * a * dt**2
            v = v + a * dt
            th = th + w * dt
            bp = bp * bp_decay

            # --- covariance propagation ----------------------------------
            F = np.zeros((N_STATE, N_STATE))
            F[IP, IV] = np.eye(2)
            F[IV, ITH] = _drot(th_mid) @ f_b
            F[IV, IBA] = -R
            F[3, 1] = 2.0 * g / (R_EARTH + p[1])        # gravity gradient
            F[ITH, IBG] = -1.0
            F[IBP, IBP] = -np.eye(2) / gnss.pos_gm_tau
            Phi = I8 + F * dt
            P = Phi @ P @ Phi.T + Qd

        # --- GNSS update ------------------------------------------------
        j = gnss_at.get(k)
        if j is not None:
            z = np.concatenate([meas.gnss_pos[j] - (p + bp), meas.gnss_vel[j] - v])
            S = H @ P @ H.T + R_gnss
            Sinv = np.linalg.inv(S)
            K = P @ H.T @ Sinv
            dx = K @ z
            nis[k] = z @ Sinv @ z
            IKH = I8 - K @ H
            P = IKH @ P @ IKH.T + K @ R_gnss @ K.T     # Joseph form
            p = p + dx[IP]; v = v + dx[IV]; th = th + dx[ITH]
            ba = ba + dx[IBA]; bg = bg + dx[IBG]; bp = bp + dx[IBP]

        out_p[k] = p; out_v[k] = v; out_th[k] = th
        out_ba[k] = ba; out_bg[k] = bg; out_bp[k] = bp
        out_Pd[k] = np.diag(P)
        out_P5[k] = P[:5, :5]

    return NavResult(t=meas.t, pos=out_p, vel=out_v, theta=out_th,
                     accel_bias=out_ba, gyro_bias=out_bg,
                     gnss_bias=out_bp, P_diag=out_Pd,
                     P_pvt=out_P5, nis=nis)
