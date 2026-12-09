"""GNSS and IMU measurement models.

IMU (100 Hz), 2D strapdown: two accelerometers (body axial / normal)
and one pitch gyro.
    f_meas = R(theta)^T (a - g_vec) + b_a + n_a        specific force
    w_meas = d(theta)/dt + b_g + n_g
Biases are constant per run (turn-on bias) plus a slow random walk.
Like a real IMU, each output is the average over its sample interval
(delta-velocity / delta-angle divided by dt), so steps such as engine
cut-off are integrated correctly instead of being point-sampled.

GNSS (10 Hz): position = truth + slowly varying error (first-order
Gauss-Markov, models atmosphere/multipath/orbit errors) + white noise;
velocity (Doppler) = truth + white noise. An optional outage window
delivers no fixes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .trajectory import Truth


@dataclass(frozen=True)
class ImuSpec:
    accel_bias_sd: float = 0.03            # turn-on bias [m/s^2]  (~3 mg)
    accel_noise_sd: float = 0.05           # per-sample white noise [m/s^2]
    accel_bias_rw: float = 1e-4            # bias random walk [m/s^2/sqrt(s)]
    gyro_bias_sd: float = np.radians(0.05)  # turn-on bias [rad/s]
    gyro_noise_sd: float = np.radians(0.02)  # per-sample white noise [rad/s]
    gyro_bias_rw: float = np.radians(1e-3)   # [rad/s/sqrt(s)]


@dataclass(frozen=True)
class GnssSpec:
    rate_hz: float = 10.0
    pos_sd: tuple = (1.0, 1.5)             # white noise x, h [m]
    pos_gm_sd: tuple = (1.5, 2.5)          # correlated error x, h [m]
    pos_gm_tau: float = 100.0              # correlation time [s]
    vel_sd: float = 0.10                   # [m/s]
    outage: tuple = (45.0, 55.0)           # no fixes in [start, end) [s]


@dataclass
class Measurements:
    t: np.ndarray            # IMU time stamps [N]
    f: np.ndarray            # specific force, body frame [N, 2]
    w: np.ndarray            # pitch rate [N]
    gnss_idx: np.ndarray     # IMU indices at which a GNSS fix exists
    gnss_pos: np.ndarray     # [M, 2]
    gnss_vel: np.ndarray     # [M, 2]
    accel_bias: np.ndarray = field(default=None)   # truth, for evaluation
    gyro_bias: np.ndarray = field(default=None)
    gnss_bias: np.ndarray = field(default=None)    # [M, 2] truth


def rot(theta):
    """Body -> navigation rotation. Body x = thrust axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def measure(truth: Truth, rng: np.random.Generator,
            imu: ImuSpec | None = None, gnss: GnssSpec | None = None) -> Measurements:
    imu = imu or ImuSpec()
    gnss = gnss or GnssSpec()
    n = len(truth.t)
    dt = truth.t[1] - truth.t[0]

    # --- IMU -------------------------------------------------------------
    ba = rng.normal(0, imu.accel_bias_sd, 2) + np.cumsum(
        rng.normal(0, imu.accel_bias_rw * np.sqrt(dt), (n, 2)), axis=0)
    bg = rng.normal(0, imu.gyro_bias_sd) + np.cumsum(
        rng.normal(0, imu.gyro_bias_rw * np.sqrt(dt), n))

    spec_force_nav = truth.acc - np.c_[np.zeros(n), -truth.grav]   # a - g_vec
    c, s = np.cos(truth.theta), np.sin(truth.theta)
    f_body = np.c_[c * spec_force_nav[:, 0] + s * spec_force_nav[:, 1],
                   -s * spec_force_nav[:, 0] + c * spec_force_nav[:, 1]]
    # interval averages over (t[k-1], t[k]] (trapezoid of the truth samples)
    f_avg = f_body.copy(); f_avg[1:] = 0.5 * (f_body[1:] + f_body[:-1])
    w_avg = truth.omega.copy(); w_avg[1:] = 0.5 * (truth.omega[1:] + truth.omega[:-1])
    f_meas = f_avg + ba + rng.normal(0, imu.accel_noise_sd, (n, 2))
    w_meas = w_avg + bg + rng.normal(0, imu.gyro_noise_sd, n)

    # --- GNSS ------------------------------------------------------------
    step = int(round(1.0 / (gnss.rate_hz * dt)))
    idx = np.arange(0, n, step)
    gm_sd = np.asarray(gnss.pos_gm_sd)
    phi = np.exp(-step * dt / gnss.pos_gm_tau)
    gm = np.empty((len(idx), 2))
    b = rng.normal(0, 1, 2) * gm_sd
    for j in range(len(idx)):
        gm[j] = b
        b = phi * b + np.sqrt(1 - phi**2) * gm_sd * rng.normal(0, 1, 2)
    gp = truth.pos[idx] + gm + rng.normal(0, 1, (len(idx), 2)) * np.asarray(gnss.pos_sd)
    gv = truth.vel[idx] + rng.normal(0, gnss.vel_sd, (len(idx), 2))

    t_fix = truth.t[idx]
    keep = ~((t_fix >= gnss.outage[0]) & (t_fix < gnss.outage[1]))
    idx, gp, gv, gm = idx[keep], gp[keep], gv[keep], gm[keep]

    return Measurements(t=truth.t, f=f_meas, w=w_meas, gnss_idx=idx,
                        gnss_pos=gp, gnss_vel=gv, accel_bias=ba, gyro_bias=bg,
                        gnss_bias=gm)
