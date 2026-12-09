"""Monte Carlo evaluation of the navigation filter against requirements.

Requirements (defined for this study before running it; inspired by what
a range tracking system needs, not taken from any real programme):

  REQ-NAV-01  With GNSS available, 99.7 % of position errors <= 10 m.
  REQ-NAV-02  At the end of a 10 s GNSS outage, position error <= 25 m
              in every run.
  REQ-NAV-03  The filter is statistically consistent: time-averaged NEES
              of (p, v, theta) lies inside its 95 % chi-square interval.
  REQ-NAV-04  INS-only baseline is reported for comparison (no limit).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from .nav import FilterConfig, run_filter
from .sensors import GnssSpec, measure
from .trajectory import simulate

REQ_POS_GNSS_M = 10.0
REQ_POS_OUTAGE_M = 25.0


@dataclass
class McResult:
    t: np.ndarray
    pos_err: np.ndarray      # [runs, N] position error norm
    vel_err: np.ndarray      # [runs, N]
    theta_err: np.ndarray    # [runs, N] [rad]
    pos_3sig: np.ndarray     # [runs, N] filter 3-sigma position bound (norm)
    nees: np.ndarray         # [runs, N] NEES of (p, v, theta)
    nis: np.ndarray          # [runs, N]
    ins_only_err: np.ndarray  # [runs, N]


def monte_carlo(runs: int = 100, seed: int = 0, gnss: GnssSpec | None = None,
                ins_only: bool = True) -> McResult:
    gnss = gnss or GnssSpec()
    truth = simulate()
    n = len(truth.t)
    pe = np.empty((runs, n)); ve = np.empty((runs, n)); te = np.empty((runs, n))
    p3 = np.empty((runs, n)); ne = np.empty((runs, n)); ni = np.empty((runs, n))
    io = np.full((runs, n), np.nan)
    for r in range(runs):
        rng = np.random.default_rng(seed + r)
        meas = measure(truth, rng, gnss=gnss)
        res = run_filter(meas, truth.theta[0], truth.pos[0], truth.vel[0], rng, gnss=gnss)
        e = np.c_[res.pos - truth.pos, res.vel - truth.vel, res.theta - truth.theta]
        pe[r] = np.linalg.norm(e[:, :2], axis=1)
        ve[r] = np.linalg.norm(e[:, 2:4], axis=1)
        te[r] = e[:, 4]
        p3[r] = 3 * np.sqrt(res.P_diag[:, 0] + res.P_diag[:, 1])
        ne[r] = np.einsum("ni,nij,nj->n", e, np.linalg.inv(res.P_pvt), e)
        ni[r] = res.nis
        if ins_only:
            res0 = run_filter(meas, truth.theta[0], truth.pos[0], truth.vel[0],
                              np.random.default_rng(10_000 + seed + r), gnss=gnss,
                              cfg=FilterConfig(use_gnss=False))
            io[r] = np.linalg.norm(res0.pos - truth.pos, axis=1)
    return McResult(truth.t, pe, ve, te, p3, ne, ni, io)


def summarise(mc: McResult, gnss: GnssSpec | None = None) -> dict:
    gnss = gnss or GnssSpec()
    t = mc.t
    o0, o1 = gnss.outage
    runs = mc.pos_err.shape[0]
    # GNSS-available samples: skip first second (pad) and outage + 2 s recovery
    avail = (t >= 1.0) & ~((t >= o0) & (t < o1 + 2.0))
    end_outage = int(np.searchsorted(t, o1) - 1)

    pos_avail = mc.pos_err[:, avail]
    p997 = float(np.percentile(pos_avail, 99.7))
    rms = float(np.sqrt(np.mean(pos_avail**2)))
    outage_err = mc.pos_err[:, end_outage]

    nees_t = mc.nees[:, t >= 1.0].mean()        # average over runs and time
    dof = 5
    lo, hi = chi2.ppf([0.025, 0.975], dof * runs) / runs
    nees_mean_per_t = mc.nees.mean(axis=0)[t >= 1.0]
    frac_in = float(np.mean((nees_mean_per_t >= lo) & (nees_mean_per_t <= hi)))

    out = {
        "runs": runs,
        "pos_rms_m": round(rms, 2),
        "pos_p997_m": round(p997, 2),
        "vel_rms_mps": round(float(np.sqrt(np.mean(mc.vel_err[:, avail] ** 2))), 3),
        "theta_rms_deg": round(float(np.degrees(np.sqrt(np.mean(mc.theta_err[:, avail] ** 2)))), 4),
        "outage_s": o1 - o0,
        "outage_end_err_mean_m": round(float(outage_err.mean()), 2),
        "outage_end_err_max_m": round(float(outage_err.max()), 2),
        "nees_mean": round(float(nees_t), 2),
        "nees_95_interval": [round(float(lo), 2), round(float(hi), 2)],
        "nees_frac_epochs_in_interval": round(frac_in, 3),
        "nis_mean": round(float(np.nanmean(mc.nis)), 2),
    }
    if not np.all(np.isnan(mc.ins_only_err)):
        out["ins_only_err_at_outage_end_mean_m"] = round(float(mc.ins_only_err[:, end_outage].mean()), 1)
        out["ins_only_err_final_mean_m"] = round(float(mc.ins_only_err[:, -1].mean()), 1)
    out["requirements"] = {
        "REQ-NAV-01": {"limit_m": REQ_POS_GNSS_M, "value_m": out["pos_p997_m"],
                       "pass": p997 <= REQ_POS_GNSS_M},
        "REQ-NAV-02": {"limit_m": REQ_POS_OUTAGE_M, "value_m": out["outage_end_err_max_m"],
                       "pass": bool(outage_err.max() <= REQ_POS_OUTAGE_M)},
        "REQ-NAV-03": {"interval": out["nees_95_interval"], "value": out["nees_mean"],
                       "pass": bool(lo <= nees_t <= hi)},
    }
    return out


def save(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
