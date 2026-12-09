"""Instantaneous impact point (IIP) and an AFTS-style decision rule.

IIP: where the vehicle would hit the ground if thrust stopped now.
Here: flat Earth, no drag (vacuum ballistic), constant gravity at the
current altitude. Drag-free is conservative for range (the real
impact point is shorter).

    t_imp = (vh + sqrt(vh^2 + 2 g h)) / g
    x_imp = x + vx * t_imp

Decision logic (runs at the telemetry rate, 10 Hz):
  * corridor: allowed IIP band around the nominal IIP history,
    [iip_nom(t) - margin(t), iip_nom(t) + margin(t)],
    margin(t) = max(MARGIN_MIN_M, MARGIN_FRAC * iip_nom(t))
  * TERMINATE if the IIP is outside the corridor for N_CONFIRM
    consecutive cycles (debounce against single bad samples).
  * NAV_INVALID if the navigation 3-sigma position bound exceeds
    NAV_SIGMA_MAX_M; TERMINATE if navigation stays invalid for longer
    than NAV_INVALID_TIMEOUT_S (no valid state = cannot prove safety).
  * TERMINATE is latched.

This is a teaching model: real AFTS (e.g. per RCC 319) use
redundant navigation sources, 3D geodesy, drag/wind dispersions and
certified hardware. The structure of the decision is the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

MARGIN_MIN_M = 3_000.0
MARGIN_FRAC = 0.20
N_CONFIRM = 3
NAV_SIGMA_MAX_M = 100.0
NAV_INVALID_TIMEOUT_S = 2.0
DT_DECISION = 0.1


class Decision(IntEnum):
    NOMINAL = 0
    NAV_INVALID = 1
    TERMINATE = 2


def iip(x, h, vx, vh, g):
    """Vacuum ballistic impact point on flat ground [m downrange]."""
    h = np.maximum(h, 0.0)
    t_imp = (vh + np.sqrt(vh * vh + 2.0 * g * h)) / g
    return x + vx * t_imp


@dataclass
class Corridor:
    t: np.ndarray        # [K] time grid, uniform
    lo: np.ndarray       # [K] lower IIP limit [m]
    hi: np.ndarray       # [K] upper IIP limit [m]

    def limits(self, t: float) -> tuple[float, float]:
        return (float(np.interp(t, self.t, self.lo)),
                float(np.interp(t, self.t, self.hi)))


def build_corridor(truth, dt: float = DT_DECISION) -> Corridor:
    """Corridor from the nominal trajectory, sampled every dt."""
    tg = np.round(np.arange(0.0, truth.t[-1] + dt / 2, dt), 6)
    idx = np.searchsorted(truth.t, tg - 1e-9)
    x, h = truth.pos[idx, 0], truth.pos[idx, 1]
    vx, vh = truth.vel[idx, 0], truth.vel[idx, 1]
    nom = iip(x, h, vx, vh, truth.grav[idx])
    margin = np.maximum(MARGIN_MIN_M, MARGIN_FRAC * np.abs(nom))
    return Corridor(tg, nom - margin, nom + margin)


class SafetyMonitor:
    """Stateful decision logic. Same algorithm as cpp/afts_core.hpp."""

    def __init__(self, corridor: Corridor):
        self.corridor = corridor
        self.out_count = 0
        self.invalid_time = 0.0
        self.state = Decision.NOMINAL

    def step(self, t, x, h, vx, vh, g, pos_3sigma) -> tuple[Decision, float]:
        impact = float(iip(x, h, vx, vh, g))
        if self.state == Decision.TERMINATE:
            return self.state, impact
        if pos_3sigma > NAV_SIGMA_MAX_M:
            self.invalid_time += DT_DECISION
            self.out_count = 0
            if self.invalid_time > NAV_INVALID_TIMEOUT_S + 1e-9:
                self.state = Decision.TERMINATE
            else:
                self.state = Decision.NAV_INVALID
            return self.state, impact
        self.invalid_time = 0.0
        lo, hi = self.corridor.limits(t)
        self.out_count = self.out_count + 1 if (impact < lo or impact > hi) else 0
        self.state = Decision.TERMINATE if self.out_count >= N_CONFIRM else Decision.NOMINAL
        return self.state, impact


def run_monitor(corridor: Corridor, t, pos, vel, grav, pos_3sigma, dt_in: float):
    """Feed a navigation history (any rate) to the monitor at 10 Hz."""
    step = int(round(DT_DECISION / dt_in))
    mon = SafetyMonitor(corridor)
    ts, dec, imp = [], [], []
    for k in range(0, len(t), step):
        d, i = mon.step(t[k], pos[k, 0], pos[k, 1], vel[k, 0], vel[k, 1],
                        grav[k], pos_3sigma[k])
        ts.append(t[k]); dec.append(int(d)); imp.append(i)
    return np.array(ts), np.array(dec), np.array(imp)


def first_exit_time(corridor: Corridor, truth) -> float:
    """Time the TRUE IIP first leaves the corridor (inf if never)."""
    step = int(round(DT_DECISION / (truth.t[1] - truth.t[0])))
    for k in range(0, len(truth.t), step):
        lo, hi = corridor.limits(truth.t[k])
        i = iip(truth.pos[k, 0], truth.pos[k, 1], truth.vel[k, 0], truth.vel[k, 1], truth.grav[k])
        if i < lo or i > hi:
            return float(truth.t[k])
    return float("inf")
