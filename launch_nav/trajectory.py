"""2D ascent of a small single-stage launcher (truth reference).

Frame: x = downrange [m], h = altitude [m], flat Earth, angles from the
horizontal (90 deg = vertical). The body x-axis is the thrust axis.

Flight phases
  1. vertical rise          0 .. t_kick_start
  2. pitch kick             thrust tilted a few degrees off the velocity vector
  3. gravity turn           thrust along the velocity vector
  4. coast after burnout    no thrust, body axis follows velocity

A failure can be injected: from t_fail on, a stuck (hard-over)
thrust-vector-control actuator makes the vehicle pitch at a constant
rate: theta(t) = theta(t_fail) + rate * (t - t_fail), independent of the
velocity direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

G0 = 9.80665          # standard gravity [m/s^2]
R_EARTH = 6_371_000.0  # mean Earth radius [m]
RHO0 = 1.225          # sea-level density [kg/m^3]
H_SCALE = 7_200.0     # density scale height [m]


def gravity(h):
    """Gravity magnitude at altitude h (inverse-square law)."""
    return G0 * (R_EARTH / (R_EARTH + h)) ** 2


def density(h):
    """Exponential atmosphere: ISA sea-level density, 7.2 km scale height."""
    return RHO0 * np.exp(-np.maximum(h, 0.0) / H_SCALE)


@dataclass(frozen=True)
class Vehicle:
    m0: float = 12_000.0        # lift-off mass [kg]
    m_prop: float = 8_500.0     # propellant mass [kg]
    isp: float = 285.0          # specific impulse [s]
    t_burn: float = 75.005      # burn time [s] (between two IMU samples)
    cd: float = 0.40            # drag coefficient [-]
    diameter: float = 1.5       # [m]
    t_kick_start: float = 8.0   # end of vertical rise [s]
    t_kick_peak: float = 14.0   # kick angle reaches its maximum [s]
    t_kick_end: float = 24.0    # kick has decayed, pure gravity turn [s]
    kick_deg: float = 12.0      # peak pitch-program angle [deg]

    @property
    def mdot(self) -> float:
        return self.m_prop / self.t_burn

    @property
    def thrust(self) -> float:
        return self.mdot * self.isp * G0

    @property
    def area(self) -> float:
        return np.pi * (self.diameter / 2) ** 2


@dataclass(frozen=True)
class Failure:
    t_fail: float = np.inf      # time the failure starts [s]
    rate_deg_s: float = 0.0     # rotation of the thrust axis [deg/s]


@dataclass
class Truth:
    t: np.ndarray        # [N]
    pos: np.ndarray      # [N, 2] x, h
    vel: np.ndarray      # [N, 2]
    acc: np.ndarray      # [N, 2] kinematic acceleration
    theta: np.ndarray    # [N] body pitch angle [rad]
    omega: np.ndarray    # [N] body pitch rate [rad/s]
    grav: np.ndarray     # [N] gravity magnitude


def _kick(t: float, v: Vehicle) -> float:
    """Pitch-kick offset [rad] between thrust axis and velocity vector."""
    k = np.radians(v.kick_deg)
    if t < v.t_kick_start or t > v.t_kick_end:
        return 0.0
    if t < v.t_kick_peak:
        return k * (t - v.t_kick_start) / (v.t_kick_peak - v.t_kick_start)
    return k * (v.t_kick_end - t) / (v.t_kick_end - v.t_kick_peak)


def body_angle(t: float, vx: float, vh: float, v: Vehicle, f: Failure,
               theta_fail: float | None = None) -> float:
    """Thrust-axis angle above the horizontal [rad]."""
    if theta_fail is not None and t >= f.t_fail:
        return theta_fail + np.radians(f.rate_deg_s) * (t - f.t_fail)
    if t < v.t_kick_start:
        return np.pi / 2
    gamma = np.arctan2(vh, vx)              # flight-path angle
    return gamma - _kick(t, v)              # kick tilts the nose downrange


def _rhs(t, y, v: Vehicle, f: Failure, burning: bool, theta_fail=None):
    x, h, vx, vh, m = y
    theta = body_angle(t, vx, vh, v, f, theta_fail)
    speed = np.hypot(vx, vh)
    thrust = v.thrust if burning else 0.0
    drag = 0.5 * density(h) * speed**2 * v.cd * v.area
    ax = (thrust * np.cos(theta) - drag * (vx / speed if speed > 0 else 0.0)) / m
    ah = (thrust * np.sin(theta) - drag * (vh / speed if speed > 0 else 0.0)) / m - gravity(h)
    if h <= 0.0 and ah < 0.0 and t < 1.0:    # still held on the pad
        ax = ah = 0.0
    return [vx, vh, ax, ah, -v.mdot if burning else 0.0]


def _ground_hit(t, y, *args):
    return y[1] + 1.0 if t > 2.0 else 1.0   # 1 m below ground, after lift-off


_ground_hit.terminal = True
_ground_hit.direction = -1


def simulate(
    t_end: float = 100.0,
    dt: float = 0.01,
    vehicle: Vehicle | None = None,
    failure: Failure | None = None,
) -> Truth:
    """Integrate the ascent and sample the truth at a fixed rate.

    If a failure makes the vehicle hit the ground, the simulation stops
    there and the returned arrays end at the last sample before impact.
    """
    v = vehicle or Vehicle()
    f = failure or Failure()
    t_grid = np.round(np.arange(0.0, t_end + dt / 2, dt), 9)

    y0 = np.array([0.0, 0.0, 0.0, 1e-3, v.m0])   # tiny vh so arctan2 is defined
    # segment boundaries: failure onset and burnout change the dynamics
    cuts = sorted({0.0, t_end, *(c for c in (f.t_fail, v.t_burn) if 0.0 < c < t_end)})
    segs = []                       # (t_a, t_b, dense solution, burning, theta_fail)
    theta_fail = None
    y = y0
    t_stop = t_end
    for a, b in zip(cuts[:-1], cuts[1:]):
        if theta_fail is None and a >= f.t_fail:
            theta_fail = body_angle(a, y[2], y[3], v, f)
        burning = a < v.t_burn
        sol = solve_ivp(_rhs, (a, b), y, args=(v, f, burning, theta_fail),
                        events=_ground_hit, dense_output=True, rtol=1e-9, atol=1e-6,
                        max_step=0.05)
        segs.append((a, sol.t[-1], sol.sol, burning, theta_fail))
        y = sol.y[:, -1]
        if sol.status == 1:         # hit the ground
            t_stop = sol.t[-1]
            break
    t_grid = t_grid[t_grid <= t_stop + 1e-9]

    Y = np.empty((len(t_grid), 5))
    A = np.empty((len(t_grid), 2))
    TH = np.empty(len(t_grid))
    for i, t in enumerate(t_grid):
        for a, b, sol, burning, thf in segs:
            if t <= b + 1e-12:
                yi = sol(t)
                d = _rhs(t, yi, v, f, burning and t < v.t_burn, thf)
                break
        Y[i] = yi
        A[i] = d[2:4]
        TH[i] = body_angle(t, yi[2], yi[3], v, f, thf)

    omega = np.gradient(np.unwrap(TH), dt)
    return Truth(t=t_grid, pos=Y[:, :2], vel=Y[:, 2:4], acc=A,
                 theta=TH, omega=omega, grav=gravity(Y[:, 1]))
