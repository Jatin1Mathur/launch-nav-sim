import numpy as np
import pytest

from launch_nav.safety import (
    N_CONFIRM,
    NAV_INVALID_TIMEOUT_S,
    NAV_SIGMA_MAX_M,
    Corridor,
    Decision,
    SafetyMonitor,
    iip,
)

G = 9.81


def flat_corridor(lo=-1000.0, hi=1000.0):
    t = np.arange(0, 200.1, 0.1)
    return Corridor(t, np.full_like(t, lo), np.full_like(t, hi))


def test_iip_on_ground_is_current_position():
    assert iip(500.0, 0.0, 100.0, 0.0, G) == pytest.approx(500.0)


def test_iip_vertical_launch_lands_on_pad():
    assert iip(0.0, 1000.0, 0.0, 300.0, G) == pytest.approx(0.0)


def test_iip_matches_closed_form_projectile():
    # from the ground at 45 deg: range = v^2 / g
    v = 100.0
    vx = vh = v / np.sqrt(2)
    assert iip(0.0, 0.0, vx, vh, G) == pytest.approx(v**2 / G)


def test_iip_below_ground_is_clamped():
    assert iip(10.0, -5.0, 0.0, 0.0, G) == pytest.approx(10.0)


def step(mon, t, x, s3=1.0):
    # stationary state on the ground -> IIP == x
    return mon.step(t, x, 0.0, 0.0, 0.0, G, s3)[0]


def test_inside_corridor_is_nominal():
    mon = SafetyMonitor(flat_corridor())
    assert all(step(mon, 0.1 * k, 0.0) == Decision.NOMINAL for k in range(50))


def test_terminate_needs_n_consecutive_cycles():
    mon = SafetyMonitor(flat_corridor())
    states = [step(mon, 0.1 * k, 5000.0) for k in range(N_CONFIRM)]
    assert states[:-1] == [Decision.NOMINAL] * (N_CONFIRM - 1)
    assert states[-1] == Decision.TERMINATE


def test_single_outlier_does_not_terminate():
    mon = SafetyMonitor(flat_corridor())
    seq = [0, 5000, 0, 5000, 5000, 0, 0]          # never N_CONFIRM in a row
    assert all(step(mon, 0.1 * k, x) != Decision.TERMINATE for k, x in enumerate(seq))


def test_terminate_is_latched():
    mon = SafetyMonitor(flat_corridor())
    for k in range(N_CONFIRM):
        step(mon, 0.1 * k, 5000.0)
    assert step(mon, 1.0, 0.0) == Decision.TERMINATE


def test_both_corridor_sides():
    for x in (-5000.0, 5000.0):
        mon = SafetyMonitor(flat_corridor())
        assert [step(mon, 0.1 * k, x) for k in range(N_CONFIRM)][-1] == Decision.TERMINATE


def test_nav_invalid_then_timeout_terminates():
    mon = SafetyMonitor(flat_corridor())
    bad = NAV_SIGMA_MAX_M * 2
    n_ok = int(round(NAV_INVALID_TIMEOUT_S / 0.1))
    states = [step(mon, 0.1 * k, 0.0, s3=bad) for k in range(n_ok + 1)]
    assert set(states[:n_ok]) == {Decision.NAV_INVALID}
    assert states[n_ok] == Decision.TERMINATE


def test_nav_recovers_before_timeout():
    mon = SafetyMonitor(flat_corridor())
    for k in range(5):
        step(mon, 0.1 * k, 0.0, s3=NAV_SIGMA_MAX_M * 2)
    assert step(mon, 0.6, 0.0, s3=1.0) == Decision.NOMINAL
