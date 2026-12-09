import numpy as np
import pytest

from launch_nav.evaluate import monte_carlo, summarise
from launch_nav.nav import FilterConfig, run_filter
from launch_nav.safety import build_corridor, first_exit_time
from launch_nav.sensors import ImuSpec, measure
from launch_nav.trajectory import Failure, simulate


@pytest.fixture(scope="module")
def truth():
    return simulate()


def test_trajectory_physics(truth):
    # vertical rise, then downrange; burnout speed of a small launcher
    i8 = int(8 / 0.01)
    assert abs(truth.pos[i8, 0]) < 1.0
    ib = int(75 / 0.01)
    speed = np.hypot(*truth.vel[ib])
    assert 2000 < speed < 3000
    assert truth.pos[ib, 1] > 50_000
    # after burnout: ballistic, acceleration ~ -g (drag negligible up there)
    assert truth.acc[-1, 1] == pytest.approx(-truth.grav[-1], abs=0.05)


def test_imu_noise_free_mechanisation_follows_truth(truth):
    """With perfect sensors the INS alone must reproduce the trajectory."""
    perfect = ImuSpec(accel_bias_sd=0, accel_noise_sd=0, accel_bias_rw=0,
                      gyro_bias_sd=0, gyro_noise_sd=0, gyro_bias_rw=0)
    m = measure(truth, np.random.default_rng(0), imu=perfect)
    cfg = FilterConfig(init_pos_sd=0, init_vel_sd=0, init_theta_sd=0, use_gnss=False)
    r = run_filter(m, truth.theta[0], truth.pos[0], truth.vel[0],
                   np.random.default_rng(0), imu=perfect, cfg=cfg)
    err = np.linalg.norm(r.pos - truth.pos, axis=1)
    assert err.max() < 30.0          # integration error over 100 s, ~130 km of flight


def test_filter_estimates_sensor_biases(truth):
    rng = np.random.default_rng(3)
    m = measure(truth, rng)
    r = run_filter(m, truth.theta[0], truth.pos[0], truth.vel[0], rng)
    assert r.gyro_bias[7000] == pytest.approx(m.gyro_bias[7000], abs=np.radians(0.01))
    assert r.accel_bias[7000, 0] == pytest.approx(m.accel_bias[7000, 0], abs=0.01)


def test_monte_carlo_meets_requirements():
    s = summarise(monte_carlo(runs=8, ins_only=False))
    assert all(v["pass"] for v in s["requirements"].values()), s["requirements"]
    assert 3.0 < s["nis_mean"] < 5.0


def test_failure_leaves_corridor_and_nominal_does_not(truth):
    cor = build_corridor(truth)
    assert np.isinf(first_exit_time(cor, truth))
    assert np.isfinite(first_exit_time(cor, simulate(failure=Failure(40, 4))))
