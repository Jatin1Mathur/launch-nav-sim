"""Reproduce every number and plot in the README.

    python -m scripts.run_all            # 100 nav runs + 200 safety runs (~3 min)
    python -m scripts.run_all --quick    # 20 + 40 runs (CI smoke)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from launch_nav.evaluate import REQ_POS_GNSS_M, monte_carlo, summarise  # noqa: E402
from launch_nav.nav import run_filter  # noqa: E402
from launch_nav.safety import build_corridor, first_exit_time, iip, run_monitor  # noqa: E402
from launch_nav.sensors import GnssSpec, measure  # noqa: E402
from launch_nav.trajectory import Failure, gravity, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def safety_mc(n_nominal: int, n_fail: int, seed: int = 500) -> dict:
    nominal = simulate()
    cor = build_corridor(nominal)
    false_term = 0
    for r in range(n_nominal):
        rng = np.random.default_rng(seed + r)
        m = measure(nominal, rng)
        nav = run_filter(m, nominal.theta[0], nominal.pos[0], nominal.vel[0], rng)
        s3 = 3 * np.sqrt(nav.P_diag[:, 0] + nav.P_diag[:, 1])
        _, dec, _ = run_monitor(cor, nav.t, nav.pos, nav.vel, gravity(nav.pos[:, 1]), s3, 0.01)
        false_term += int((dec == 2).any())

    frng = np.random.default_rng(seed + 10_000)
    delays, missed, early, no_exit = [], 0, 0, 0
    for r in range(n_fail):
        t_fail = float(frng.uniform(15, 70))
        rate = float(frng.choice([-1, 1]) * frng.uniform(1, 6))
        truth = simulate(failure=Failure(t_fail, rate))
        t_exit = first_exit_time(cor, truth)
        rng = np.random.default_rng(seed + 20_000 + r)
        m = measure(truth, rng)
        nav = run_filter(m, truth.theta[0], truth.pos[0], truth.vel[0], rng)
        s3 = 3 * np.sqrt(nav.P_diag[:, 0] + nav.P_diag[:, 1])
        ts, dec, _ = run_monitor(cor, nav.t, nav.pos, nav.vel, gravity(nav.pos[:, 1]), s3, 0.01)
        t_term = float(ts[np.argmax(dec == 2)]) if (dec == 2).any() else np.inf
        if np.isinf(t_exit):
            no_exit += 1
            continue
        if np.isinf(t_term):
            missed += 1
            continue
        d = t_term - t_exit
        early += int(d < 0)
        delays.append(d)
    delays = np.array(delays) if delays else np.array([np.nan])
    return {
        "nominal_runs": n_nominal,
        "false_terminations": false_term,
        "failure_runs": n_fail,
        "failures_leaving_corridor": n_fail - no_exit,
        "missed_terminations": missed,
        "terminations_before_true_exit": early,
        "delay_after_true_exit_s": {
            "mean": round(float(np.mean(delays)), 3),
            "max": round(float(np.max(delays)), 3),
        },
        "requirements": {
            "REQ-AFTS-01 no false termination": {"pass": false_term == 0},
            "REQ-AFTS-02 every corridor exit terminated within 0.5 s":
                {"pass": bool(missed == 0 and np.max(delays) <= 0.5)},
        },
    }


def plots(mc, summary) -> None:
    t = mc.t
    g = GnssSpec()
    RES.mkdir(exist_ok=True)

    # 1. trajectory and IIP corridor
    nom = simulate()
    cor = build_corridor(nom)
    fail = simulate(failure=Failure(50, 5))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(nom.pos[:, 0] / 1e3, nom.pos[:, 1] / 1e3, label="nominal")
    ax[0].plot(fail.pos[:, 0] / 1e3, fail.pos[:, 1] / 1e3, "--", label="TVC failure at 50 s, +5 deg/s")
    ax[0].set(xlabel="downrange [km]", ylabel="altitude [km]", title="Ascent trajectory")
    ax[0].legend()
    k = np.arange(0, len(fail.t), 10)
    ax[1].fill_between(cor.t, cor.lo / 1e3, cor.hi / 1e3, alpha=0.25, label="allowed IIP corridor")
    ax[1].plot(nom.t[k], iip(*nom.pos[k].T, *nom.vel[k].T, nom.grav[k]) / 1e3, label="nominal IIP")
    ax[1].plot(fail.t[k], iip(*fail.pos[k].T, *fail.vel[k].T, fail.grav[k]) / 1e3, "--",
               label="failure IIP")
    ax[1].set(xlabel="time [s]", ylabel="impact point [km downrange]", title="Instantaneous impact point")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(RES / "trajectory_iip.png", dpi=130); plt.close(fig)

    # 2. position error envelope
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].fill_between(t, np.percentile(mc.pos_err, 0.15, axis=0),
                       np.percentile(mc.pos_err, 99.85, axis=0), alpha=0.3, label="99.7 % of runs")
    ax[0].plot(t, np.median(mc.pos_err, axis=0), label="median error")
    ax[0].plot(t, np.median(mc.pos_3sig, axis=0), "k--", lw=1, label="filter 3-sigma (median)")
    ax[0].axvspan(*g.outage, color="r", alpha=0.1, label="GNSS outage")
    ax[0].set(xlabel="time [s]", ylabel="position error [m]",
              title=f"GNSS/INS EKF, {mc.pos_err.shape[0]} Monte Carlo runs")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(t, np.nanmedian(mc.ins_only_err, axis=0), label="INS only (no GNSS)")
    ax[1].semilogy(t, np.median(mc.pos_err, axis=0), label="GNSS/INS EKF")
    ax[1].axhline(REQ_POS_GNSS_M, color="g", ls=":", label="REQ-NAV-01 limit")
    ax[1].axvspan(*g.outage, color="r", alpha=0.1)
    ax[1].set(xlabel="time [s]", ylabel="median position error [m]", title="Why fuse: INS drift")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "position_error.png", dpi=130); plt.close(fig)

    # 3. NEES consistency
    runs = mc.nees.shape[0]
    lo, hi = summary["nees_95_interval"]
    m = t >= 1.0
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(t[m], mc.nees.mean(axis=0)[m], lw=0.8, label=f"mean NEES over {runs} runs")
    ax.axhline(5, color="k", lw=0.8, label="expected (5 states)")
    ax.axhspan(lo, hi, color="g", alpha=0.15, label="95 % interval")
    ax.set(xlabel="time [s]", ylabel="NEES", title="Filter consistency (p, v, theta)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "nees.png", dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_nav, n_nom, n_fail = (20, 20, 20) if args.quick else (100, 100, 100)

    mc = monte_carlo(runs=n_nav)
    nav = summarise(mc)
    safety = safety_mc(n_nom, n_fail)
    out = {"navigation": nav, "flight_safety": safety}
    RES.mkdir(exist_ok=True)
    (RES / ("summary_quick.json" if args.quick else "summary.json")).write_text(json.dumps(out, indent=2))
    if not args.quick:
        plots(mc, nav)
    print(json.dumps(out, indent=2))
    req = {**nav["requirements"], **safety["requirements"]}
    failed = [k for k, v in req.items() if not v["pass"]]
    if failed:
        raise SystemExit(f"requirements FAILED: {failed}")


if __name__ == "__main__":
    main()
