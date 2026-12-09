"""Hardware test host: streams navigation telemetry to the AFTS box.

    python -m scripts.hil_host --port /dev/ttyUSB0            # real ESP32
    python -m scripts.hil_host --emulate                      # no hardware
    python -m scripts.hil_host --emulate --failure 50,5 --corrupt 1e-4

For each navigation frame the host records the time until the decision
frame with the same counter comes back (round-trip latency), checks every
decision against the Python reference monitor, and reports frames,
CRC errors, lost frames, latency percentiles and the termination time.

--emulate runs the Python reference monitor behind an in-memory "port",
so the latency it reports is only software time, NOT hardware latency.
"""

from __future__ import annotations

import argparse
import csv
import queue
import threading
import time
from pathlib import Path

import numpy as np

from launch_nav.nav import run_filter
from launch_nav.safety import DT_DECISION, SafetyMonitor, build_corridor
from launch_nav.sensors import measure
from launch_nav.telemetry import DecisionFrame, NavFrame, StreamParser
from launch_nav.trajectory import Failure, gravity, simulate

ROOT = Path(__file__).resolve().parents[1]


class EmulatedPort:
    """In-memory stand-in for the ESP32 (Python reference monitor)."""

    def __init__(self, corridor):
        self._rx = StreamParser("nav")
        self._mon = SafetyMonitor(corridor)
        self._out: queue.Queue[bytes] = queue.Queue()

    def write(self, data: bytes) -> None:
        for f in self._rx.feed(data):
            d, i = self._mon.step(f.t_ms / 1000.0, f.x, f.h, f.vx, f.vh, f.g, f.pos_3sigma)
            self._out.put(DecisionFrame(f.counter, f.t_ms, int(d), i).encode())

    def read(self, n: int = 1) -> bytes:
        try:
            return self._out.get(timeout=0.05)
        except queue.Empty:
            return b""

    def close(self) -> None:
        pass


def make_frames(failure: Failure | None, seed: int):
    truth = simulate(failure=failure)
    rng = np.random.default_rng(seed)
    meas = measure(truth, rng)
    nav = run_filter(meas, truth.theta[0], truth.pos[0], truth.vel[0], rng)
    step = int(round(DT_DECISION / (truth.t[1] - truth.t[0])))
    frames = []
    for c, k in enumerate(range(0, len(truth.t), step)):
        s3 = 3 * np.sqrt(nav.P_diag[k, 0] + nav.P_diag[k, 1])
        frames.append(NavFrame(c, int(round(truth.t[k] * 1000)), *nav.pos[k], *nav.vel[k],
                               float(gravity(nav.pos[k, 1])), float(s3)))
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port, e.g. /dev/ttyUSB0 or COM5")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--emulate", action="store_true")
    ap.add_argument("--failure", help="t_fail,rate_deg_s e.g. 50,5")
    ap.add_argument("--corrupt", type=float, default=0.0, help="byte error probability")
    ap.add_argument("--realtime", action="store_true", help="send at 10 Hz instead of max rate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results" / "hil_log.csv"))
    args = ap.parse_args()

    failure = Failure(*map(float, args.failure.split(","))) if args.failure else None
    corridor = build_corridor(simulate())
    frames = make_frames(failure, args.seed)

    if args.emulate:
        port = EmulatedPort(corridor)
    else:
        import serial  # pyserial
        port = serial.Serial(args.port, args.baud, timeout=0.05)
        time.sleep(2.0)                                  # ESP32 resets on open
        port.reset_input_buffer()

    rng = np.random.default_rng(args.seed + 99)
    ref = SafetyMonitor(corridor)
    parser = StreamParser("dec")
    sent_at: dict[int, float] = {}
    got: dict[int, tuple[float, DecisionFrame]] = {}
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            data = port.read(256)
            now = time.perf_counter()
            for d in parser.feed(data):
                got[d.counter] = (now, d)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    t_start = time.perf_counter()
    for f in frames:
        raw = bytearray(f.encode())
        if args.corrupt > 0:                             # fault injection on the link
            hit = rng.random(len(raw)) < args.corrupt
            raw = bytearray(b ^ 0xFF if h else b for b, h in zip(raw, hit))
        sent_at[f.counter] = time.perf_counter()
        port.write(bytes(raw))
        if args.realtime:
            time.sleep(max(0.0, t_start + f.t_ms / 1000.0 - time.perf_counter()))
        else:
            deadline = time.perf_counter() + 0.2         # stop-and-wait per frame
            while f.counter not in got and time.perf_counter() < deadline:
                time.sleep(0.0002)
    time.sleep(0.3)
    stop.set(); th.join(); port.close()

    # --- compare with reference and summarise ---------------------------
    lat, mismatches, rows, t_term = [], 0, [], None
    ref_by_counter = {}
    for f in frames:                                     # reference sees only delivered frames
        if f.counter in got:
            d, i = ref.step(f.t_ms / 1000.0, f.x, f.h, f.vx, f.vh, f.g, f.pos_3sigma)
            ref_by_counter[f.counter] = int(d)
    for c, (t_rx, d) in sorted(got.items()):
        ms = (t_rx - sent_at[c]) * 1000.0
        lat.append(ms)
        ok = ref_by_counter.get(c) == d.decision
        mismatches += not ok
        if d.decision == 2 and t_term is None:
            t_term = d.t_ms / 1000.0
        rows.append([c, d.t_ms, d.decision, f"{d.iip:.1f}", f"{ms:.3f}", int(ok)])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["counter", "t_ms", "decision", "iip_m", "latency_ms", "matches_reference"])
        w.writerows(rows)

    lat = np.array(lat) if lat else np.array([np.nan])
    mode = "EMULATED (software only)" if args.emulate else f"HARDWARE {args.port} @ {args.baud}"
    print(f"mode:              {mode}")
    print(f"frames sent:       {len(frames)}")
    print(f"decisions back:    {len(got)}  (lost {len(frames) - len(got)})")
    print(f"device CRC errors: see lost frames; host CRC errors on replies: {parser.crc_errors}")
    print(f"decision mismatch: {mismatches}")
    print(f"latency ms:        p50 {np.percentile(lat, 50):.3f}  p99 {np.percentile(lat, 99):.3f}"
          f"  max {lat.max():.3f}")
    print(f"terminate at:      {t_term if t_term is not None else 'never'} s")
    print(f"log:               {args.out}")


if __name__ == "__main__":
    main()
