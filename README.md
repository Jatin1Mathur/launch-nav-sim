# launch-nav-sim: GNSS/IMU navigation and impact-point safety check for a launch trajectory

![ci](https://github.com/Jatin1Mathur/launch-nav-sim/actions/workflows/ci.yml/badge.svg)

A small end-to-end model of what a **range tracking system** and an **autonomous
flight safety system (AFTS)** do during a launch:

1. **Truth:** 2D ascent of a small launcher (thrust, drag, gravity turn, burnout, coast),
   with an optional stuck thrust-vector-control failure.
2. **Sensors:** GNSS (10 Hz, correlated + white errors, a 10 s outage) and a strapdown
   IMU (100 Hz, accelerometer/gyro bias, random walk, noise).
3. **Navigation:** loosely coupled **10-state error-state EKF** (position, velocity,
   pitch, accelerometer and gyro bias, GNSS position error), evaluated with
   **Monte Carlo** runs against requirements.
4. **Flight safety:** **instantaneous impact point (IIP)** checked against an allowed
   corridor, with debounce and a navigation-validity timeout.
5. **Telemetry and hardware test:** navigation frames with **CRC-16** sent over a serial
   link (**pyserial/UART**) to an **ESP32** that runs the same decision logic in C++17
   and replies with a decision frame. The C++ core is checked bit-for-bit against Python.

Study guide with derivations and self-check questions: **[LEARNING.md](LEARNING.md)**.

## Results

`python -m scripts.run_all` reproduces every number below
([results/summary.json](results/summary.json)).

**Navigation: 100 Monte Carlo runs**

| Requirement (defined for this study) | Limit | Result | |
|---|---|---|---|
| REQ-NAV-01: position error with GNSS, 99.7 % of samples | ≤ 10 m | **1.68 m** (RMS 0.75 m) | pass |
| REQ-NAV-02: position error at end of 10 s GNSS outage, all runs | ≤ 25 m | **3.54 m** (mean 1.12 m) | pass |
| REQ-NAV-03: filter consistency, mean NEES of (p, v, θ) | 95 % interval [4.40, 5.64] | **5.04** | pass |
| Reference: INS only, no GNSS, at the same time (55 s) | – | 671 m mean | – |

Velocity RMS 0.03 m/s, pitch RMS 0.056°. Mean NIS 4.00 (expected 4).

![Position error](results/position_error.png)

**Flight safety: 100 nominal + 100 failure runs** (stuck actuator at a random time
15–70 s, ±1–6 °/s)

| Requirement | Result | |
|---|---|---|
| REQ-AFTS-01: no termination in nominal flights | **0 / 100** false terminations | pass |
| REQ-AFTS-02: every corridor exit terminated within 0.5 s | **78 / 78** exits terminated, delay mean 0.2 s, max 0.3 s; 0 terminations before the true exit | pass |

22 failure runs never left the corridor (small, late failures): correctly no termination.

![Trajectory and IIP](results/trajectory_iip.png)

**Telemetry link (emulated, no hardware):** 1,001 frames, 0.1 % random byte errors
injected → 35 frames rejected by CRC, 0 decision mismatches against the Python
reference, termination at the same time as without errors.

**Hardware status:** the ESP32 firmware and the host script are ready, but they have
**not been run on a physical board yet**. Latency numbers from `--emulate` are software
time only.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                       # 28 tests, ~6 s
python -m scripts.run_all                 # all results + plots, ~1.5 min
python -m scripts.hil_host --emulate --failure 50,5 --corrupt 1e-3
```

ESP32 (any DevKit; the on-board USB-UART is the link):

```bash
python -m scripts.gen_corridor            # writes firmware/esp32_afts/include/corridor_table.h
pio run -d firmware/esp32_afts -t upload
python -m scripts.hil_host --port /dev/ttyUSB0 --failure 50,5     # COM5 on Windows
```

The host prints frames sent/received, lost frames, decision mismatches against the
Python reference, round-trip latency (p50/p99/max) and the termination time, and writes
`results/hil_log.csv`. The on-board LED switches on at TERMINATE.

## Structure

| Path | What |
|---|---|
| `launch_nav/trajectory.py` | ascent dynamics, exponential atmosphere, inverse-square gravity, failure model, `solve_ivp` |
| `launch_nav/sensors.py` | IMU (interval-averaged like real delta-v/delta-θ outputs) and GNSS error models |
| `launch_nav/nav.py` | INS mechanisation + error-state EKF (Joseph-form update) |
| `launch_nav/evaluate.py` | Monte Carlo, NEES/NIS, requirement checks |
| `launch_nav/safety.py` | IIP, corridor, decision state machine |
| `launch_nav/telemetry.py` | frame format, CRC-16/CCITT-FALSE, resynchronising stream parser |
| `cpp/afts_core.hpp` | the same safety logic + frame handling, header-only C++17, no heap |
| `firmware/esp32_afts/` | PlatformIO / Arduino-ESP32 firmware |
| `scripts/hil_host.py` | PC side of the hardware test (pyserial), link fault injection |
| `tests/` | physics sanity, bias estimation, Monte Carlo requirements, safety logic, every-bit CRC test, C++/Python parity |

## Design decisions

- **Error-state EKF** instead of a full-state EKF: the error state stays small and
  close to linear while the nominal trajectory is propagated by the INS at full rate.
- **GNSS position error as a Gauss-Markov state.** Real GNSS errors drift slowly
  (atmosphere, multipath). Treated as white noise, the filter averages them away and
  becomes overconfident; with the extra state NEES stays at its expected value.
- **IMU outputs are interval averages** (delta-velocity / dt). Point-sampling the
  specific force made the filter inconsistent at engine cut-off (NIS 41 instead of 4).
- **Debounce of 3 cycles** stops a single bad sample from terminating a good flight;
  its cost is a fixed 0.2 s delay, measured above.
- **Vacuum flat-Earth IIP:** simple and conservative (drag shortens the real impact
  range). A real AFTS uses 3D geodesy, drag, winds and dispersions.

## Limitations (honest list)

- 2D, flat Earth, single stage, no wind; requirements are self-defined, not from RFA or
  any range.
- Loosely coupled fusion only (no pseudoranges); GNSS receiver dynamics limits ignored.
- Single navigation source; a real AFTS uses redundant, independent sources and voting.
- Not yet tested on hardware; RS-422 would need a transceiver on a second UART.
