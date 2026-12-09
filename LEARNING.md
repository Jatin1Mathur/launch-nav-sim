# LEARNING.md: how this project works and what to know for an interview

Work through it in order. Each part ends with questions: answer them in your own
words, out loud, before an interview. If you can't, re-read the code named there.

---

## 0. The big picture

During a launch the **range** must know where the rocket is (range tracking) and
must be able to end the flight if it threatens people (flight safety). RFA's RTS uses
onboard **GNSS + inertial** navigation sent to the ground by **telemetry**; the next
step is an **AFTS** that decides onboard by itself.

This repo models that chain:

```
truth (physics) -> sensors (GNSS, IMU) -> EKF -> nav state -> telemetry frame -> AFTS decision
```

---

## 1. Trajectory (`launch_nav/trajectory.py`)

State `y = [x, h, vx, vh, m]`. Forces: thrust (along the body axis), drag
`½ ρ v² Cd A` (against velocity), gravity `g0 (R/(R+h))²`.

- **Gravity turn:** after a small pitch program the thrust follows the velocity
  vector, so gravity bends the path without needing an angle of attack (low loads).
- **Burnout:** mass flow and thrust stop; the vehicle coasts ballistically.
- **Failure:** stuck thrust-vector-control actuator → constant pitch rate.
- `solve_ivp` integrates each segment separately (failure onset, burnout) because the
  equations change there; a ground-hit event stops crashed runs.

Questions
1. Why does a gravity turn reduce structural loads?
2. Why integrate in segments instead of one call?
3. T/W at lift-off is 2.7. What happens with T/W < 1?

---

## 2. Sensors (`launch_nav/sensors.py`)

**Accelerometers measure specific force, not acceleration:** `f = a − g`. On the pad
they read +1 g upward; in free fall they read 0. That is why the INS must add a
gravity model back in.

IMU error model per run: turn-on bias + bias random walk + white noise.
`f_meas = Rᵀ(θ)(a − g) + b_a + n_a`, `ω_meas = θ̇ + b_g + n_g`.

The IMU outputs **interval averages** (like the delta-v / delta-θ of real IMUs).
Without that, engine cut-off (a 26 m/s² step) broke filter consistency.

GNSS: position = truth + **slow correlated error** (first-order Gauss-Markov, τ = 100 s)
+ white noise; velocity (Doppler) is much more accurate (0.1 m/s). A 10 s outage at
45–55 s.

Questions
1. What does an accelerometer read on the pad, in free fall, and at burnout?
2. Why is GNSS velocity more accurate than GNSS position?
3. Real receivers have velocity/altitude limits (export rules). Why does that matter
   for a launcher?

---

## 3. INS + error-state EKF (`launch_nav/nav.py`)

**INS mechanisation** (100 Hz):
`θ += (ω − b_g)dt`, `a = R(θ)(f − b_a) + g`, `v += a dt`, `p += v dt + ½ a dt²`.
Alone it drifts: a bias error `δb` gives position error `½ δb t²`; an attitude error
`δθ` tilts a 50 m/s² thrust → `50·δθ` acceleration error. (INS-only: 671 m at 55 s.)

**Error state** `δx = [δp, δv, δθ, δb_a, δb_g, δb_gnss]` (10 states).
Linearised dynamics: `δṗ = δv`, `δv̇ = ∂R/∂θ·f·δθ − R δb_a + (gravity gradient)`,
`δθ̇ = −δb_g`, biases random walk, GNSS error Gauss-Markov.

**Predict:** `P = Φ P Φᵀ + Q`, `Φ ≈ I + F dt`.
**Update** with GNSS: `z = [p_gnss − (p + b_gnss), v_gnss − v]`,
`K = P Hᵀ S⁻¹`, Joseph form `P = (I−KH)P(I−KH)ᵀ + KRKᵀ` (stays symmetric
positive-definite), then inject `δx` into the nominal state and reset `δx = 0`.

**Observability:** attitude and accel bias become observable because thrust gives a
large specific force; in the coast phase (f ≈ 0) attitude is weakly observable.

Questions
1. Why an *error-state* filter instead of putting p, v, θ directly in the EKF?
2. Why is the Joseph form used?
3. Why did the filter need the GNSS-error state? What happened without it?
4. During the outage the 3σ grows (plot). Which error source dominates?

---

## 4. Is the filter honest? NEES and NIS (`launch_nav/evaluate.py`)

A filter can be accurate but **overconfident** (its P is too small), which is dangerous:
a safety decision would trust it too much.

- **NEES** `eᵀP⁻¹e` (needs truth): average should equal the state dimension (5 for
  p, v, θ). With N runs, `N·NEES ~ χ²(5N)` → 95 % interval [4.40, 5.64] for N = 100.
- **NIS** `νᵀS⁻¹ν` (no truth needed, usable in flight): should average the
  measurement dimension (4).

Result: NEES 5.04, NIS 4.00 → consistent.

Questions
1. NEES of 15 instead of 5: what does it mean and what would you change?
2. Which of NEES/NIS can you monitor on the real vehicle, and why?

---

## 5. Instantaneous impact point and the decision (`launch_nav/safety.py`)

IIP = where the vehicle lands if thrust stops now. Vacuum, flat Earth:
`t = (v_h + √(v_h² + 2gh))/g`, `x_imp = x + v_x t`.

Corridor = nominal IIP ± max(3 km, 20 %). Decision at 10 Hz:
- IIP outside for **3 consecutive cycles** → TERMINATE (latched).
- navigation 3σ > 100 m → NAV_INVALID; for > 2 s → TERMINATE.

Results: 0/100 false terminations, 78/78 exits caught, 0.2–0.3 s after the true exit.

Questions
1. Why debounce? What does it cost? How would you choose N?
2. Why is a vacuum IIP conservative?
3. Why terminate on *loss* of valid navigation instead of continuing?
4. How would a real AFTS avoid a single navigation source? (redundancy, voting)

---

## 6. Telemetry and the hardware test (`launch_nav/telemetry.py`, `cpp/`, `firmware/`)

Frame: sync `0xEB90`, counter, time, state, CRC-16/CCITT-FALSE. The counter detects
lost frames; the CRC detects corruption (the test flips every single bit: all caught).
The parser resynchronises after garbage.

The same logic exists in Python and in header-only C++17 (no heap, no exceptions).
`tests/test_cpp_parity.py` feeds identical byte streams (including corrupted bytes)
to both and requires identical accepted frames, decisions and IIP.

Hardware: `scripts/hil_host.py` streams frames over pyserial to the ESP32 and measures
round-trip latency. **Next step: run it on a real board** and report the latency.

Questions
1. What can CRC-16 detect, and what can't it?
2. Why keep Python and C++ in sync with a parity test instead of trusting both?
3. RS-422 vs. UART at 3.3 V: why do rockets use differential lines?
4. What would you measure first when the ESP32 arrives?

---

## 7. Interview one-liners

- "I built a 10-state error-state EKF for GNSS/IMU on a launch trajectory; over 100 Monte
  Carlo runs the 99.7 % position error is 1.7 m and NEES is 5.0, so it is consistent."
- "I found the filter was overconfident at engine cut-off and with correlated GNSS
  errors, and fixed both: interval-averaged IMU outputs and a Gauss-Markov error state."
- "The impact-point check terminated all 78 corridor exits within 0.3 s with no false
  terminations in 100 nominal flights."
- "The C++ decision core is bit-exact with Python, including on corrupted telemetry."
