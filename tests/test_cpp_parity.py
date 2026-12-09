"""The C++ core (runs on the ESP32) must decide exactly like Python."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from launch_nav.safety import SafetyMonitor, build_corridor
from launch_nav.telemetry import StreamParser
from launch_nav.trajectory import Failure, simulate
from scripts.gen_corridor import write_csv
from scripts.hil_host import make_frames

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("g++") or shutil.which("clang++")


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    if CXX is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path_factory.mktemp("bin") / "parity_cli"
    subprocess.run([CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                    str(ROOT / "cpp" / "parity_cli.cpp"), "-o", str(exe)], check=True)
    return exe


@pytest.mark.parametrize("failure,corrupt", [(None, 0.0), (Failure(50, 5), 0.0),
                                             (Failure(30, -3), 2e-3)])
def test_cpp_matches_python(cli, tmp_path, failure, corrupt):
    corridor = build_corridor(simulate())
    write_csv(corridor, tmp_path / "corridor.csv")

    raw = b"".join(f.encode() for f in make_frames(failure, seed=7))
    if corrupt:
        rng = np.random.default_rng(1)
        b = np.frombuffer(raw, dtype=np.uint8).copy()
        hit = rng.random(len(b)) < corrupt
        b[hit] ^= 0xFF
        raw = b.tobytes()
    (tmp_path / "frames.bin").write_bytes(raw)

    # Python reference over the same byte stream
    parser, mon, py = StreamParser("nav"), SafetyMonitor(corridor), []
    for f in parser.feed(raw):
        d, i = mon.step(f.t_ms / 1000.0, f.x, f.h, f.vx, f.vh, f.g, f.pos_3sigma)
        py.append((f.counter, int(d), i))

    out = subprocess.run([str(cli), str(tmp_path / "corridor.csv"), str(tmp_path / "frames.bin")],
                         check=True, capture_output=True, text=True).stdout
    cpp = [(int(c), int(d), float(i)) for c, d, i in (ln.split(",") for ln in out.split())]

    assert [c for c, _, _ in cpp] == [c for c, _, _ in py]          # same frames accepted
    assert [d for _, d, _ in cpp] == [d for _, d, _ in py]          # same decisions
    np.testing.assert_allclose([i for *_, i in cpp], [i for *_, i in py], rtol=1e-12)
    if failure is not None:
        assert 2 in [d for _, d, _ in cpp]
