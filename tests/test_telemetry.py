import numpy as np
import pytest

from launch_nav.telemetry import DEC_LEN, NAV_LEN, DecisionFrame, NavFrame, StreamParser, crc16_ccitt


def frame(c=1):
    return NavFrame(c, 12_345, 1000.5, 20_000.25, 150.0, 900.0, 9.74, 3.2)


def test_crc_check_value():
    # Standard check value of CRC-16/CCITT-FALSE
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_frame_lengths():
    assert len(frame().encode()) == NAV_LEN == 36
    assert len(DecisionFrame(1, 2, 0, 1.0).encode()) == DEC_LEN == 16


def test_roundtrip_float32():
    out = StreamParser("nav").feed(frame().encode())
    assert len(out) == 1
    f = out[0]
    assert f.counter == 1 and f.t_ms == 12_345
    assert f.x == pytest.approx(1000.5) and f.h == pytest.approx(20_000.25)


def test_split_across_reads():
    data = b"".join(frame(c).encode() for c in range(5))
    p = StreamParser("nav")
    got = []
    for i in range(0, len(data), 7):          # serial reads split anywhere
        got += p.feed(data[i:i + 7])
    assert [f.counter for f in got] == list(range(5))


def test_garbage_before_frame_is_skipped():
    p = StreamParser("nav")
    got = p.feed(b"\x00\xeb\x12\xeb" + frame().encode())
    assert len(got) == 1 and p.crc_errors == 0


def test_corrupted_frame_rejected_and_stream_recovers():
    a, b, c = (frame(i).encode() for i in (1, 2, 3))
    b = bytearray(b)
    b[10] ^= 0x01                               # single bit flip in payload
    p = StreamParser("nav")
    got = p.feed(a + bytes(b) + c)
    assert [f.counter for f in got] == [1, 3]
    assert p.crc_errors == 1
    assert p.lost_frames == 1                   # counter gap 1 -> 3


def test_every_single_bit_flip_is_detected():
    raw = frame().encode()
    for bit in range(8 * (NAV_LEN - 2)):        # payload bits (not the CRC itself)
        bad = bytearray(raw)
        bad[bit // 8] ^= 1 << (bit % 8)
        assert StreamParser("nav").feed(bytes(bad)) == []


def test_counter_wraps():
    p = StreamParser("nav")
    p.feed(frame(65535).encode())
    p.feed(frame(0).encode())
    assert p.lost_frames == 0


def test_random_noise_produces_no_false_frames():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, 200_000, dtype=np.uint8).tobytes()
    assert StreamParser("nav").feed(noise) == []
