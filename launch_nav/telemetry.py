"""Binary telemetry frames with CRC-16 and a resynchronising stream parser.

Navigation frame (ground -> AFTS box, 36 bytes, big-endian):
    0  u16  sync        0xEB90 (classic PCM telemetry sync pattern)
    2  u16  counter     increments per frame, wraps at 65535
    4  u32  t_ms        time since lift-off [ms]
    8  f32  x, h        position [m]
   16  f32  vx, vh      velocity [m/s]
   24  f32  g           gravity at current altitude [m/s^2]
   28  f32  pos_3sigma  navigation 3-sigma position bound [m]
   32  u16  reserved
   34  u16  crc         CRC-16/CCITT-FALSE over bytes 0..33

Decision frame (AFTS box -> ground, 16 bytes):
    0  u16  sync        0xEB91
    2  u16  counter     echo of the navigation frame counter
    4  u32  t_ms        echo
    8  u8   decision    0 NOMINAL, 1 NAV_INVALID, 2 TERMINATE
    9  u8   reserved
   10  f32  iip         instantaneous impact point [m]
   14  u16  crc
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

SYNC_NAV = 0xEB90
SYNC_DEC = 0xEB91
NAV_FMT = ">HHIffffffH"     # without CRC
DEC_FMT = ">HHIBBf"
NAV_LEN = struct.calcsize(NAV_FMT) + 2   # 36
DEC_LEN = struct.calcsize(DEC_FMT) + 2   # 16


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


@dataclass
class NavFrame:
    counter: int
    t_ms: int
    x: float
    h: float
    vx: float
    vh: float
    g: float
    pos_3sigma: float

    def encode(self) -> bytes:
        body = struct.pack(NAV_FMT, SYNC_NAV, self.counter & 0xFFFF, self.t_ms,
                           self.x, self.h, self.vx, self.vh, self.g, self.pos_3sigma, 0)
        return body + struct.pack(">H", crc16_ccitt(body))


@dataclass
class DecisionFrame:
    counter: int
    t_ms: int
    decision: int
    iip: float

    def encode(self) -> bytes:
        body = struct.pack(DEC_FMT, SYNC_DEC, self.counter & 0xFFFF, self.t_ms,
                           self.decision, 0, self.iip)
        return body + struct.pack(">H", crc16_ccitt(body))


def _decode(buf: bytes, kind: str):
    if kind == "nav":
        sync, ctr, t, x, h, vx, vh, g, s3, _ = struct.unpack(NAV_FMT, buf[:-2])
        return NavFrame(ctr, t, x, h, vx, vh, g, s3)
    sync, ctr, t, dec, _, i = struct.unpack(DEC_FMT, buf[:-2])
    return DecisionFrame(ctr, t, dec, i)


class StreamParser:
    """Byte-stream parser: finds sync, checks CRC, resyncs on errors.

    Feed arbitrary chunks (serial reads split frames anywhere); complete
    valid frames come out. Counts CRC errors and lost frames (counter gaps).
    """

    def __init__(self, kind: str = "nav"):
        self.kind = kind
        self.sync = SYNC_NAV if kind == "nav" else SYNC_DEC
        self.length = NAV_LEN if kind == "nav" else DEC_LEN
        self.buf = bytearray()
        self.crc_errors = 0
        self.lost_frames = 0
        self._last_counter = None

    def feed(self, data: bytes) -> list:
        self.buf.extend(data)
        frames = []
        sync_bytes = self.sync.to_bytes(2, "big")
        while True:
            start = self.buf.find(sync_bytes)
            if start < 0:
                del self.buf[:-1]          # keep last byte: may be half a sync
                break
            if start:
                del self.buf[:start]
            if len(self.buf) < self.length:
                break
            cand = bytes(self.buf[:self.length])
            if crc16_ccitt(cand[:-2]) != int.from_bytes(cand[-2:], "big"):
                self.crc_errors += 1
                del self.buf[:1]           # skip this sync, search again
                continue
            del self.buf[:self.length]
            frame = _decode(cand, self.kind)
            if self._last_counter is not None:
                self.lost_frames += (frame.counter - self._last_counter - 1) & 0xFFFF
            self._last_counter = frame.counter
            frames.append(frame)
        return frames
