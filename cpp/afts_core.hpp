// AFTS core: impact-point check, decision logic, telemetry frames.
// Header-only C++17, no heap, no exceptions -> runs on the ESP32 and on a PC.
// Must stay algorithmically identical to launch_nav/safety.py and
// launch_nav/telemetry.py (checked by tests/test_cpp_parity.py).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace afts {

constexpr double kMarginMinM = 3000.0;   // documentation only (baked into table)
constexpr int kNConfirm = 3;
constexpr double kNavSigmaMaxM = 100.0;
constexpr double kNavInvalidTimeoutS = 2.0;
constexpr double kDtDecision = 0.1;

enum class Decision : uint8_t { Nominal = 0, NavInvalid = 1, Terminate = 2 };

// ---------------------------------------------------------------- IIP
inline double iip(double x, double h, double vx, double vh, double g) {
    if (h < 0.0) h = 0.0;
    const double t_imp = (vh + std::sqrt(vh * vh + 2.0 * g * h)) / g;
    return x + vx * t_imp;
}

// ----------------------------------------------------------- corridor
struct Corridor {
    const double* t;
    const double* lo;
    const double* hi;
    size_t n;

    // Linear interpolation with clamping, same as numpy.interp.
    static double interp(double x, const double* xp, const double* fp, size_t n) {
        if (x <= xp[0]) return fp[0];
        if (x >= xp[n - 1]) return fp[n - 1];
        size_t a = 0, b = n - 1;                 // binary search: xp[a] <= x < xp[b]
        while (b - a > 1) {
            const size_t m = (a + b) / 2;
            if (xp[m] <= x) a = m; else b = m;
        }
        const double slope = (fp[b] - fp[a]) / (xp[b] - xp[a]);
        return slope * (x - xp[a]) + fp[a];
    }
    double lower(double tq) const { return interp(tq, t, lo, n); }
    double upper(double tq) const { return interp(tq, t, hi, n); }
};

// ------------------------------------------------------------ monitor
class SafetyMonitor {
public:
    explicit SafetyMonitor(const Corridor& c) : cor_(c) {}

    Decision step(double t, double x, double h, double vx, double vh, double g,
                  double pos_3sigma, double* iip_out) {
        const double impact = iip(x, h, vx, vh, g);
        if (iip_out) *iip_out = impact;
        if (state_ == Decision::Terminate) return state_;      // latched
        if (pos_3sigma > kNavSigmaMaxM) {
            invalid_time_ += kDtDecision;
            out_count_ = 0;
            state_ = (invalid_time_ > kNavInvalidTimeoutS + 1e-9) ? Decision::Terminate
                                                                  : Decision::NavInvalid;
            return state_;
        }
        invalid_time_ = 0.0;
        const bool outside = impact < cor_.lower(t) || impact > cor_.upper(t);
        out_count_ = outside ? out_count_ + 1 : 0;
        state_ = (out_count_ >= kNConfirm) ? Decision::Terminate : Decision::Nominal;
        return state_;
    }
    Decision state() const { return state_; }

private:
    Corridor cor_;
    int out_count_ = 0;
    double invalid_time_ = 0.0;
    Decision state_ = Decision::Nominal;
};

// ---------------------------------------------------------- telemetry
constexpr uint16_t kSyncNav = 0xEB90;
constexpr uint16_t kSyncDec = 0xEB91;
constexpr size_t kNavLen = 36;
constexpr size_t kDecLen = 16;

inline uint16_t crc16_ccitt(const uint8_t* d, size_t n, uint16_t crc = 0xFFFF) {
    for (size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint16_t>(d[i]) << 8;
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                                 : static_cast<uint16_t>(crc << 1);
    }
    return crc;
}

inline uint16_t rd_u16(const uint8_t* p) { return static_cast<uint16_t>((p[0] << 8) | p[1]); }
inline uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
inline float rd_f32(const uint8_t* p) {
    const uint32_t u = rd_u32(p);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline void wr_u16(uint8_t* p, uint16_t v) { p[0] = v >> 8; p[1] = v & 0xFF; }
inline void wr_u32(uint8_t* p, uint32_t v) {
    p[0] = v >> 24; p[1] = (v >> 16) & 0xFF; p[2] = (v >> 8) & 0xFF; p[3] = v & 0xFF;
}
inline void wr_f32(uint8_t* p, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    wr_u32(p, u);
}

struct NavFrame {
    uint16_t counter;
    uint32_t t_ms;
    float x, h, vx, vh, g, pos_3sigma;
};

// Returns true if buf (kNavLen bytes) holds a valid navigation frame.
inline bool decode_nav(const uint8_t* buf, NavFrame* f) {
    if (rd_u16(buf) != kSyncNav) return false;
    if (crc16_ccitt(buf, kNavLen - 2) != rd_u16(buf + kNavLen - 2)) return false;
    f->counter = rd_u16(buf + 2);
    f->t_ms = rd_u32(buf + 4);
    f->x = rd_f32(buf + 8);   f->h = rd_f32(buf + 12);
    f->vx = rd_f32(buf + 16); f->vh = rd_f32(buf + 20);
    f->g = rd_f32(buf + 24);  f->pos_3sigma = rd_f32(buf + 28);
    return true;
}

inline void encode_decision(uint16_t counter, uint32_t t_ms, Decision d, float iip_m,
                            uint8_t out[kDecLen]) {
    wr_u16(out, kSyncDec);
    wr_u16(out + 2, counter);
    wr_u32(out + 4, t_ms);
    out[8] = static_cast<uint8_t>(d);
    out[9] = 0;
    wr_f32(out + 10, iip_m);
    wr_u16(out + 14, crc16_ccitt(out, kDecLen - 2));
}

// Byte-wise receiver: push one byte at a time (UART ISR / loop()).
class NavReceiver {
public:
    // Returns true when a complete, CRC-valid frame was assembled.
    bool push(uint8_t byte, NavFrame* out) {
        if (len_ == 0 && byte != 0xEB) return false;
        if (len_ == 1 && byte != 0x90) { len_ = (byte == 0xEB) ? 1 : 0; return false; }
        buf_[len_++] = byte;
        if (len_ < kNavLen) return false;
        if (decode_nav(buf_, out)) { len_ = 0; return true; }
        ++crc_errors;
        // Resync: drop the bad sync and restart at the next sync candidate
        // inside the buffer (same behaviour as the Python StreamParser).
        size_t i = 1;
        while (i < kNavLen) {
            if (buf_[i] == 0xEB && (i + 1 == kNavLen || buf_[i + 1] == 0x90)) break;
            ++i;
        }
        len_ = kNavLen - i;
        std::memmove(buf_, buf_ + i, len_);
        // A complete frame may already be in the buffer (only if len_ == kNavLen,
        // impossible here since i >= 1), so we simply wait for more bytes.
        return false;
    }
    uint32_t crc_errors = 0;

private:
    uint8_t buf_[kNavLen] = {};
    size_t len_ = 0;
};

}  // namespace afts
