// Host-side parity check: feeds navigation frames through the C++ core.
//   usage: parity_cli corridor.csv frames.bin > decisions.csv
// corridor.csv: t,lo,hi per line.  frames.bin: concatenated 36-byte nav
// frames (may contain corrupted bytes). Output per accepted frame:
//   counter,decision,iip
#include <cstdio>
#include <vector>

#include "afts_core.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s corridor.csv frames.bin\n", argv[0]);
        return 2;
    }
    std::vector<double> t, lo, hi;
    FILE* fc = std::fopen(argv[1], "r");
    if (!fc) return 1;
    double a, b, c;
    while (std::fscanf(fc, "%lf,%lf,%lf", &a, &b, &c) == 3) {
        t.push_back(a); lo.push_back(b); hi.push_back(c);
    }
    std::fclose(fc);

    afts::Corridor cor{t.data(), lo.data(), hi.data(), t.size()};
    afts::SafetyMonitor mon(cor);
    afts::NavReceiver rx;

    FILE* ff = std::fopen(argv[2], "rb");
    if (!ff) return 1;
    int ch;
    afts::NavFrame f{};
    while ((ch = std::fgetc(ff)) != EOF) {
        if (!rx.push(static_cast<uint8_t>(ch), &f)) continue;
        double impact = 0.0;
        const auto d = mon.step(f.t_ms / 1000.0, f.x, f.h, f.vx, f.vh, f.g, f.pos_3sigma, &impact);
        uint8_t out[afts::kDecLen];
        afts::encode_decision(f.counter, f.t_ms, d, static_cast<float>(impact), out);
        std::printf("%u,%d,%.17g\n", f.counter, static_cast<int>(d), impact);
    }
    std::fclose(ff);
    std::fprintf(stderr, "crc_errors=%u\n", rx.crc_errors);
    return 0;
}
