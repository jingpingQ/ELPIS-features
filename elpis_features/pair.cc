#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {
uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
int word(const uint8_t* ref, int n, int p, bool reverse) {
    if (p < 5 || p > n - 6 || !(ref[reverse ? p - 1 : p] & 8)) return -1;
    int code = 0;
    for (int j = -5; j <= 2; ++j) {
        int b = ref[reverse ? p - j - 1 : p + j] & 7;
        if (b > 3) return -1;
        code = (code << 2) | (reverse ? 3 - b : b);
    }
    return code;
}
}

extern "C" void pair_count(const uint8_t* ref, int n, const int32_t* start,
                          const int32_t* end, int count, int chrom,
                          const double* widths, uint64_t* raw, uint64_t* hist) {
    for (int i = 0; i < count; ++i) {
        int p = start[i], q = end[i], bp = q - p - 100;
        if (p < 0 || q > n || bp < 0 || bp >= 50) continue;
        int a = word(ref, n, p, false), b = word(ref, n, q, true);
        if (a < 0 || b < 0) continue;
        uint64_t key = (uint64_t(chrom) << 40) | (uint64_t(p) << 8) | uint64_t(bp + 100);
        int half = int(mix(key) & 1);
        int pair = ((a >> 4) & 15) * 16 + ((b >> 4) & 15);
        size_t index = (half * 50 + bp) * 256 + pair;
        ++raw[index];
        double squares = 0;
        for (int j = 0; j < 4; ++j) {
            double d = widths[4*a+j] - widths[4*b+j];
            squares += d*d;
        }
        int bin = int(std::clamp(std::sqrt(squares*.25)*64, 0.0, 255.0));
        ++hist[index*256+bin];
    }
}
