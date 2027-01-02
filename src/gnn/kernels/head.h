// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "common.h"
// NNUE-style output head: IN u8 -> L1 (value and square) -> 32 -> 1, one weight set per piece-count bucket (count-1)/4.
// Scales: activations 126, output 126*64 = 8064 per logit. One logit = 400 Stockfish internal units. Every row of the first two
// layers has its own power of two as weight scale (64 or less, 128 at most): long training gives a few rows weights far beyond
// the +-2 that fit at scale 64, and cutting those off cost the 2-billion nets 0.1 to 0.3 in error. The weights of the last layer stay at
// scale 64 but have 16 bits: they reach 4 after 1 billion positions, and 8 bits cut everything above 1.98 off.
// SIGNED: the inputs go from -127 to 127. The weights are then stored +128, because the instruction wants one unsigned factor.
// Every input then has steps of its own, as small as its largest values allow: long training makes most of the values so small that the same
// steps for all of them are too coarse.
// L1 is 16, 32 or 48. DEEP: a third layer of 32 neurons sees the results of the first two, and both the second and the third go into the score.
inline const float* HeadScales = nullptr; // what 1.0 is for every input, if the net file says so. Else 63, and 31.5 for the pawns
template <int IN, bool SIGNED = false, int L1 = 16, bool DEEP = false> struct QHead {
    static constexpr int SUM = NET_ONE * NET_ONE >> ((NET_ONE == 127 ? 7 : 9) - NET_BITS); // 1.0 in the sums that become inputs
    alignas(64) int16_t steps[IN]; // what they are multiplied with for that, 1.0 = 32768
    static constexpr int K = L1 / 16; // registers for the first layer
    alignas(64) int8_t l1[8][IN / 4][4 * L1];
    alignas(64) int32_t l1b[8][L1];
    alignas(64) int8_t l2[8][L1 / 2][128];
    alignas(64) int32_t l2b[8][32];
    alignas(64) int16_t l3[8][32];
    int32_t l3b[8];
    alignas(64) int32_t s1[8][L1];
    alignas(64) int32_t s2[8][32];
    // the shift from lo to hi with the smallest squared rounding and clipping error for n weights at scale k << shift
    static int bestShift(const float* w, int n, float k, int lo, int hi) {
        int best = lo;
        double least = 1e300;
        for (int s = lo; s <= hi; s++) {
            const float q = k * (1 << s);
            double e = 0;
            for (int i = 0; i < n; i++) {
                const double d = w[i] - q8(w[i], q) / q;
                e += d * d;
            }
            if (e < least) least = e, best = s;
        }
        return best;
    }
    // xs: scale of the inputs. The first "half" inputs of each side come in at half that scale
    void load(const float*& f, float xs, int shift, int half = 0) {
        float times[IN]; // what the steps of an input are larger than 1 / xs
        for (int i = 0; i < IN; i++) {
            times[i] = SIGNED && HeadScales ? xs / HeadScales[i] : i % (IN / 2) < half ? 2 : 1;
            steps[i] = int16_t(std::lrintf(std::min(32767.f, 32768.f * xs / (times[i] * SUM))));
        }
        const float* aw = f;
        f += 8L * L1 * IN;
        const float* ab = f;
        f += 8 * L1;
        const float* bw = f;
        f += 256 * 2 * L1;
        const float* bb = f;
        f += 256;
        const float* cw = f;
        f += 256;
        const float* cb = f;
        f += 8;
        for (int B = 0; B < 8; B++) {
            for (int o = 0; o < L1; o++) {
                float row[IN];
                for (int i = 0; i < IN; i++) row[i] = aw[(B * L1 + o) * (long)IN + i] * times[i];
                const int s = bestShift(row, IN, 126.f / xs, 0, shift + 1);
                const float ws = 126.f * (1 << s) / xs;
                s1[B][o] = s;
                l1b[B][o] = std::lrintf(ab[B * L1 + o] * 126 * (1 << s)) + (NET_ROUND & 1 ? 1 << s >> 1 : 0);
                for (int i = 0; i < IN; i++) l1[B][i / 4][o * 4 + i % 4] = q8(row[i], ws);
            }
            for (int o = 0; o < 32; o++) {
                const float* row = bw + (B * 32 + o) * 2 * L1;
                const int s = s2[B][o] = bestShift(row, 2 * L1, 1, 0, 7);
                l2b[B][o] = std::lrintf(bb[B * 32 + o] * 126 * (1 << s)) + (NET_ROUND & 2 ? 1 << s >> 1 : 0);
                for (int i = 0; i < 2 * L1; i++) l2[B][i / 4][o * 4 + i % 4] = q8(row[i], 1 << s);
                l3[B][o] = q16(cw[B * 32 + o], 64);
            }
            l3b[B] = std::lrintf(cb[B] * 8064);
            if (SIGNED)
                for (auto& row : l1[B])
                    for (auto& w : row) w = int8_t(w ^ 0x80);
        }
    }
    // Weights straight from the first layer to the score. Its results are in 1/126, the score in 1/8064, so 1.0 = 64, and 6 more bits
    alignas(64) int32_t dw[8][L1];
    void loadDirect(const float* f) {
        for (int B = 0; B < 8; B++)
            for (int o = 0; o < L1; o++) dw[B][o] = std::lrintf(f[B * L1 + o] * 4096);
    }
    static constexpr int MORE = DEEP ? 32 + 2 * L1 : 0; // inputs of the third layer
    alignas(64) int8_t l4[8][MORE / 4][128];
    alignas(64) int32_t l4b[8][32], s4[8][32];
    alignas(64) int16_t l5[8][32];
    void loadDeep(const float* f) {
        const float *w = f, *b = w + 256 * MORE, *c = b + 256;
        for (int B = 0; B < 8; B++)
            for (int o = 0; o < 32; o++) {
                const float* row = w + (B * 32 + o) * MORE;
                const int s = s4[B][o] = bestShift(row, MORE, 1, 0, 7);
                l4b[B][o] = std::lrintf(b[B * 32 + o] * 126 * (1 << s)) + (NET_ROUND & 2 ? 1 << s >> 1 : 0);
                for (int i = 0; i < MORE; i++) l4[B][i / 4][o * 4 + i % 4] = q8(row[i], 1 << s);
                l5[B][o] = q16(c[B * 32 + o], 64);
            }
    }
    // 32 results of a layer times the 16-bit weights of the last one, as eight sums
    static inline __m256i last(__m256i v, const int16_t* w) {
        return _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)), _mm256_load_si256((const __m256i*)w)),
                                _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)), _mm256_load_si256((const __m256i*)w + 1)));
    }
    template <bool DIRECT = false> inline int32_t run(const uint8_t* x, int B) const {
        const __m512i z = _mm512_setzero_si512(), mx = _mm512_set1_epi32(126);
        // Input dwords that are not zero, then four at a time into registers of their own: one register for all of them would make
        // every product wait for the one before it.
        alignas(64) int32_t at[IN / 4 + 16];
        int n = 0;
        const __m512i step = _mm512_set1_epi32(16);
        __m512i id = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512i all = z; // sum of the inputs, which every neuron gets 128 times too much
        for (int i = 0; i < IN; i += 64) {
            const __m512i v = _mm512_load_si512(x + i);
            if (SIGNED) all = _mm512_dpbusd_epi32(all, _mm512_set1_epi8(1), v);
            const __mmask16 nz = _mm512_test_epi32_mask(v, v);
            _mm512_storeu_si512(at + n, _mm512_maskz_compress_epi32(nz, id));
            n += __builtin_popcount(nz);
            id = _mm512_add_epi32(id, step);
        }
        __m512i a[4][K];
        for (int k = 0; k < K; k++) {
            a[0][k] = _mm512_load_si512(l1b[B] + 16 * k);
            a[1][k] = SIGNED ? _mm512_set1_epi32(-128 * _mm512_reduce_add_epi32(all)) : z;
            a[2][k] = a[3][k] = z;
        }
        auto add = [&](int t, int i) {
            const __m512i v = _mm512_set1_epi32(((const int32_t*)x)[i]);
            for (int k = 0; k < K; k++) {
                const __m512i w = _mm512_load_si512(l1[B][i] + 64 * k);
                a[t][k] = SIGNED ? _mm512_dpbusd_epi32(a[t][k], w, v) : _mm512_dpbusd_epi32(a[t][k], v, w);
            }
        };
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            add(0, at[i]);
            add(1, at[i + 1]);
            add(2, at[i + 2]);
            add(3, at[i + 3]);
        }
        for (; i < n; i++) add(0, at[i]);
        alignas(64) uint8_t y[2 * L1];
        __m512i direct = z;
        for (int k = 0; k < K; k++) {
            const __m512i t = _mm512_add_epi32(_mm512_add_epi32(a[0][k], a[1][k]), _mm512_add_epi32(a[2][k], a[3][k])),
                          s = _mm512_srav_epi32(t, _mm512_load_si512(s1[B] + 16 * k)), h = _mm512_min_epi32(_mm512_max_epi32(s, z), mx),
                          ab = _mm512_min_epi32(_mm512_abs_epi32(s), mx),
                          h2 = _mm512_srli_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_mullo_epi32(ab, ab), _mm512_set1_epi32(130)), _mm512_set1_epi32(NET_ROUND & 4 ? 1 << 13 : 0)), 14);
            _mm_store_si128((__m128i*)(y + 16 * k), _mm512_cvtepi32_epi8(h));
            _mm_store_si128((__m128i*)(y + L1 + 16 * k), _mm512_cvtepi32_epi8(h2));
            if (DIRECT) direct = _mm512_add_epi32(direct, _mm512_mullo_epi32(s, _mm512_load_si512(dw[B] + 16 * k)));
        }
        __m512i b0 = _mm512_load_si512(l2b[B]), b1 = _mm512_load_si512(l2b[B] + 16), c0 = z, c1 = z;
        for (int i = 0; i < L1 / 2; i += 2) {
            const __m512i v = _mm512_set1_epi32(((int32_t*)y)[i]), w = _mm512_set1_epi32(((int32_t*)y)[i + 1]);
            b0 = _mm512_dpbusd_epi32(b0, v, _mm512_load_si512(l2[B][i]));
            b1 = _mm512_dpbusd_epi32(b1, v, _mm512_load_si512(l2[B][i] + 64));
            c0 = _mm512_dpbusd_epi32(c0, w, _mm512_load_si512(l2[B][i + 1]));
            c1 = _mm512_dpbusd_epi32(c1, w, _mm512_load_si512(l2[B][i + 1] + 64));
        }
        b0 = _mm512_add_epi32(b0, c0);
        b1 = _mm512_add_epi32(b1, c1);
        auto cl = [&](__m512i t, const int32_t* s) {
            return _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_max_epi32(_mm512_srav_epi32(t, _mm512_load_si512(s)), z), mx));
        };
        const __m256i second = _mm256_set_m128i(cl(b1, s2[B] + 16), cl(b0, s2[B]));
        __m256i r = last(second, l3[B]);
        if constexpr (DEEP) {
            alignas(64) int32_t x4[MORE / 4 + 8]; // the results of the first layer do not have to wait for the second one
            memcpy(x4 + 8, y, 2 * L1);
            __m512i e[4][2] = {{_mm512_load_si512(l4b[B]), _mm512_load_si512(l4b[B] + 16)}, {z, z}, {z, z}, {z, z}};
            const auto add4 = [&](int t, int i, __m512i v) {
                for (int k = 0; k < 2; k++) e[t][k] = _mm512_dpbusd_epi32(e[t][k], v, _mm512_load_si512(l4[B][i] + 64 * k));
            };
            for (int i = 8; i < MORE / 4; i++) add4(i & 3, i, _mm512_set1_epi32(x4[i]));
            const __m512i wide = _mm512_castsi256_si512(second);
            for (int i = 0; i < 8; i++) add4(i & 3, i, _mm512_permutexvar_epi32(_mm512_set1_epi32(i), wide));
            for (int k = 0; k < 2; k++) e[0][k] = _mm512_add_epi32(_mm512_add_epi32(e[0][k], e[1][k]), _mm512_add_epi32(e[2][k], e[3][k]));
            r = _mm256_add_epi32(r, last(_mm256_set_m128i(cl(e[0][1], s4[B] + 16), cl(e[0][0], s4[B])), l5[B]));
        }
        alignas(32) int32_t t[8];
        _mm256_store_si256((__m256i*)t, r);
        int32_t o = l3b[B];
        if (DIRECT) o += _mm512_reduce_add_epi32(direct) >> 6;
        for (int q : t) o += q;
        return o;
    }
};
