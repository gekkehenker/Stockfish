// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
// Whether neon.h does the same as the instructions of an x86 processor. Prints one number per instruction, made of its results for the same random
// inputs, so build it for both kinds of processors and compare what they print:
//   clang++ -std=c++20 -O2 -march=native check_neon.cpp -o check_x86 && ./check_x86 > x86.txt
//   clang++ -std=c++20 -O2 -mcpu=native check_neon.cpp -o check_arm && ./check_arm > arm.txt      (or cross-compile, and run it with qemu-aarch64)
#ifdef __aarch64__
#include "neon.h"
#else
#include <immintrin.h>
#ifndef __AVXVNNI__
#define _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32 // the same one, of AVX-512
#endif
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
static uint64_t state = 1;
static uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9, z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
    return z ^ (z >> 31);
}
struct In {
    alignas(32) uint8_t v[3][32];
    __m256i x, y, z, few; // few: small numbers of 64 bits, 0 to 70
    __m128i a, b;
    int n;
    In() {
        for (auto& r : v)
            for (int k = 0; k < 32; k += 8) {
                uint64_t u = next();
                for (int j = 0; j < 8; j++)
                    if (const int e = int(next() % 12); e < 4) u &= ~(255ull << 8 * j), u |= uint64_t(e == 0 ? 0 : e == 1 ? 127 : e == 2 ? 128 : 255) << 8 * j; // edges
                memcpy(r + k, &u, 8);
            }
        if (next() % 2) memcpy(v[1] + next() % 3 * 8, v[0], 8);
        x = _mm256_load_si256((const __m256i*)v[0]), y = _mm256_load_si256((const __m256i*)v[1]), z = _mm256_load_si256((const __m256i*)v[2]);
        few = _mm256_setr_epi64x((long long)(next() % 71), (long long)(next() % 71), (long long)(next() % 71), (long long)(next() % 71));
        a = _mm256_castsi256_si128(x), b = _mm256_castsi256_si128(y), n = int(next() % 40);
    }
};
static uint64_t hash;
static void add(const void* p, size_t n) {
    for (size_t i = 0; i < n; i++) hash = (hash ^ ((const uint8_t*)p)[i]) * 0x100000001B3;
}
static void add(__m256i x) {
    alignas(32) uint8_t v[32];
    _mm256_store_si256((__m256i*)v, x), add(v, 32);
}
static void add(__m128i x) {
    alignas(16) uint8_t v[16];
    _mm_store_si128((__m128i*)v, x), add(v, 16);
}
static void add(long long x) { add(&x, 8); }
static void add(int x) { add((long long)x); }
static void add(unsigned x) { add((long long)x); }
static void add(unsigned long long x) { add((long long)x); }
static void add(unsigned long x) { add((long long)x); }
template <class F> static void test(const char* name, F f) {
    hash = 0xCBF29CE484222325, state = 7;
    for (int i = 0; i < 20000; i++) f(In());
    printf("%-28s %016llx\n", name, (unsigned long long)hash);
}
#define TEST(result) test(#result, [](const In& i) { const auto &x = i.x, &y = i.y, &z = i.z, &few = i.few; const auto &a = i.a, &b = i.b; const int n = i.n; (void)x, (void)y, (void)z, (void)few, (void)a, (void)b, (void)n; add(result); });
#define ONE(name) TEST(_mm256_##name(x))
#define TWO(name) TEST(_mm256_##name(x, y))
int main() {
    ONE(abs_epi8) ONE(abs_epi16) ONE(abs_epi32)
    TWO(and_si256) TWO(andnot_si256) TWO(or_si256) TWO(xor_si256)
    TWO(add_epi8) TWO(add_epi16) TWO(add_epi32) TWO(add_epi64) TWO(sub_epi8) TWO(sub_epi16) TWO(sub_epi32) TWO(sub_epi64)
    TWO(adds_epi16) TWO(subs_epu8) TWO(subs_epu16) TWO(min_epi8) TWO(min_epi16) TWO(min_epi32) TWO(max_epi8) TWO(max_epi16) TWO(max_epi32) TWO(min_epu16)
    TWO(cmpeq_epi8) TWO(cmpeq_epi16) TWO(cmpeq_epi32) TWO(cmpeq_epi64) TWO(cmpgt_epi8) TWO(cmpgt_epi32) TWO(cmpgt_epi64)
    TWO(mullo_epi16) TWO(mullo_epi32) TWO(mulhi_epu16) TWO(madd_epi16) TWO(maddubs_epi16) TWO(sad_epu8) TWO(shuffle_epi8)
    TEST(_mm256_mulhrs_epi16(_mm256_max_epi16(x, _mm256_set1_epi16(-32767)), y))
    TWO(packs_epi16) TWO(packs_epi32) TWO(packus_epi16) TWO(packus_epi32)
    TWO(unpacklo_epi8) TWO(unpackhi_epi8) TWO(unpacklo_epi16) TWO(unpackhi_epi16) TWO(unpacklo_epi32) TWO(unpackhi_epi32) TWO(unpacklo_epi64) TWO(unpackhi_epi64)
    TEST(_mm256_slli_epi16(x, n)) TEST(_mm256_slli_epi32(x, n)) TEST(_mm256_slli_epi64(x, 2 * n)) TEST(_mm256_srli_epi16(x, n)) TEST(_mm256_srli_epi32(x, n)) TEST(_mm256_srli_epi64(x, 2 * n))
    TEST(_mm256_srai_epi16(x, n)) TEST(_mm256_srai_epi32(x, n)) TEST(_mm256_sra_epi16(x, _mm_cvtsi32_si128(n)))
    TEST(_mm256_sllv_epi64(x, few)) TEST(_mm256_srlv_epi64(x, few)) TEST(_mm256_srav_epi32(x, few)) TEST(_mm256_sllv_epi64(x, y)) TEST(_mm256_srav_epi32(x, y))
    TEST(_mm256_permutevar8x32_epi32(x, y)) TEST(_mm256_permute4x64_epi64(x, 0xD8)) TEST(_mm256_permute4x64_epi64(x, 0x4E)) TEST(_mm256_permute4x64_epi64(x, 0x1B))
    TEST(_mm256_permute2x128_si256(x, y, 0x20)) TEST(_mm256_permute2x128_si256(x, y, 0x31)) TEST(_mm256_permute2x128_si256(x, y, 0x81)) TEST(_mm256_blend_epi32(x, y, 0x5A))
    TEST(_mm256_shuffle_epi32(x, 0xB1)) TEST(_mm256_shuffle_epi32(x, 0x1E)) TEST(_mm_shuffle_epi32(a, 0x4E)) TEST(_mm_srli_si128(a, 8)) TEST(_mm_srli_si128(a, 4))
    TEST(_mm256_blendv_epi8(x, y, z)) TEST(_mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(x), _mm256_castsi256_pd(y), _mm256_castsi256_pd(z))))
    TEST(_mm256_movemask_epi8(x)) TEST(_mm256_movemask_ps(_mm256_castsi256_ps(x))) TEST(_mm256_movemask_pd(_mm256_castsi256_pd(x)))
    TEST(_mm256_cvtepu8_epi16(a)) TEST(_mm256_cvtepi8_epi16(a)) TEST(_mm256_cvtepi8_epi32(a)) TEST(_mm256_cvtepu8_epi32(a)) TEST(_mm256_cvtepu8_epi64(a)) TEST(_mm256_cvtepi16_epi32(a)) TEST(_mm256_cvtepu16_epi32(a)) TEST(_mm_cvtepu8_epi16(a))
    TEST(_mm256_inserti128_si256(x, b, 1)) TEST(_mm256_extracti128_si256(x, 1)) TEST(_mm256_set_m128i(a, b)) TEST(_mm256_broadcastsi128_si256(a)) TEST(_mm256_broadcastq_epi64(a))
    TEST(_mm_cvtsi128_si32(a)) TEST(_mm_cvtsi128_si64(a)) TEST(_mm_extract_epi64(a, 1)) TEST(_mm_cvtsi32_si128(n)) TEST(_mm_cvtsi64_si128(n)) TEST(_mm_set_epi64x(n, 3)) TEST(_mm_min_epu8(a, b))
    TEST(_mm_loadl_epi64((const __m128i*)i.v[2])) TEST(_mm256_maskload_epi64((const long long*)i.v[2], x))
    TEST(_mm256_setr_epi8(n, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)) TEST(_mm256_setr_epi32(n, 1, 2, 3, -4, 5, 6, 7))
    TEST(_mm256_dpbusd_avx_epi32(x, y, z))
    TEST((unsigned long long)_pext_u64(uint64_t(_mm_cvtsi128_si64(a)), uint64_t(_mm_cvtsi128_si64(b)))) TEST((unsigned long long)_pdep_u64(uint64_t(_mm_cvtsi128_si64(a)), uint64_t(_mm_cvtsi128_si64(b)))) TEST(_pext_u32(unsigned(n), 0x55)) TEST(_tzcnt_u32(unsigned(n)))
}
