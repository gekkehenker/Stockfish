// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// The AVX-512 instructions that the kernels use, for processors without them. Included by common.h if the compiler has no AVX-512, for
// example with -march=haswell, or with -march=alderlake (that has the VNNI instruction for 256 bits, which makes the read-out faster).
// Every function gives exactly the same bits as the real instruction, so a net has the same scores and an engine searches the same nodes.
// check_avx2.cpp compares each of them with the real one, on a processor with AVX-512.
// A new instruction in the kernels gives a compile error in an AVX2 build: write it here, and its test there.
#ifndef __AVX2__
#error "The nets need at least AVX2"
#endif
#if (!defined(__BMI2__) && !defined(__aarch64__)) || !defined(__LZCNT__) || !defined(__POPCNT__)
#error "The nets need BMI2, LZCNT and POPCNT, build with -march=haswell or later"
#endif
#include <cstdint>
#include <cstring>
#ifndef __aarch64__
#include <immintrin.h>
#endif

namespace avx2 {
#define INLINE static inline __attribute__((always_inline))
struct V { // 512 bits
    __m256i a, b; // the lower and the upper half
};
// ---- the same instruction on both halves
#define BOTH1(name) INLINE V name(V x) { return {_mm256_##name(x.a), _mm256_##name(x.b)}; }
#define BOTH2(name) INLINE V name(V x, V y) { return {_mm256_##name(x.a, y.a), _mm256_##name(x.b, y.b)}; }
#define SHIFT(name) INLINE V name(V x, unsigned n) { return {_mm256_##name(x.a, int(n)), _mm256_##name(x.b, int(n))}; }
#define BITS(name) INLINE V name##_si512(V x, V y) { return {_mm256_##name##_si256(x.a, y.a), _mm256_##name##_si256(x.b, y.b)}; }
#define SET1(name, type, real) INLINE V name(type x) { const __m256i v = real(x); return {v, v}; }
BOTH1(abs_epi8) BOTH1(abs_epi32)
BOTH2(add_epi8) BOTH2(add_epi16) BOTH2(add_epi32) BOTH2(add_epi64) BOTH2(adds_epi16)
BOTH2(sub_epi8) BOTH2(sub_epi16) BOTH2(sub_epi32) BOTH2(sub_epi64) BOTH2(subs_epu8)
BOTH2(min_epi16) BOTH2(min_epi32) BOTH2(max_epi16) BOTH2(max_epi32)
BOTH2(mullo_epi16) BOTH2(mullo_epi32) BOTH2(mulhrs_epi16) BOTH2(maddubs_epi16) BOTH2(sllv_epi64) BOTH2(srav_epi32)
BOTH2(packs_epi16) BOTH2(packs_epi32) BOTH2(packus_epi16)
BOTH2(unpacklo_epi8) BOTH2(unpackhi_epi8) BOTH2(unpacklo_epi16) BOTH2(unpackhi_epi16)
BOTH2(unpacklo_epi32) BOTH2(unpackhi_epi32) BOTH2(unpacklo_epi64) BOTH2(unpackhi_epi64)
SHIFT(slli_epi16) SHIFT(slli_epi32) SHIFT(srli_epi16) SHIFT(srli_epi32) SHIFT(srai_epi16) SHIFT(srai_epi32)
BITS(and) BITS(andnot) BITS(or) BITS(xor)
SET1(set1_epi8, char, _mm256_set1_epi8) SET1(set1_epi16, short, _mm256_set1_epi16) SET1(set1_epi32, int, _mm256_set1_epi32) SET1(set1_epi64, long long, _mm256_set1_epi64x)
#undef BOTH1
#undef BOTH2
#undef SHIFT
#undef BITS
#undef SET1
INLINE V setzero_si512() { return {_mm256_setzero_si256(), _mm256_setzero_si256()}; }
INLINE V setr_epi64(long long a, long long b, long long c, long long d, long long e, long long f, long long g, long long h) { return {_mm256_setr_epi64x(a, b, c, d), _mm256_setr_epi64x(e, f, g, h)}; }
INLINE V setr_epi32(int a, int b, int c, int d, int e, int f, int g, int h, int i, int j, int k, int l, int m, int n, int o, int p) {
    return {_mm256_setr_epi32(a, b, c, d, e, f, g, h), _mm256_setr_epi32(i, j, k, l, m, n, o, p)};
}
// ---- memory
INLINE V load_si512(const void* p) { return {_mm256_load_si256((const __m256i*)p), _mm256_load_si256((const __m256i*)p + 1)}; }
INLINE V loadu_si512(const void* p) { return {_mm256_loadu_si256((const __m256i*)p), _mm256_loadu_si256((const __m256i*)p + 1)}; }
INLINE void store_si512(void* p, V x) { _mm256_store_si256((__m256i*)p, x.a), _mm256_store_si256((__m256i*)p + 1, x.b); }
INLINE void storeu_si512(void* p, V x) { _mm256_storeu_si256((__m256i*)p, x.a), _mm256_storeu_si256((__m256i*)p + 1, x.b); }
// ---- masks: from vectors to bits and back
INLINE uint64_t bits8(V x) { return uint32_t(_mm256_movemask_epi8(x.a)) | uint64_t(uint32_t(_mm256_movemask_epi8(x.b))) << 32; }
INLINE uint32_t bits16(V x) { return uint32_t(_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(x.a, x.b), 0xD8))); }
INLINE uint32_t bits32(V x) { return uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(x.a)) | _mm256_movemask_ps(_mm256_castsi256_ps(x.b)) << 8); }
INLINE uint32_t bits64(V x) { return uint32_t(_mm256_movemask_pd(_mm256_castsi256_pd(x.a)) | _mm256_movemask_pd(_mm256_castsi256_pd(x.b)) << 4); }
INLINE V lanes64(uint32_t k) { // all ones where the bit is set
    const __m256i v = _mm256_set1_epi64x(k), a = _mm256_setr_epi64x(1, 2, 4, 8), b = _mm256_setr_epi64x(16, 32, 64, 128);
    return {_mm256_cmpeq_epi64(_mm256_and_si256(v, a), a), _mm256_cmpeq_epi64(_mm256_and_si256(v, b), b)};
}
INLINE V lanes32(uint32_t k) {
    const __m256i v = _mm256_set1_epi32(int(k)), a = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128), b = _mm256_slli_epi32(a, 8);
    return {_mm256_cmpeq_epi32(_mm256_and_si256(v, a), a), _mm256_cmpeq_epi32(_mm256_and_si256(v, b), b)};
}
INLINE __m256i half16(uint32_t k) {
    const __m256i one = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, short(0x8000));
    return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(short(k)), one), one);
}
INLINE V lanes16(uint32_t k) { return {half16(k), half16(k >> 16)}; }
INLINE __m256i half8(uint32_t k) {
    const __m256i one = _mm256_set1_epi64x((long long)0x8040201008040201ull), at = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(int(k)), at), one), one);
}
INLINE V lanes8(uint64_t k) { return {half8(uint32_t(k)), half8(uint32_t(k >> 32))}; }
INLINE V pick(V k, V x, V y) { return {_mm256_blendv_epi8(y.a, x.a, k.a), _mm256_blendv_epi8(y.b, x.b, k.b)}; } // x where k is set, else y
#define ZERO(type, x) V{_mm256_cmpeq_##type(x.a, _mm256_setzero_si256()), _mm256_cmpeq_##type(x.b, _mm256_setzero_si256())}
INLINE __mmask64 cmpeq_epi8_mask(V x, V y) { return bits8({_mm256_cmpeq_epi8(x.a, y.a), _mm256_cmpeq_epi8(x.b, y.b)}); }
INLINE __mmask64 cmpneq_epi8_mask(V x, V y) { return ~cmpeq_epi8_mask(x, y); }
INLINE __mmask64 test_epi8_mask(V x, V y) { const V v = and_si512(x, y); return ~bits8(ZERO(epi8, v)); }
INLINE __mmask32 test_epi16_mask(V x, V y) { const V v = and_si512(x, y); return ~bits16(ZERO(epi16, v)); }
INLINE __mmask16 test_epi32_mask(V x, V y) { const V v = and_si512(x, y); return __mmask16(~bits32(ZERO(epi32, v))); }
INLINE __mmask8 test_epi64_mask(V x, V y) { const V v = and_si512(x, y); return __mmask8(~bits64(ZERO(epi64, v))); }
#undef ZERO
INLINE __mmask8 mask_cmple_epi64_mask(__mmask8 k, V x, V y) { return __mmask8(k & ~bits64({_mm256_cmpgt_epi64(x.a, y.a), _mm256_cmpgt_epi64(x.b, y.b)})); }
INLINE __mmask8 mask_cmpge_epi64_mask(__mmask8 k, V x, V y) { return mask_cmple_epi64_mask(k, y, x); }
INLINE V mask_mov_epi32(V other, __mmask16 k, V x) { return pick(lanes32(k), x, other); }
INLINE V mask_blend_epi16(__mmask32 k, V x, V y) { return pick(lanes16(k), y, x); }
INLINE V mask_add_epi16(V other, __mmask32 k, V x, V y) { return pick(lanes16(k), add_epi16(x, y), other); }
INLINE V mask_sub_epi16(V other, __mmask32 k, V x, V y) { return pick(lanes16(k), sub_epi16(x, y), other); }
INLINE V mask_sub_epi8(V other, __mmask64 k, V x, V y) { return pick(lanes8(k), sub_epi8(x, y), other); }
INLINE V mask_sub_epi64(V other, __mmask8 k, V x, V y) { return pick(lanes64(k), sub_epi64(x, y), other); }
INLINE V mask_andnot_epi64(V other, __mmask8 k, V x, V y) { return pick(lanes64(k), andnot_si512(x, y), other); }
INLINE V mask_set1_epi64(V other, __mmask8 k, long long x) { return pick(lanes64(k), set1_epi64(x), other); }
INLINE V mask_srlv_epi64(V other, __mmask8 k, V x, V n) { return pick(lanes64(k), {_mm256_srlv_epi64(x.a, n.a), _mm256_srlv_epi64(x.b, n.b)}, other); }
INLINE V maskz_mov_epi64(__mmask8 k, V x) { return and_si512(lanes64(k), x); }
INLINE V maskz_and_epi64(__mmask8 k, V x, V y) { return and_si512(lanes64(k), and_si512(x, y)); }
INLINE V maskz_andnot_epi64(__mmask8 k, V x, V y) { return and_si512(lanes64(k), andnot_si512(x, y)); }
INLINE V maskz_set1_epi64(__mmask8 k, long long x) { return and_si512(lanes64(k), set1_epi64(x)); }
INLINE V maskz_loadu_epi64(__mmask8 k, const void* p) { // does not touch what is left out
    const V m = lanes64(k);
    return {_mm256_maskload_epi64((const long long*)p, m.a), _mm256_maskload_epi64((const long long*)p + 4, m.b)};
}
INLINE V maskz_load_epi64(__mmask8 k, const void* p) { return maskz_loadu_epi64(k, p); }
// ---- parts of a vector, and all of it together
INLINE __m256i castsi512_si256(V x) { return x.a; }
INLINE __m128i castsi512_si128(V x) { return _mm256_castsi256_si128(x.a); }
INLINE V castsi256_si512(__m256i x) { return {x, _mm256_setzero_si256()}; }
INLINE __m256i extracti64x4_epi64(V x, int i) { return i & 1 ? x.b : x.a; }
INLINE V inserti64x4(V x, __m256i y, int i) { return i & 1 ? V{x.a, y} : V{y, x.b}; }
INLINE __m128i quarter(V x, int i) {
    const __m256i h = i & 2 ? x.b : x.a;
    return i & 1 ? _mm256_extracti128_si256(h, 1) : _mm256_castsi256_si128(h);
}
INLINE V shuffle_i64x2(V x, V y, int i) { return {_mm256_set_m128i(quarter(x, i >> 2), quarter(x, i)), _mm256_set_m128i(quarter(y, i >> 6), quarter(y, i >> 4))}; }
INLINE V shuffle_i32x4(V x, V y, int i) { return shuffle_i64x2(x, y, i); }
INLINE long long reduce_or_epi64(V x) {
    const __m256i h = _mm256_or_si256(x.a, x.b);
    const __m128i q = _mm_or_si128(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    return _mm_cvtsi128_si64(_mm_or_si128(q, _mm_unpackhi_epi64(q, q)));
}
INLINE long long mask_reduce_or_epi64(__mmask8 k, V x) { return reduce_or_epi64(maskz_mov_epi64(k, x)); }
INLINE int reduce_add_epi32(V x) {
    const __m256i h = _mm256_add_epi32(x.a, x.b);
    const __m128i q = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), d = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(d, _mm_shuffle_epi32(d, 0xB1)));
}
// ---- wider and narrower numbers
INLINE V cvtepi8_epi16(__m256i x) { return {_mm256_cvtepi8_epi16(_mm256_castsi256_si128(x)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1))}; }
INLINE V cvtepu8_epi16(__m256i x) { return {_mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x, 1))}; }
INLINE V cvtepi8_epi32(__m128i x) { return {_mm256_cvtepi8_epi32(x), _mm256_cvtepi8_epi32(_mm_srli_si128(x, 8))}; }
INLINE V cvtepu8_epi32(__m128i x) { return {_mm256_cvtepu8_epi32(x), _mm256_cvtepu8_epi32(_mm_srli_si128(x, 8))}; }
INLINE V cvtepu8_epi64(__m128i x) { return {_mm256_cvtepu8_epi64(x), _mm256_cvtepu8_epi64(_mm_srli_si128(x, 4))}; }
INLINE __m256i cvtepi16_epi8(V x) {
    const __m256i low = _mm256_set1_epi16(255);
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(x.a, low), _mm256_and_si256(x.b, low)), 0xD8);
}
INLINE __m128i cvtepi32_epi8(V x) {
    const __m256i low = _mm256_set1_epi32(255), w = _mm256_packus_epi32(_mm256_and_si256(x.a, low), _mm256_and_si256(x.b, low)); // quarters 0 2 1 3
    const __m128i b = _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));                              // 32 bits of the quarters 0 2 1 3
    return _mm_shuffle_epi32(b, 0xD8);
}
INLINE __m128i cvtepi64_epi8(V x) { // the upper half of the result is zero
    const __m256i at = _mm256_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i a = _mm256_shuffle_epi8(x.a, at), b = _mm256_shuffle_epi8(x.b, at);
    return _mm_unpacklo_epi32(_mm_or_si128(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)), _mm_or_si128(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)));
}
// ---- one element from anywhere for every place. The compiler works out the constant ones
INLINE __m256i from32(__m256i at, V x) { // eight numbers of 32 bits
    return _mm256_blendv_epi8(_mm256_permutevar8x32_epi32(x.a, at), _mm256_permutevar8x32_epi32(x.b, at), _mm256_srai_epi32(_mm256_slli_epi32(at, 28), 31));
}
INLINE __m256i pairs(__m256i at) { // from places of 64 bits to those of their halves
    const __m256i x = _mm256_slli_epi64(at, 1);
    return _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi64x(14)), _mm256_slli_epi64(x, 32)), _mm256_set1_epi64x(1ll << 32));
}
INLINE __m256i from8(__m256i at, V x) { // 32 bytes
    const __m256i q0 = _mm256_permute4x64_epi64(x.a, 0x44), q1 = _mm256_permute4x64_epi64(x.a, 0xEE), q2 = _mm256_permute4x64_epi64(x.b, 0x44), q3 = _mm256_permute4x64_epi64(x.b, 0xEE);
    const __m256i low = _mm256_and_si256(at, _mm256_set1_epi8(15)), bit4 = _mm256_slli_epi16(at, 3), bit5 = _mm256_slli_epi16(at, 2); // blendv looks at bit 7
    return _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_shuffle_epi8(q0, low), _mm256_shuffle_epi8(q1, low), bit4), _mm256_blendv_epi8(_mm256_shuffle_epi8(q2, low), _mm256_shuffle_epi8(q3, low), bit4), bit5);
}
INLINE V permutexvar_epi8(V at, V x) { return {from8(at.a, x), from8(at.b, x)}; }
INLINE V permutexvar_epi16(V at, V x) {
    const auto bytes = [](__m256i i) { return _mm256_add_epi16(_mm256_mullo_epi16(_mm256_and_si256(i, _mm256_set1_epi16(31)), _mm256_set1_epi16(0x0202)), _mm256_set1_epi16(0x0100)); };
    return {from8(bytes(at.a), x), from8(bytes(at.b), x)};
}
INLINE V permutexvar_epi32(V at, V x) { return {from32(at.a, x), from32(at.b, x)}; }
INLINE V permutexvar_epi64(V at, V x) { return {from32(pairs(at.a), x), from32(pairs(at.b), x)}; }
INLINE V permutex2var_epi64(V x, V at, V y) { // bit 3 of a place: from y
    const V k = {_mm256_slli_epi64(at.a, 60), _mm256_slli_epi64(at.b, 60)}, p = permutexvar_epi64(at, x), q = permutexvar_epi64(at, y);
    const auto one = [](__m256i a, __m256i b, __m256i k) { return _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _mm256_castsi256_pd(k))); };
    return {one(p.a, q.a, k.a), one(p.b, q.b, k.b)};
}
// ---- the elements in a mask, one behind the other, then zeros
INLINE __m256i dense32(__m256i x, uint32_t k) { // k: 8 bits
    const uint64_t at = _pext_u64(0x0706050403020100, _pdep_u64(k, 0x0101010101010101) * 255);
    const __m256i in = _mm256_cmpgt_epi32(_mm256_set1_epi32(__builtin_popcount(k)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    return _mm256_and_si256(in, _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)at))));
}
INLINE V joined(__m256i a, int bytes, __m256i b) { // b behind the first bytes of a
    alignas(64) char to[64];
    _mm256_store_si256((__m256i*)to, a), _mm256_store_si256((__m256i*)(to + 32), _mm256_setzero_si256());
    _mm256_storeu_si256((__m256i*)(to + bytes), b);
    return load_si512(to);
}
INLINE V maskz_compress_epi32(__mmask16 k, V x) { return joined(dense32(x.a, k & 255), 4 * __builtin_popcount(k & 255), dense32(x.b, k >> 8)); }
INLINE V maskz_compress_epi64(__mmask8 k, V x) {
    const uint32_t twice = _pdep_u32(k, 0x5555) * 3;
    return joined(dense32(x.a, twice & 255), 8 * __builtin_popcount(k & 15), dense32(x.b, twice >> 8));
}
INLINE V maskz_compress_epi8(__mmask64 k, V x) {
    alignas(64) uint8_t from[64], to[64] = {};
    store_si512(from, x);
    for (int n = 0; k; k &= k - 1) to[n++] = from[__builtin_ctzll(k)];
    return load_si512(to);
}
// ---- counting bits
INLINE __m256i ones(__m256i x) { // per 64 bits
    const __m256i table = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4), low = _mm256_set1_epi8(15);
    return _mm256_sad_epu8(_mm256_add_epi8(_mm256_shuffle_epi8(table, _mm256_and_si256(x, low)), _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(x, 4), low))), _mm256_setzero_si256());
}
INLINE V popcnt_epi64(V x) { return {ones(x.a), ones(x.b)}; }
INLINE __m256i zerosBefore(__m256i x) { // every bit below the highest one set, then the ones that are left are the zeros before it
    x = _mm256_or_si256(x, _mm256_srli_epi64(x, 1)), x = _mm256_or_si256(x, _mm256_srli_epi64(x, 2)), x = _mm256_or_si256(x, _mm256_srli_epi64(x, 4));
    x = _mm256_or_si256(x, _mm256_srli_epi64(x, 8)), x = _mm256_or_si256(x, _mm256_srli_epi64(x, 16)), x = _mm256_or_si256(x, _mm256_srli_epi64(x, 32));
    return ones(_mm256_xor_si256(x, _mm256_set1_epi64x(-1)));
}
INLINE V lzcnt_epi64(V x) { return {zerosBefore(x.a), zerosBefore(x.b)}; }
// ---- sum + the products of four unsigned bytes of x and four signed ones of y
INLINE __m256i dot(__m256i sum, __m256i x, __m256i y) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(sum, x, y);
#else // maddubs would cut off sums beyond 16 bits, so the even and the odd bytes go separately
    const __m256i even = _mm256_madd_epi16(_mm256_and_si256(x, _mm256_set1_epi16(255)), _mm256_srai_epi16(_mm256_slli_epi16(y, 8), 8));
    return _mm256_add_epi32(sum, _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_srli_epi16(x, 8), _mm256_srai_epi16(y, 8))));
#endif
}
INLINE V dpbusd_epi32(V sum, V x, V y) { return {dot(sum.a, x.a, y.a), dot(sum.b, x.b, y.b)}; }
// ---- instructions of AVX-512 for shorter vectors
INLINE __m128i maskz_set1_epi8_128(__mmask16 k, char x) { return _mm_and_si128(_mm256_castsi256_si128(half8(k)), _mm_set1_epi8(x)); }
INLINE __m128i maskz_compress_epi8_128(__mmask16 k, __m128i x) { return castsi512_si128(maskz_compress_epi8(k, castsi256_si512(_mm256_castsi128_si256(x)))); }
#undef INLINE
} // namespace avx2

#ifndef AVX2_NO_NAMES // check_avx2.cpp needs both
#define __m512i avx2::V
#undef _mm512_abs_epi32
#define _mm512_abs_epi32 avx2::abs_epi32
#undef _mm512_abs_epi8
#define _mm512_abs_epi8 avx2::abs_epi8
#undef _mm512_add_epi16
#define _mm512_add_epi16 avx2::add_epi16
#undef _mm512_add_epi32
#define _mm512_add_epi32 avx2::add_epi32
#undef _mm512_add_epi64
#define _mm512_add_epi64 avx2::add_epi64
#undef _mm512_add_epi8
#define _mm512_add_epi8 avx2::add_epi8
#undef _mm512_adds_epi16
#define _mm512_adds_epi16 avx2::adds_epi16
#undef _mm512_and_si512
#define _mm512_and_si512 avx2::and_si512
#undef _mm512_andnot_si512
#define _mm512_andnot_si512 avx2::andnot_si512
#undef _mm512_castsi256_si512
#define _mm512_castsi256_si512 avx2::castsi256_si512
#undef _mm512_castsi512_si128
#define _mm512_castsi512_si128 avx2::castsi512_si128
#undef _mm512_castsi512_si256
#define _mm512_castsi512_si256 avx2::castsi512_si256
#undef _mm512_cmpeq_epi8_mask
#define _mm512_cmpeq_epi8_mask avx2::cmpeq_epi8_mask
#undef _mm512_cmpneq_epi8_mask
#define _mm512_cmpneq_epi8_mask avx2::cmpneq_epi8_mask
#undef _mm512_cvtepi16_epi8
#define _mm512_cvtepi16_epi8 avx2::cvtepi16_epi8
#undef _mm512_cvtepi32_epi8
#define _mm512_cvtepi32_epi8 avx2::cvtepi32_epi8
#undef _mm512_cvtepi64_epi8
#define _mm512_cvtepi64_epi8 avx2::cvtepi64_epi8
#undef _mm512_cvtepi8_epi16
#define _mm512_cvtepi8_epi16 avx2::cvtepi8_epi16
#undef _mm512_cvtepi8_epi32
#define _mm512_cvtepi8_epi32 avx2::cvtepi8_epi32
#undef _mm512_cvtepu8_epi16
#define _mm512_cvtepu8_epi16 avx2::cvtepu8_epi16
#undef _mm512_cvtepu8_epi32
#define _mm512_cvtepu8_epi32 avx2::cvtepu8_epi32
#undef _mm512_cvtepu8_epi64
#define _mm512_cvtepu8_epi64 avx2::cvtepu8_epi64
#undef _mm512_dpbusd_epi32
#define _mm512_dpbusd_epi32 avx2::dpbusd_epi32
#undef _mm512_extracti64x4_epi64
#define _mm512_extracti64x4_epi64 avx2::extracti64x4_epi64
#undef _mm512_inserti64x4
#define _mm512_inserti64x4 avx2::inserti64x4
#undef _mm512_load_si512
#define _mm512_load_si512 avx2::load_si512
#undef _mm512_loadu_si512
#define _mm512_loadu_si512 avx2::loadu_si512
#undef _mm512_lzcnt_epi64
#define _mm512_lzcnt_epi64 avx2::lzcnt_epi64
#undef _mm512_maddubs_epi16
#define _mm512_maddubs_epi16 avx2::maddubs_epi16
#undef _mm512_mask_add_epi16
#define _mm512_mask_add_epi16 avx2::mask_add_epi16
#undef _mm512_mask_andnot_epi64
#define _mm512_mask_andnot_epi64 avx2::mask_andnot_epi64
#undef _mm512_mask_blend_epi16
#define _mm512_mask_blend_epi16 avx2::mask_blend_epi16
#undef _mm512_mask_cmpge_epi64_mask
#define _mm512_mask_cmpge_epi64_mask avx2::mask_cmpge_epi64_mask
#undef _mm512_mask_cmple_epi64_mask
#define _mm512_mask_cmple_epi64_mask avx2::mask_cmple_epi64_mask
#undef _mm512_mask_mov_epi32
#define _mm512_mask_mov_epi32 avx2::mask_mov_epi32
#undef _mm512_mask_reduce_or_epi64
#define _mm512_mask_reduce_or_epi64 avx2::mask_reduce_or_epi64
#undef _mm512_mask_set1_epi64
#define _mm512_mask_set1_epi64 avx2::mask_set1_epi64
#undef _mm512_mask_srlv_epi64
#define _mm512_mask_srlv_epi64 avx2::mask_srlv_epi64
#undef _mm512_mask_sub_epi16
#define _mm512_mask_sub_epi16 avx2::mask_sub_epi16
#undef _mm512_mask_sub_epi64
#define _mm512_mask_sub_epi64 avx2::mask_sub_epi64
#undef _mm512_mask_sub_epi8
#define _mm512_mask_sub_epi8 avx2::mask_sub_epi8
#undef _mm512_maskz_and_epi64
#define _mm512_maskz_and_epi64 avx2::maskz_and_epi64
#undef _mm512_maskz_andnot_epi64
#define _mm512_maskz_andnot_epi64 avx2::maskz_andnot_epi64
#undef _mm512_maskz_compress_epi32
#define _mm512_maskz_compress_epi32 avx2::maskz_compress_epi32
#undef _mm512_maskz_compress_epi64
#define _mm512_maskz_compress_epi64 avx2::maskz_compress_epi64
#undef _mm512_maskz_compress_epi8
#define _mm512_maskz_compress_epi8 avx2::maskz_compress_epi8
#undef _mm512_maskz_load_epi64
#define _mm512_maskz_load_epi64 avx2::maskz_load_epi64
#undef _mm512_maskz_loadu_epi64
#define _mm512_maskz_loadu_epi64 avx2::maskz_loadu_epi64
#undef _mm512_maskz_mov_epi64
#define _mm512_maskz_mov_epi64 avx2::maskz_mov_epi64
#undef _mm512_maskz_set1_epi64
#define _mm512_maskz_set1_epi64 avx2::maskz_set1_epi64
#undef _mm512_max_epi16
#define _mm512_max_epi16 avx2::max_epi16
#undef _mm512_max_epi32
#define _mm512_max_epi32 avx2::max_epi32
#undef _mm512_min_epi16
#define _mm512_min_epi16 avx2::min_epi16
#undef _mm512_min_epi32
#define _mm512_min_epi32 avx2::min_epi32
#undef _mm512_mulhrs_epi16
#define _mm512_mulhrs_epi16 avx2::mulhrs_epi16
#undef _mm512_mullo_epi16
#define _mm512_mullo_epi16 avx2::mullo_epi16
#undef _mm512_mullo_epi32
#define _mm512_mullo_epi32 avx2::mullo_epi32
#undef _mm512_or_si512
#define _mm512_or_si512 avx2::or_si512
#undef _mm512_packs_epi16
#define _mm512_packs_epi16 avx2::packs_epi16
#undef _mm512_packs_epi32
#define _mm512_packs_epi32 avx2::packs_epi32
#undef _mm512_packus_epi16
#define _mm512_packus_epi16 avx2::packus_epi16
#undef _mm512_permutex2var_epi64
#define _mm512_permutex2var_epi64 avx2::permutex2var_epi64
#undef _mm512_permutexvar_epi16
#define _mm512_permutexvar_epi16 avx2::permutexvar_epi16
#undef _mm512_permutexvar_epi32
#define _mm512_permutexvar_epi32 avx2::permutexvar_epi32
#undef _mm512_permutexvar_epi64
#define _mm512_permutexvar_epi64 avx2::permutexvar_epi64
#undef _mm512_permutexvar_epi8
#define _mm512_permutexvar_epi8 avx2::permutexvar_epi8
#undef _mm512_popcnt_epi64
#define _mm512_popcnt_epi64 avx2::popcnt_epi64
#undef _mm512_reduce_add_epi32
#define _mm512_reduce_add_epi32 avx2::reduce_add_epi32
#undef _mm512_reduce_or_epi64
#define _mm512_reduce_or_epi64 avx2::reduce_or_epi64
#undef _mm512_set1_epi16
#define _mm512_set1_epi16 avx2::set1_epi16
#undef _mm512_set1_epi32
#define _mm512_set1_epi32 avx2::set1_epi32
#undef _mm512_set1_epi64
#define _mm512_set1_epi64 avx2::set1_epi64
#undef _mm512_set1_epi8
#define _mm512_set1_epi8 avx2::set1_epi8
#undef _mm512_setr_epi32
#define _mm512_setr_epi32 avx2::setr_epi32
#undef _mm512_setr_epi64
#define _mm512_setr_epi64 avx2::setr_epi64
#undef _mm512_setzero_si512
#define _mm512_setzero_si512 avx2::setzero_si512
#undef _mm512_shuffle_i32x4
#define _mm512_shuffle_i32x4 avx2::shuffle_i32x4
#undef _mm512_shuffle_i64x2
#define _mm512_shuffle_i64x2 avx2::shuffle_i64x2
#undef _mm512_slli_epi16
#define _mm512_slli_epi16 avx2::slli_epi16
#undef _mm512_slli_epi32
#define _mm512_slli_epi32 avx2::slli_epi32
#undef _mm512_sllv_epi64
#define _mm512_sllv_epi64 avx2::sllv_epi64
#undef _mm512_srai_epi16
#define _mm512_srai_epi16 avx2::srai_epi16
#undef _mm512_srai_epi32
#define _mm512_srai_epi32 avx2::srai_epi32
#undef _mm512_srav_epi32
#define _mm512_srav_epi32 avx2::srav_epi32
#undef _mm512_srli_epi16
#define _mm512_srli_epi16 avx2::srli_epi16
#undef _mm512_srli_epi32
#define _mm512_srli_epi32 avx2::srli_epi32
#undef _mm512_store_si512
#define _mm512_store_si512 avx2::store_si512
#undef _mm512_storeu_si512
#define _mm512_storeu_si512 avx2::storeu_si512
#undef _mm512_sub_epi16
#define _mm512_sub_epi16 avx2::sub_epi16
#undef _mm512_sub_epi32
#define _mm512_sub_epi32 avx2::sub_epi32
#undef _mm512_sub_epi64
#define _mm512_sub_epi64 avx2::sub_epi64
#undef _mm512_sub_epi8
#define _mm512_sub_epi8 avx2::sub_epi8
#undef _mm512_subs_epu8
#define _mm512_subs_epu8 avx2::subs_epu8
#undef _mm512_test_epi16_mask
#define _mm512_test_epi16_mask avx2::test_epi16_mask
#undef _mm512_test_epi32_mask
#define _mm512_test_epi32_mask avx2::test_epi32_mask
#undef _mm512_test_epi64_mask
#define _mm512_test_epi64_mask avx2::test_epi64_mask
#undef _mm512_test_epi8_mask
#define _mm512_test_epi8_mask avx2::test_epi8_mask
#undef _mm512_unpackhi_epi16
#define _mm512_unpackhi_epi16 avx2::unpackhi_epi16
#undef _mm512_unpackhi_epi32
#define _mm512_unpackhi_epi32 avx2::unpackhi_epi32
#undef _mm512_unpackhi_epi64
#define _mm512_unpackhi_epi64 avx2::unpackhi_epi64
#undef _mm512_unpackhi_epi8
#define _mm512_unpackhi_epi8 avx2::unpackhi_epi8
#undef _mm512_unpacklo_epi16
#define _mm512_unpacklo_epi16 avx2::unpacklo_epi16
#undef _mm512_unpacklo_epi32
#define _mm512_unpacklo_epi32 avx2::unpacklo_epi32
#undef _mm512_unpacklo_epi64
#define _mm512_unpacklo_epi64 avx2::unpacklo_epi64
#undef _mm512_unpacklo_epi8
#define _mm512_unpacklo_epi8 avx2::unpacklo_epi8
#undef _mm512_xor_si512
#define _mm512_xor_si512 avx2::xor_si512
#undef _mm256_dpbusd_epi32
#define _mm256_dpbusd_epi32 avx2::dot
#undef _mm_maskz_set1_epi8
#define _mm_maskz_set1_epi8 avx2::maskz_set1_epi8_128
#undef _mm_maskz_compress_epi8
#define _mm_maskz_compress_epi8 avx2::maskz_compress_epi8_128
#endif
