// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// The instructions of x86 that the kernels use, for ARM processors (ARMv8 with 64 bits: Neoverse, Apple). Included by common.h in the place of immintrin.h.
// A vector of 256 bits is two registers here. The kernels then take the way of a processor with AVX2 and VNNI, and avx2.h makes the rest out of these.
// Every function gives exactly the bits of the real instruction, so a net has the same scores and an engine searches the same nodes. The one exception
// is _mm256_mulhrs_epi16 of -32768 and -32768, which the kernels never have. check_neon.cpp compares all of them between the two kinds of processors.
// A new instruction in the kernels gives a compile error in an ARM build: write it here, and its test there.
#if !defined(__aarch64__) || !defined(__ARM_NEON)
#error "This file is for ARM processors with 64 bits"
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The nets need a little-endian processor"
#endif
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

#define __AVX2__ 1
#define __LZCNT__ 1
#define __POPCNT__ 1
#define __AVXVNNI__ 1 // there is a function for four products of bytes, _mm256_dpbusd_avx_epi32

typedef uint8x16_t __m128i;
struct __m256i { // the lower and the upper half
    __m128i a, b;
};
typedef __m256i __m256d;
typedef __m256i __m256;
typedef uint8_t __mmask8;
typedef uint16_t __mmask16;
typedef uint32_t __mmask32;
typedef uint64_t __mmask64;

#define FN static inline __attribute__((always_inline))
#define TO8(x) vreinterpretq_s8_u8(x)
#define TO16(x) vreinterpretq_s16_u8(x)
#define TO32(x) vreinterpretq_s32_u8(x)
#define TO64(x) vreinterpretq_s64_u8(x)
#define TOU16(x) vreinterpretq_u16_u8(x)
#define TOU32(x) vreinterpretq_u32_u8(x)
#define TOU64(x) vreinterpretq_u64_u8(x)
FN __m128i from(int8x16_t x) { return vreinterpretq_u8_s8(x); }
FN __m128i from(int16x8_t x) { return vreinterpretq_u8_s16(x); }
FN __m128i from(int32x4_t x) { return vreinterpretq_u8_s32(x); }
FN __m128i from(int64x2_t x) { return vreinterpretq_u8_s64(x); }
FN __m128i from(uint8x16_t x) { return x; }
FN __m128i from(uint16x8_t x) { return vreinterpretq_u8_u16(x); }
FN __m128i from(uint32x4_t x) { return vreinterpretq_u8_u32(x); }
FN __m128i from(uint64x2_t x) { return vreinterpretq_u8_u64(x); }

// ---- the same instruction for 128 bits and for both halves of 256
#define OP1(name, result) \
    FN __m128i _mm_##name(__m128i x) { return from(result); } \
    FN __m256i _mm256_##name(__m256i x) { return {_mm_##name(x.a), _mm_##name(x.b)}; }
#define OP2(name, result) \
    FN __m128i _mm_##name(__m128i x, __m128i y) { return from(result); } \
    FN __m256i _mm256_##name(__m256i x, __m256i y) { return {_mm_##name(x.a, y.a), _mm_##name(x.b, y.b)}; }
#define SHIFT(name, result) \
    FN __m128i _mm_##name(__m128i x, int n) { return from(result); } \
    FN __m256i _mm256_##name(__m256i x, int n) { return {_mm_##name(x.a, n), _mm_##name(x.b, n)}; }
#define BITS(name, result) \
    FN __m128i _mm_##name##_si128(__m128i x, __m128i y) { return result; } \
    FN __m256i _mm256_##name##_si256(__m256i x, __m256i y) { return {_mm_##name##_si128(x.a, y.a), _mm_##name##_si128(x.b, y.b)}; }
BITS(and, vandq_u8(x, y)) BITS(or, vorrq_u8(x, y)) BITS(xor, veorq_u8(x, y)) BITS(andnot, vbicq_u8(y, x))
OP1(abs_epi8, vabsq_s8(TO8(x))) OP1(abs_epi16, vabsq_s16(TO16(x))) OP1(abs_epi32, vabsq_s32(TO32(x)))
OP2(add_epi8, vaddq_u8(x, y)) OP2(add_epi16, vaddq_s16(TO16(x), TO16(y))) OP2(add_epi32, vaddq_s32(TO32(x), TO32(y))) OP2(add_epi64, vaddq_s64(TO64(x), TO64(y)))
OP2(sub_epi8, vsubq_u8(x, y)) OP2(sub_epi16, vsubq_s16(TO16(x), TO16(y))) OP2(sub_epi32, vsubq_s32(TO32(x), TO32(y))) OP2(sub_epi64, vsubq_s64(TO64(x), TO64(y)))
OP2(adds_epi16, vqaddq_s16(TO16(x), TO16(y))) OP2(subs_epu8, vqsubq_u8(x, y)) OP2(subs_epu16, vqsubq_u16(TOU16(x), TOU16(y)))
OP2(min_epi8, vminq_s8(TO8(x), TO8(y))) OP2(min_epi16, vminq_s16(TO16(x), TO16(y))) OP2(min_epi32, vminq_s32(TO32(x), TO32(y)))
OP2(max_epi8, vmaxq_s8(TO8(x), TO8(y))) OP2(max_epi16, vmaxq_s16(TO16(x), TO16(y))) OP2(max_epi32, vmaxq_s32(TO32(x), TO32(y)))
OP2(min_epu8, vminq_u8(x, y)) OP2(min_epu16, vminq_u16(TOU16(x), TOU16(y)))
OP2(cmpeq_epi8, vceqq_u8(x, y)) OP2(cmpeq_epi16, vceqq_s16(TO16(x), TO16(y))) OP2(cmpeq_epi32, vceqq_s32(TO32(x), TO32(y))) OP2(cmpeq_epi64, vceqq_s64(TO64(x), TO64(y)))
OP2(cmpgt_epi8, vcgtq_s8(TO8(x), TO8(y))) OP2(cmpgt_epi32, vcgtq_s32(TO32(x), TO32(y))) OP2(cmpgt_epi64, vcgtq_s64(TO64(x), TO64(y)))
OP2(mullo_epi16, vmulq_s16(TO16(x), TO16(y))) OP2(mullo_epi32, vmulq_s32(TO32(x), TO32(y)))
OP2(mulhrs_epi16, vqrdmulhq_s16(TO16(x), TO16(y)))
OP2(mulhi_epu16, vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(TOU16(x)), vget_low_u16(TOU16(y)))), vreinterpretq_u16_u32(vmull_high_u16(TOU16(x), TOU16(y)))))
OP2(madd_epi16, vpaddq_s32(vmull_s16(vget_low_s16(TO16(x)), vget_low_s16(TO16(y))), vmull_high_s16(TO16(x), TO16(y))))
OP2(maddubs_epi16, vqaddq_s16(vmulq_s16(TO16(vandq_u8(x, from(vdupq_n_u16(255)))), vshrq_n_s16(vshlq_n_s16(TO16(y), 8), 8)),
                              vmulq_s16(vreinterpretq_s16_u16(vshrq_n_u16(TOU16(x), 8)), vshrq_n_s16(TO16(y), 8))))
OP2(packs_epi16, vqmovn_high_s16(vqmovn_s16(TO16(x)), TO16(y))) OP2(packs_epi32, vqmovn_high_s32(vqmovn_s32(TO32(x)), TO32(y)))
OP2(packus_epi16, vqmovun_high_s16(vqmovun_s16(TO16(x)), TO16(y))) OP2(packus_epi32, vqmovun_high_s32(vqmovun_s32(TO32(x)), TO32(y)))
OP2(sad_epu8, vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vabdq_u8(x, y)))))
OP2(shuffle_epi8, vqtbl1q_u8(x, vandq_u8(y, vdupq_n_u8(0x8F))))
OP2(unpacklo_epi8, vzip1q_u8(x, y)) OP2(unpackhi_epi8, vzip2q_u8(x, y)) OP2(unpacklo_epi16, vzip1q_u16(TOU16(x), TOU16(y))) OP2(unpackhi_epi16, vzip2q_u16(TOU16(x), TOU16(y)))
OP2(unpacklo_epi32, vzip1q_u32(TOU32(x), TOU32(y))) OP2(unpackhi_epi32, vzip2q_u32(TOU32(x), TOU32(y)))
OP2(unpacklo_epi64, vzip1q_u64(TOU64(x), TOU64(y))) OP2(unpackhi_epi64, vzip2q_u64(TOU64(x), TOU64(y)))
SHIFT(slli_epi16, n > 15 ? vdupq_n_s16(0) : vshlq_s16(TO16(x), vdupq_n_s16(int16_t(n)))) SHIFT(slli_epi32, n > 31 ? vdupq_n_s32(0) : vshlq_s32(TO32(x), vdupq_n_s32(n)))
SHIFT(slli_epi64, n > 63 ? vdupq_n_s64(0) : vshlq_s64(TO64(x), vdupq_n_s64(n)))
SHIFT(srli_epi16, n > 15 ? vdupq_n_u16(0) : vshlq_u16(TOU16(x), vdupq_n_s16(int16_t(-n)))) SHIFT(srli_epi32, n > 31 ? vdupq_n_u32(0) : vshlq_u32(TOU32(x), vdupq_n_s32(-n)))
SHIFT(srli_epi64, n > 63 ? vdupq_n_u64(0) : vshlq_u64(TOU64(x), vdupq_n_s64(-n)))
SHIFT(srai_epi16, vshlq_s16(TO16(x), vdupq_n_s16(int16_t(n > 15 ? -15 : -n)))) SHIFT(srai_epi32, vshlq_s32(TO32(x), vdupq_n_s32(n > 31 ? -31 : -n)))
// a shift by 64 or more gives zero. NEON looks at the lowest byte of the number only, as one with a sign
OP2(sllv_epi64, vandq_u64(vshlq_u64(TOU64(x), TO64(y)), vcltq_u64(TOU64(y), vdupq_n_u64(64))))
OP2(srlv_epi64, vandq_u64(vshlq_u64(TOU64(x), vnegq_s64(TO64(y))), vcltq_u64(TOU64(y), vdupq_n_u64(64))))
OP2(srav_epi32, vshlq_s32(TO32(x), vnegq_s32(vreinterpretq_s32_u32(vminq_u32(TOU32(y), vdupq_n_u32(31))))))
#undef OP1
#undef OP2
#undef SHIFT
#undef BITS

// ---- constants and memory
FN __m128i _mm_setzero_si128() { return vdupq_n_u8(0); }
FN __m128i _mm_set1_epi8(char x) { return vdupq_n_u8(uint8_t(x)); }
FN __m128i _mm_set1_epi16(short x) { return from(vdupq_n_s16(x)); }
FN __m128i _mm_set1_epi32(int x) { return from(vdupq_n_s32(x)); }
FN __m128i _mm_set1_epi64x(long long x) { return from(vdupq_n_s64(x)); }
FN __m128i _mm_set_epi64x(long long b, long long a) { return from(vcombine_s64(vdup_n_s64(a), vdup_n_s64(b))); }
FN __m256i _mm256_setzero_si256() { return {_mm_setzero_si128(), _mm_setzero_si128()}; }
FN __m256i _mm256_set1_epi8(char x) { return {_mm_set1_epi8(x), _mm_set1_epi8(x)}; }
FN __m256i _mm256_set1_epi16(short x) { return {_mm_set1_epi16(x), _mm_set1_epi16(x)}; }
FN __m256i _mm256_set1_epi32(int x) { return {_mm_set1_epi32(x), _mm_set1_epi32(x)}; }
FN __m256i _mm256_set1_epi64x(long long x) { return {_mm_set1_epi64x(x), _mm_set1_epi64x(x)}; }
template <class T, class... X> FN __m128i list128(X... x) {
    const T v[] = {T(x)...};
    static_assert(sizeof v == 16);
    return vld1q_u8((const uint8_t*)v);
}
template <class T, class... X> FN __m256i list256(X... x) {
    const T v[] = {T(x)...};
    static_assert(sizeof v == 32);
    return {vld1q_u8((const uint8_t*)v), vld1q_u8((const uint8_t*)v + 16)};
}
#define _mm_setr_epi8 list128<int8_t>
#define _mm256_setr_epi8 list256<int8_t>
#define _mm256_setr_epi16 list256<int16_t>
#define _mm256_setr_epi32 list256<int32_t>
#define _mm256_setr_epi64x list256<int64_t>
FN __m128i _mm_load_si128(const void* p) { return vld1q_u8((const uint8_t*)p); }
FN __m128i _mm_loadu_si128(const void* p) { return vld1q_u8((const uint8_t*)p); }
FN __m128i _mm_loadl_epi64(const void* p) { return vcombine_u8(vld1_u8((const uint8_t*)p), vdup_n_u8(0)); }
FN void _mm_store_si128(void* p, __m128i x) { vst1q_u8((uint8_t*)p, x); }
FN void _mm_storeu_si128(void* p, __m128i x) { vst1q_u8((uint8_t*)p, x); }
FN void _mm_storel_epi64(void* p, __m128i x) { vst1_u8((uint8_t*)p, vget_low_u8(x)); }
FN __m256i _mm256_load_si256(const void* p) { return {_mm_load_si128(p), _mm_load_si128((const char*)p + 16)}; }
FN __m256i _mm256_loadu_si256(const void* p) { return _mm256_load_si256(p); }
FN void _mm256_store_si256(void* p, __m256i x) { _mm_store_si128(p, x.a), _mm_store_si128((char*)p + 16, x.b); }
FN void _mm256_storeu_si256(void* p, __m256i x) { _mm256_store_si256(p, x); }
FN __m256i _mm256_maskload_epi64(const long long* p, __m256i k) { // does not touch what is left out
    int64_t on[4], v[4] = {};
    _mm256_store_si256(on, k);
    for (int i = 0; i < 4; i++)
        if (on[i] < 0) v[i] = p[i];
    return _mm256_load_si256(v);
}

// ---- parts, and numbers of another size
FN int _mm_cvtsi128_si32(__m128i x) { return vgetq_lane_s32(TO32(x), 0); }
FN long long _mm_cvtsi128_si64(__m128i x) { return vgetq_lane_s64(TO64(x), 0); }
FN long long _mm_extract_epi64(__m128i x, int i) { return i & 1 ? vgetq_lane_s64(TO64(x), 1) : vgetq_lane_s64(TO64(x), 0); }
FN __m128i _mm_cvtsi32_si128(int x) { return from(vsetq_lane_s32(x, vdupq_n_s32(0), 0)); }
FN __m128i _mm_cvtsi64_si128(long long x) { return from(vsetq_lane_s64(x, vdupq_n_s64(0), 0)); }
FN __m256i _mm256_set_m128i(__m128i b, __m128i a) { return {a, b}; }
FN __m128i _mm256_castsi256_si128(__m256i x) { return x.a; }
FN __m256i _mm256_castsi128_si256(__m128i x) { return {x, _mm_setzero_si128()}; }
FN __m128i _mm256_extracti128_si256(__m256i x, int i) { return i & 1 ? x.b : x.a; }
FN long long _mm256_extract_epi64(__m256i x, int i) { return _mm_extract_epi64(i & 2 ? x.b : x.a, i); }
FN __m256i _mm256_inserti128_si256(__m256i x, __m128i y, int i) { return i & 1 ? __m256i{x.a, y} : __m256i{y, x.b}; }
FN __m256i _mm256_broadcastsi128_si256(__m128i x) { return {x, x}; }
FN __m256i _mm256_broadcastq_epi64(__m128i x) { return _mm256_set1_epi64x(_mm_cvtsi128_si64(x)); }
FN __m256d _mm256_castsi256_pd(__m256i x) { return x; }
FN __m256 _mm256_castsi256_ps(__m256i x) { return x; }
FN __m256i _mm256_castpd_si256(__m256d x) { return x; }
FN __m128i _mm_cvtepu8_epi16(__m128i x) { return from(vmovl_u8(vget_low_u8(x))); }
FN __m256i _mm256_cvtepu8_epi16(__m128i x) { return {from(vmovl_u8(vget_low_u8(x))), from(vmovl_high_u8(x))}; }
FN __m256i _mm256_cvtepi8_epi16(__m128i x) { return {from(vmovl_s8(vget_low_s8(TO8(x)))), from(vmovl_high_s8(TO8(x)))}; }
FN __m256i _mm256_cvtepi16_epi32(__m128i x) { return {from(vmovl_s16(vget_low_s16(TO16(x)))), from(vmovl_high_s16(TO16(x)))}; }
FN __m256i _mm256_cvtepu16_epi32(__m128i x) { return {from(vmovl_u16(vget_low_u16(TOU16(x)))), from(vmovl_high_u16(TOU16(x)))}; }
FN __m256i _mm256_cvtepi8_epi32(__m128i x) { return _mm256_cvtepi16_epi32(_mm256_cvtepi8_epi16(x).a); }
FN __m256i _mm256_cvtepu8_epi32(__m128i x) { return _mm256_cvtepu16_epi32(_mm256_cvtepu8_epi16(x).a); }
FN __m256i _mm256_cvtepu8_epi64(__m128i x) {
    const uint32x4_t v = TOU32(_mm256_cvtepu8_epi32(x).a);
    return {from(vmovl_u32(vget_low_u32(v))), from(vmovl_high_u32(v))};
}
FN __m128i _mm_srli_si128(__m128i x, int bytes) { // to the right, with zeros behind
    static const uint8_t at[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
    return vqtbl1q_u8(x, vld1q_u8(at + (bytes > 16 ? 16 : bytes)));
}
FN __m128i _mm_shuffle_epi32(__m128i x, int i) {
    return vqtbl1q_u8(x, from(vaddq_u32(vmulq_n_u32(TOU32(list128<uint32_t>(i & 3, i >> 2 & 3, i >> 4 & 3, i >> 6 & 3)), 0x04040404), vdupq_n_u32(0x03020100))));
}
FN __m256i _mm256_shuffle_epi32(__m256i x, int i) { return {_mm_shuffle_epi32(x.a, i), _mm_shuffle_epi32(x.b, i)}; }

// ---- any place of 256 bits
FN __m256i _mm256_permutevar8x32_epi32(__m256i x, __m256i at) {
    const uint8x16x2_t v = {{x.a, x.b}};
    const auto one = [&](__m128i k) { return vqtbl2q_u8(v, from(vmlaq_n_u32(vdupq_n_u32(0x03020100), vandq_u32(TOU32(k), vdupq_n_u32(7)), 0x04040404))); };
    return {one(at.a), one(at.b)};
}
FN uint64x1_t quarter(__m256i x, int i) { return i & 2 ? (i & 1 ? vget_high_u64(TOU64(x.b)) : vget_low_u64(TOU64(x.b))) : (i & 1 ? vget_high_u64(TOU64(x.a)) : vget_low_u64(TOU64(x.a))); }
FN __m256i _mm256_permute4x64_epi64(__m256i x, int i) {
    return {from(vcombine_u64(quarter(x, i), quarter(x, i >> 2))), from(vcombine_u64(quarter(x, i >> 4), quarter(x, i >> 6)))};
}
FN __m128i half(__m256i x, __m256i y, int i) { return i & 8 ? _mm_setzero_si128() : i & 2 ? (i & 1 ? y.b : y.a) : (i & 1 ? x.b : x.a); }
FN __m256i _mm256_permute2x128_si256(__m256i x, __m256i y, int i) { return {half(x, y, i), half(x, y, i >> 4)}; }
FN __m256i _mm256_blend_epi32(__m256i x, __m256i y, int i) {
    const __m256i k = list256<uint32_t>(-(i & 1), -(i >> 1 & 1), -(i >> 2 & 1), -(i >> 3 & 1), -(i >> 4 & 1), -(i >> 5 & 1), -(i >> 6 & 1), -(i >> 7 & 1));
    return {vbslq_u8(k.a, y.a, x.a), vbslq_u8(k.b, y.b, x.b)};
}

// ---- masks
FN __m128i _mm_blendv_epi8(__m128i x, __m128i y, __m128i k) { return vbslq_u8(from(vshrq_n_s8(TO8(k), 7)), y, x); }
FN __m256i _mm256_blendv_epi8(__m256i x, __m256i y, __m256i k) { return {_mm_blendv_epi8(x.a, y.a, k.a), _mm_blendv_epi8(x.b, y.b, k.b)}; }
FN __m256d _mm256_blendv_pd(__m256d x, __m256d y, __m256d k) {
    return {vbslq_u8(from(vshrq_n_s64(TO64(k.a), 63)), y.a, x.a), vbslq_u8(from(vshrq_n_s64(TO64(k.b), 63)), y.b, x.b)};
}
FN int _mm256_movemask_epi8(__m256i x) { // the highest bit of every byte
    const uint8x16_t bit = from(vdupq_n_u64(0x8040201008040201));
    const auto on = [&](__m128i v) { return vandq_u8(from(vshrq_n_s8(TO8(v), 7)), bit); };
    uint8x16_t s = vpaddq_u8(on(x.a), on(x.b));
    s = vpaddq_u8(s, s), s = vpaddq_u8(s, s);
    return int(vgetq_lane_u32(TOU32(s), 0));
}
FN int _mm256_movemask_ps(__m256 x) {
    const uint16x8_t v = vuzp2q_u16(TOU16(x.a), TOU16(x.b));
    static const int16_t to[8] = {-15, -14, -13, -12, -11, -10, -9, -8};
    return vaddvq_u16(vshlq_u16(vandq_u16(v, vdupq_n_u16(0x8000)), vld1q_s16(to)));
}
FN int _mm256_movemask_pd(__m256d x) {
    const uint32x4_t v = vuzp2q_u32(TOU32(x.a), TOU32(x.b));
    static const int32_t to[4] = {-31, -30, -29, -28};
    return int(vaddvq_u32(vshlq_u32(vandq_u32(v, vdupq_n_u32(0x80000000)), vld1q_s32(to))));
}

// ---- others
FN __m128i sra16(__m128i x, __m128i n) {
    const uint64_t k = vgetq_lane_u64(TOU64(n), 0);
    return from(vshlq_s16(TO16(x), vdupq_n_s16(int16_t(k > 15 ? -15 : -int(k)))));
}
FN __m256i _mm256_sra_epi16(__m256i x, __m128i n) { return {sra16(x.a, n), sra16(x.b, n)}; }
// sum + the products of four unsigned bytes of u and four signed ones of s
FN __m128i dpbusd(__m128i sum, __m128i u, __m128i s) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return from(vusdotq_s32(TO32(sum), u, TO8(s)));
#elif defined(__ARM_FEATURE_DOTPROD) // u = (u - 128) + 128
    const int8x16_t v = TO8(s);
    const int32x4_t less = vdotq_s32(TO32(sum), TO8(veorq_u8(u, vdupq_n_u8(128))), v);
    return from(vaddq_s32(less, vshlq_n_s32(vpaddlq_s16(vpaddlq_s8(v)), 7)));
#else
    const int16x8_t a = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u))), vmovl_s8(vget_low_s8(TO8(s))));
    const int16x8_t b = vmulq_s16(vreinterpretq_s16_u16(vmovl_high_u8(u)), vmovl_high_s8(TO8(s)));
    return from(vaddq_s32(TO32(sum), vpaddq_s32(vpaddlq_s16(a), vpaddlq_s16(b))));
#endif
}
FN __m256i _mm256_dpbusd_avx_epi32(__m256i sum, __m256i u, __m256i s) { return {dpbusd(sum.a, u.a, s.a), dpbusd(sum.b, u.b, s.b)}; }
FN uint64_t _pext_u64(uint64_t x, uint64_t mask) { // the bits of x that are in the mask, one behind the other
    uint64_t to = 0;
    for (int k = 0; mask; mask &= mask - 1, k++) to |= (x >> __builtin_ctzll(mask) & 1) << k;
    return to;
}
FN uint32_t _pext_u32(uint32_t x, uint32_t mask) { return uint32_t(_pext_u64(x, mask)); }
FN uint64_t _pdep_u64(uint64_t x, uint64_t mask) { // the lowest bits of x go to the places of the mask
    uint64_t to = 0;
    for (; mask; mask &= mask - 1, x >>= 1) to |= (x & 1) * (mask & -mask);
    return to;
}
FN uint32_t _pdep_u32(uint32_t x, uint32_t mask) { return uint32_t(_pdep_u64(x, mask)); }
FN uint32_t _tzcnt_u32(uint32_t x) { return x ? uint32_t(__builtin_ctz(x)) : 32; }
FN void _mm_pause() { __asm__ volatile("yield"); }
#undef FN
#undef TO8
#undef TO16
#undef TO32
#undef TO64
#undef TOU16
#undef TOU32
#undef TOU64
