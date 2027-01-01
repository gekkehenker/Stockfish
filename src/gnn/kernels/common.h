// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Shared by all nets: integer types, feature indices, quantisation helpers.
#include "net_state.h"
#if NET_SLOTS
#define NetState NetStateBefore // everything but slots.h uses the older state
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef __aarch64__
#include "neon.h" // the same scores on ARM processors
#else
#include <immintrin.h>
#endif
#ifndef __AVX512F__
#include "avx2.h" // the same scores without AVX-512
#elif !defined(__AVX512VPOPCNTDQ__) // Cascade Lake
static inline __m512i popcnt64(__m512i x) {
    const __m512i low = _mm512_set1_epi8(15), ones = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    return _mm512_sad_epu8(_mm512_add_epi8(_mm512_shuffle_epi8(ones, _mm512_and_si512(x, low)), _mm512_shuffle_epi8(ones, _mm512_and_si512(_mm512_srli_epi16(x, 4), low))), _mm512_setzero_si512());
}
#define _mm512_popcnt_epi64 popcnt64
#endif

using u8 = uint8_t;
using u16 = uint16_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using u32 = uint32_t;
using u64 = uint64_t;

// piece codes are Stockfish's: 1..6 = white P N B R Q K, 9..14 = black. Square 0 = a1.
// The square s must already be mirrored for the side that looks: s ^ MIR(S, view).
// own():  index of a piece in its own view, 384 = 6 types x 64 squares (black squares are flipped vertically)
// key():  index of a piece seen by one colour, 768 = own/enemy x 6 types x 64 squares
static inline int own(int pc, int s) { return ((pc & 7) - 1) * 64 + ((pc >> 3) ? s ^ 56 : s); }
static inline int key(int pc, int s, int view) {
    return ((((pc >> 3) != view) ? 6 : 0) + (pc & 7) - 1) * 64 + (view ? s ^ 56 : s);
}
#define FORB(s, bb) for (u64 _b = (bb); _b && ((s = __builtin_ctzll(_b)), 1); _b &= _b - 1)

static inline i8 q8(float x, float s) { return (i8)std::clamp((int)std::lrintf(x * s), -127, 127); }
static inline i16 q16(float x, float s) { return (i16)std::clamp((int)std::lrintf(x * s), -32767, 32767); }

#if NET_MIRROR
#define MIR(S, view) ((S).mir[view])
#else
#define MIR(S, view) 0
#endif
constexpr int LINKS = NET_TYPED ? 6 * 768 : 768; // rows per link kind
// Row of the link table: piece pc on square s as seen by the piece "viewer".
static inline int linkRow(const NetState& S, int viewer, int pc, int s) {
    const int c = viewer >> 3;
    return (NET_TYPED ? ((viewer & 7) - 1) * 768 : 0) + key(pc, s ^ MIR(S, c), c);
}
// A side sees the board mirrored while its king stands on files a-d. True if this differs from the state P: then nothing of P
// can be used and the caller rebuilds from scratch.
static inline void setMirror(NetState& S) {
#if NET_MIRROR
    const __m512i pc = _mm512_loadu_si512(S.pc);
    for (int c = 0; c < 2; c++) {
        const u64 k = _mm512_cmpeq_epi8_mask(pc, _mm512_set1_epi8(6 + 8 * c));
        S.mir[c] = (k & 0x0F0F0F0F0F0F0F0Full) ? 7 : 0;
        if (NET_KINGS) S.king[c] = __builtin_ctzll(k);
    }
#endif
}
static inline bool mirrorChanged(const NetState& P, NetState& S) {
    setMirror(S);
    return NET_MIRROR && (P.mir[0] != S.mir[0] || P.mir[1] != S.mir[1]);
}

// material / piece-square term, 8064 per logit: value of a piece in the view of its owner minus that in the enemy's view
#if NET_MIRROR
static inline void loadPsqt(const float*& f, i32* psq) {
    for (int c = 0; c < 768; c++) psq[c] = std::lrintf(f[c] * 8064);
    f += 769;
}
static inline i32 pieceValue(const i32* psq, const NetState& S, int pc, int s) {
    const int c = pc >> 3;
    return psq[key(pc, s ^ S.mir[c], c)] - psq[key(pc, s ^ S.mir[!c], !c)];
}
#else // both views are the same up to the flip, so one folded table is enough
static inline void loadPsqt(const float*& f, i32* psq) {
    for (int c = 0; c < 384; c++) psq[c] = std::lrintf((f[c] - f[384 + (c ^ 56)]) * 8064);
    f += 769;
}
static inline i32 pieceValue(const i32* psq, const NetState&, int pc, int s) { return psq[key(pc, s, pc >> 3)]; }
#endif

// material and piece-square term: from scratch, or from the last position. The mirroring must be set, and be that of P.
static inline i32 material(const i32* psq, const NetState& M, const u8* pc, u64 squares) {
    int s;
    i32 v = 0;
    FORB(s, squares) v += (pc[s] >> 3 ? -1 : 1) * pieceValue(psq, M, pc[s], s);
    return v;
}

// pooled i16 values (scale 126) -> u8 head input (scale 31.5), n values
static inline void poolToHead(const i16* p, u8* x, int n) {
    const __m512i two = _mm512_set1_epi16(2), fix = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    auto rd = [&](const i16* q) { return _mm512_srli_epi16(_mm512_add_epi16(_mm512_load_si512(q), two), 2); };
    for (int i = 0; i < n; i += 64)
        _mm512_store_si512(x + i, _mm512_permutexvar_epi64(fix, _mm512_packus_epi16(rd(p + i), rd(p + i + 32))));
}
// The same from -127 to 127 for one side. Pawns, the first 64 channels, at half the scale: there can be eight of them
static inline void signedToHead(const i16* p, u8* x, int n) {
    const __m512i least = _mm512_set1_epi16(-127), fix = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    auto rd = [&](int i) {
        const int by = (i < n / 6 ? 3 : 2) - NET_FINE + NET_BITS; // pawns first
        return _mm512_max_epi16(_mm512_srai_epi16(_mm512_adds_epi16(_mm512_load_si512(p + i), _mm512_set1_epi16(1 << by >> 1)), by), least);
    };
    for (int i = 0; i < n; i += 64) {
        _mm512_store_si512(x + i, _mm512_permutexvar_epi64(fix, _mm512_packs_epi16(rd(i), rd(i + 32))));
    }
}
