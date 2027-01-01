// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Incremental update of the piece states, shared by the edge net and the transformer. Every piece has a row of i16 channels =
// square vector + one i8 link vector per link. After a move only a few pieces have other links than before. The others do not copy
// their row, they point to that of the ancestor (NetState::yp, fp), which stays alive as long as the current position does.
// The changed links are found without a branch per link: loops of unpredictable length cost more here than the additions.
#include "common.h"
namespace net {
constexpr int Rebuild = NET_MIRROR ? 24 : 12; // more removed and new pieces than this: build the rows from scratch
alignas(64) static constexpr struct Squares {
    u8 s[64];
    constexpr Squares() : s() { for (int i = 0; i < 64; i++) s[i] = i; }
} Same;
struct LinkList {
    static constexpr int Cap = 2 * 32 * 8 * 2 * 2 + 64; // old and new, 32 pieces, 8 links and 8 x-rays each, seen from both ends
    int del = 0, all = 0;                           // entries [0, del) are taken away, [del, all) added
    u64 touched = 0;                                // squares of pieces with changed links (P's square for those taken away)
    alignas(64) u8 dst[Cap];                        // square in S of the piece whose row changes
    alignas(64) u16 id[Cap];                        // link row * 4 + link kind

    // Links in one of the sets "from", but not in the same set of "than". chg = squares whose piece differs: none of their links
    // count as common. live = squares of pieces whose rows are wanted.
    template <int N> int find(const u64* const (&from)[N], const u64* const (&than)[N], const u8* pc, const int* mir, u64 occ, u64 occThan,
                              u64 chg, u64 live, const u8* to, int at) {
        alignas(64) u64 w[N * 64 + 8];
        alignas(64) u8 sq[N * 64 + 64], kind[N * 64 + 64], oth[Cap], kd[Cap];
        const __m512i c = _mm512_set1_epi64(chg);
        int rows = 0;
        __m512i any = _mm512_setzero_si512();
        for (int k = 0; k < N; k++)
            for (int i = 0; i < 8; i++) { // eight squares at a time
                const __mmask8 here = occ >> 8 * i, same = (occThan & ~chg) >> 8 * i;
                const __m512i common = _mm512_maskz_andnot_epi64(same, c, _mm512_loadu_si512(than[k] + 8 * i)),
                              d = _mm512_maskz_andnot_epi64(here, common, _mm512_loadu_si512(from[k] + 8 * i));
                const __mmask8 nz = _mm512_test_epi64_mask(d, d);
                any = _mm512_or_si512(any, d);
                touched |= (u64)nz << 8 * i;
                _mm512_storeu_si512(w + rows, _mm512_maskz_compress_epi64(nz, d));
                _mm_storel_epi64((__m128i*)(sq + rows), _mm_maskz_compress_epi8(nz, _mm_loadl_epi64((const __m128i*)(Same.s + 8 * i))));
                _mm_storel_epi64((__m128i*)(kind + rows), _mm_set1_epi8(k));
                rows += __builtin_popcount(nz);
            }
        touched |= _mm512_reduce_or_epi64(any);
        const __m512i id0 = _mm512_load_si512(Same.s);
        int n = at;
        for (int i = 0; i < rows; i++) {
            const int s = sq[i];
            const u64 a = live >> s & 1 ? w[i] : 0, b = w[i] & live;
            const __m128i S = _mm_set1_epi8(s), K = _mm_set1_epi8(kind[i]);
            _mm_storeu_si128((__m128i*)(dst + n), S); // the links as seen by the piece that has them
            _mm_storeu_si128((__m128i*)(oth + n), _mm512_castsi512_si128(_mm512_maskz_compress_epi8(a, id0)));
            _mm_storeu_si128((__m128i*)(kd + n), K);
            n += __builtin_popcountll(a);
            _mm_storeu_si128((__m128i*)(dst + n), _mm512_castsi512_si128(_mm512_maskz_compress_epi8(b, id0))); // and by the other end
            _mm_storeu_si128((__m128i*)(oth + n), S);
            _mm_storeu_si128((__m128i*)(kd + n), _mm_add_epi8(K, _mm_set1_epi8(2)));
            n += __builtin_popcountll(b);
        }
        // linkRow() for 32 entries at a time
        const __m512i board = _mm512_loadu_si512(pc), move = _mm512_load_si512(to), seven = _mm512_set1_epi16(7), eight = _mm512_set1_epi16(8);
        for (int i = at; i < n; i += 32) {
            const __m512i D = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(dst + i))),
                          O = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(oth + i))),
                          K = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(kd + i))), low = _mm512_set1_epi16(255);
            const __m512i V = _mm512_and_si512(low, _mm512_permutexvar_epi8(D, board)), Q = _mm512_and_si512(low, _mm512_permutexvar_epi8(O, board));
            const __mmask32 black = _mm512_test_epi16_mask(V, eight), enemy = _mm512_test_epi16_mask(_mm512_xor_si512(V, Q), eight);
            __m512i x = _mm512_xor_si512(O, _mm512_mask_blend_epi16(black, _mm512_set1_epi16(NET_MIRROR ? mir[0] : 0), _mm512_set1_epi16(NET_MIRROR ? mir[1] ^ 56 : 56)));
            __m512i t = _mm512_sub_epi16(_mm512_and_si512(Q, seven), _mm512_set1_epi16(1));
            t = _mm512_mask_add_epi16(t, enemy, t, _mm512_set1_epi16(6));
            if (NET_TYPED)
                t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_and_si512(V, seven), _mm512_set1_epi16(1)), _mm512_set1_epi16(12)));
            x = _mm512_add_epi16(x, _mm512_slli_epi16(t, 6));
            _mm512_storeu_si512(id + i, _mm512_add_epi16(_mm512_slli_epi16(x, 2), K));
            _mm256_storeu_si256((__m256i*)(dst + i), _mm512_cvtepi16_epi8(_mm512_permutexvar_epi8(D, move)));
        }
        return n;
    }
    // Links that P has and S has not, then the other way round. live = squares of P whose piece still has a state in S, to = the
    // square where that piece is now.
    void changes(const NetState& P, const NetState& S, u64 chg, u64 live, const u8* to) {
        const u64 *const o[2] = {P.att, P.xr}, *const n[2] = {S.att, S.xr};
        del = find(o, n, P.pc, S.mir, P.occ, S.occ, chg, live, to, 0);
        all = find(n, o, S.pc, S.mir, S.occ, P.occ, chg, ~0ull, Same.s, del);
    }
    void every(const NetState& S) {
        const u64* const n[2] = {S.att, S.xr};
        all = find(n, n, S.pc, S.mir, S.occ, 0, ~0ull, ~0ull, Same.s, 0);
    }
    template <int D, int E> void apply(i16 (*y)[D], int off, const i8 (*e)[4][E]) const {
        for (int i = 0; i < del; i++) one<E / 32, false>(y[dst[i]] + off, e[0][id[i]]);
        for (int i = del; i < all; i++) one<E / 32, true>(y[dst[i]] + off, e[0][id[i]]);
    }
    template <int G, bool ADD> static void one(i16* y, const i8* w) {
        for (int g = 0; g < G; g++) {
            const __m512i a = _mm512_load_si512(y + 32 * g), b = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i*)(w + 32 * g)));
            _mm512_store_si512(y + 32 * g, ADD ? _mm512_add_epi16(a, b) : _mm512_sub_epi16(a, b));
        }
    }
};
template <int G> static inline void copyRow(i16* to, const i16* from) {
    for (int g = 0; g < G; g++) _mm512_store_si512(to + 32 * g, _mm512_load_si512(from + 32 * g));
}
static inline void sameRows(const i16* const* from, const i16** to) {
    for (int i = 0; i < 64; i += 8) _mm512_storeu_si512(to + i, _mm512_loadu_si512(from + i));
}
// sum over all pieces per view, G registers of 32 channels: old sum - gone + born
template <int G, int W>
static inline void updateA(const NetState& P, NetState& S, u64 gone, u64 born, int off, const i16 (*w)[W]) {
    int s;
    for (int v = 0; v < 2; v++) {
        __m512i a[G];
        for (int g = 0; g < G; g++) a[g] = _mm512_load_si512(P.A[v] + off + 32 * g);
        FORB(s, gone) {
            const i16* x = w[key(P.pc[s], s ^ MIR(S, v), v)];
            for (int g = 0; g < G; g++) a[g] = _mm512_sub_epi16(a[g], _mm512_load_si512(x + 32 * g));
        }
        FORB(s, born) {
            const i16* x = w[key(S.pc[s], s ^ MIR(S, v), v)];
            for (int g = 0; g < G; g++) a[g] = _mm512_add_epi16(a[g], _mm512_load_si512(x + 32 * g));
        }
        for (int g = 0; g < G; g++) _mm512_store_si512(S.A[v] + off + 32 * g, a[g]);
    }
}
template <int W> static inline void refreshA(NetState& S, int off, const i16 (*w)[W]) {
    int s;
    for (int v = 0; v < 2; v++) {
        memset(S.A[v] + off, 0, 2 * W);
        FORB(s, S.occ) {
            const i16* x = w[key(S.pc[s], s ^ MIR(S, v), v)];
            for (int d = 0; d < W; d++) S.A[v][off + d] += x[d];
        }
    }
}
} // namespace net
