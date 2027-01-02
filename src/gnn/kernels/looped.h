// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Looped edge transformer. Tokens = pieces. int8/int16, AVX-512 VNNI. See docs/DESIGN.md.
//   embedding  Y_i = b[own(i)] + A[colour(i)] + sum over links e[key(j)][r]      channels: gate GT | query 8x8 | key 8x8
//   loop       a_ij = relu(q_i.k_j/16 + G[link bits of i,j] + t/8), heads 0-3 look at friends, 4-7 at enemies
//              gate_i += 4*o*sum_j a_ij*clip(gate_j);  z_i = clip(gate_i[0:W])*clip(gate_i[W:GT]), W = GT/2
//              the next loop starts from Y + W*z
//   read-out   z pooled by colour and piece type, then the head.
// Kinds 68 and 78 have a W and an o of their own for the third loop, kind 88 for every loop. Kinds 58 and 78 add a vector for every
// other piece on the board (its side, its type, where it stands from here) to the gate that the loops start from.
// Kinds 98 and 99 add two vectors to the embedding: where the own king and the enemy king stand as seen from the piece (king rows).
// Kinds 108 and 109 add a vector for every other piece on the board to the gate of the embedding (distance rows): by the type of the
// piece itself and the side, type and offset of the other one.
// SHARED=1: the attention weights of loop 1 are reused in later loops and W*z only goes to the gate (this is the tested net).
#include "head.h"
#include "links.h"
#include <atomic>
#include <cstdio>
#ifndef SHARED
#define SHARED 1
#endif
#ifndef LOOPS
#define LOOPS 2
#endif
namespace net {
constexpr int GT = NET_GATE, D = GT + 128, W = GT / 2, R = D / 32, IN = 12 * W; // gate channels GT = 128, 192 or 256, then queries and keys
constexpr int ONE = NET_ONE; // 1.0 in the states of the pieces
static_assert(ONE == 127 || (ONE == 254 && NET_RANGE && NET_BITS > 0 && !NET_LINKS));
constexpr int GR = GT / 32, HW = GT / 8, PP = GT / 128;                          // registers per gate row, gate channels per head, see HI
using State = NetState;
// Scale of the int8 queries and keys. Long training makes them larger: with 45.25 (range +-2.8) 20% of the values of let2h were
// cut off, 6% in v2. So let2h uses 32 (range +-4). QSH is the matching shift of the attention scores.
constexpr float QKS = NET_MIRROR && SHARED ? 32.f : 45.25f;
// let2t keeps that scale in the sums, but its queries and keys are shifted down by QD = 2 bits to 8 (range +-16) before they become
// int8: after 2 billion positions 47% of the values lie beyond +-4 and 15% beyond +-8. Finer steps gain nothing.
#ifndef QDOWN
#define QDOWN (NET_TYPED && SHARED ? 2 : 0)
#endif
constexpr int QD = QDOWN;
constexpr int QSH = (NET_MIRROR && SHARED ? 6 : 7) - 2 * QD;
// Scale of the uint8 attention weights: 256 = 1.0, or 128 = 1.0 (AH = 1) for let2h, where 12% of the weights exceed 1.
// let2t uses 16 = 1.0 (AH = 4): 41% of the weights of the 2-billion net exceed 2 and 15% exceed 4.
// Nets trained on less than 100 million positions have smaller queries, keys and attention weights: build those with QDOWN=0, ASHIFT=2.
#ifndef ASHIFT
#define ASHIFT (NET_TYPED && SHARED ? 4 : NET_MIRROR && SHARED ? 1 : 0)
#endif
constexpr int AH = ASHIFT;
// The weighted sums must fit in int16: MS extra bits of shift, made up for in the scale of o. Without it they end at 32.
// With 2 the values of o end at 0.5. Nets trained on less than 100 million positions still have larger ones: build those with MSUM=1.
#ifndef MSUM
#define MSUM (NET_TYPED && SHARED ? 2 : 0)
#endif
constexpr int MS = MSUM;
// Which W a loop after the first starts from, which o it uses, and how many there are.
static constexpr int wSet(int l) { return NET_OWNALL ? l - 1 : NET_OWN3 ? l == 2 : 0; }
static constexpr int oSet(int l) { return NET_OWNALL ? l : NET_OWN3 ? l == 2 : 0; }
constexpr int WSETS = wSet(LOOPS - 1) + 1, OSETS = oSet(LOOPS - 1) + 1;
static_assert(!(NET_OWN3 || NET_OWNALL || NET_PAIR) || (SHARED && GT == 128 && LOOPS > (NET_OWN3 ? 2 : 1)));
static inline __m512i qkDown(__m512i x) { return QD ? _mm512_srai_epi16(_mm512_add_epi16(x, _mm512_set1_epi16(1 << QD >> 1)), QD) : x; }
// Nets that only have pair rows keep them in another order, see Rows
static constexpr bool PackedRows = NET_SINGLE && !NET_LINKS;
static constexpr int inRow(int k) { return PackedRows ? (k & ~63) + (k & 31) * 2 + (k >> 5 & 1) : k; }
static constexpr i8 plus128(int k, i8 x) { return PackedRows && !(k & 32) ? i8(x ^ 0x80) : x; } // 128 more or 128 less, as a byte
constexpr int PairRows = 6 * 12 * 225;
// rows per part of NET_FACTS, as in trainer/facts.h
constexpr int FactRows[] = {12 * 36, 12 * 36 * 4, 12 * 28, 12 * 4, 12 * 12, 2 * 6 * 9, 2 * 16, 2 * 8 * 36, 12 * 11, 12 * 3, 12 * 6, 12 * 16, 12 * 4, 2 * 36 * 3, 2 * 8 * 72}, FactParts = sizeof FactRows / sizeof *FactRows;
constexpr int factsBefore(int part) { // where the rows of a part begin
    int n = 0;
    for (int k = 0; k < part; k++) n += NET_FACTS >> k & 1 ? FactRows[k] : 0;
    return n;
}
// For NET_SPARSE: a row that stands for the usual case, so that there is none
static inline bool tellsNothing(int part, int r) {
    const int type = r / (FactRows[part] / 12) / 2; // not for the parts of only kings or pawns
    switch (part) {
    case 1: { // not attacked. Without the outcome of exchanges (part 10) also if the other side loses more than it can win back
        constexpr int price[6] = {0, 1, 3, 5, 9, 100}, cost[6] = {1, 3, 3, 5, 9, 100};
        const int attacker = r / 24 % 6, defender = r / 4 % 6;
        return !attacker || (!(NET_FACTS & 1024) && (type == 5 || (defender && price[attacker] - cost[type] >= price[defender])));
    }
    case 2: return type == 0 || type == 5 || r % 28 > 3;     // enough squares to go to
    case 3: return r % 4 == 0;
    case 4: return r % 2 == 0;                               // attacks nothing that is worth more or has no defender
    case 6: return r % 16 == 0;
    case 7: return r / 18 % 2 == 0;                          // not passed
    case 8: return r % 11 == 0;
    case 10: return r % 6 == 0;
    case 11: return type == 0 || type == 5 || r % 16 > 1;
    case 12: return r % 4 == 0;
    default: return false;
    }
}
struct Net {
    // The gate channels, needed at every eval, and the queries and keys (..q), needed when the loops run, have tables of their own.
    alignas(64) i16 v[768][GT], vq[768][D - GT];
    alignas(64) i16 b[384][GT], bq[384][D - GT];
    alignas(64) i8 e[LINKS][4][GT], eq[LINKS][4][D - GT];
    QHead<IN, (NET_RANGE > 0), NET_NEURONS, NET_DEEP> h;
    i32 psq[768];
    alignas(64) i32 G[8][16];
    i32 thr[8];
    alignas(64) i16 o[OSETS][GT];
    alignas(64) i8 lw[WSETS][W / 4][D / 16][64];
    alignas(64) i32 lb[WSETS][D];
    i8 lraw[WSETS][D][W];
    alignas(64) i8 u[NET_PAIR ? 2 * 6 * 225 : 1][GT]; // [enemy][type][offset], see pairRows
    alignas(64) i8 kr[NET_KINGS ? 2 * 6 * 225 : 1][GT], krq[NET_KINGS ? 2 * 6 * 225 : 1][D - GT]; // see kingRow
#if NET_SYM // offsets to the left and to the right share a row, and without pawns also those up and down: 5840 rows instead of 16200
    u16 rowAt[6 * 12 * 225];
    const i8* row(int r) const { return dr[rowAt[r]]; }
#else
    const i8* row(int r) const { return dr[r]; }
#endif
    unsigned number = 0; // of this net, for what is kept between evaluations. Set in api.cpp
    alignas(64) i8 dr[NET_EXACT ? 384 * 768 : NET_DIST ? (NET_LINES ? 2 : 1) * PairRows : 1][GT]; // [type of this piece][enemy][type][offset], see distances. Kind 138: [type, square][enemy][type][square]
    alignas(64) i8 lr[NET_LINES ? PairRows : 1][GT]; // what changes when a line opens: the second half of dr (open line) minus the first one
    // The second round: messages, by the same rows as dr, in steps of 1/2064; the products of a piece to its own state, in steps of 1/129
    // and in groups of 4 inputs; what is added to every state, in steps of 1/8128
    alignas(64) i16 m2[NET_ROUND2 ? PairRows : 1][GT];
    alignas(64) i8 w2[NET_ROUND2 ? W / 4 : 1][GT][4];
    alignas(64) i32 c2[GT];
    bool own2; // w2 is not zero
    alignas(64) i16 fact[NET_FACTS ? factsBefore(FactParts) : 1][GT];
    // sums of the rows of two parts, so that there is less to add: 3 and 4, 5 and 9, 10 (or 12) and 11
    alignas(64) i16 move[NET_FACTS & 12 ? 12 * 28 * 4 : 1][GT], aim[NET_FACTS & 272 ? 12 * 12 * 11 : 1][GT], risk[NET_FACTS & 2048 ? 12 * 16 * 6 : NET_FACTS & 1536 ? 12 * 3 * 6 : 1][GT];
    void joinFacts(i16 (*to)[GT], int a, int rowsA, int b, int rowsB) { // per type and side to move: every row of part a with every row of part b
        for (int who = 0; who < 12; who++)
            for (int i = 0; i < rowsA; i++)
                for (int j = 0; j < rowsB; j++, to++)
                    for (int k = 0; k < GT; k++)
                        (*to)[k] = i16((NET_FACTS >> a & 1 ? fact[factsBefore(a) + who * rowsA + i][k] : 0) + (NET_FACTS >> b & 1 ? fact[factsBefore(b) + who * rowsB + j][k] : 0));
    }
    // [colour * 2 + mirrored][type of the looking piece][its square][head][square it looks at], 1.0 in the attention score = 16
    alignas(64) i8 geo[NET_GEO ? 4 : 1][6][NET_GEO ? 64 : 1][8][64];
    static float cs(int d) { return d < GT ? float(ONE) : QKS; }
    const float* load(const float* f) {
        constexpr int F = NET_SINGLE ? GT : D; // channels in the file
        for (int c = 0; c < 769; c++, f += F)
            if (c < 768)
                for (int d = 0; d < F; d++) (d < GT ? v[c][d] : vq[c][d - GT]) = q16(f[d], cs(d));
        for (int c = 0; c < 385; c++, f += F)
            if (c < 384)
                for (int d = 0; d < F; d++) (d < GT ? b[c][d] : bq[c][d - GT]) = q16(f[d], cs(d));
        if (NET_EXACT) { // no links and no attention in the file
            for (auto& r : dr)
                for (int k = 0; k < GT; k++) r[inRow(k)] = plus128(k, q8(*f++, 127));
            loadPsqt(f, psq);
            h.load(f, 31.5f, 4);
            return f;
        }
        for (int t = 0; t < 4; t++)
            for (int y = 0; y < LINKS; y += 768)
                for (int c = 0; c < 769; c++, f += F)
                    if (c < 768)
                        for (int d = 0; d < F; d++) (d < GT ? e[y + c][t][d] : eq[y + c][t][d - GT]) = q8(f[d], cs(d));
        for (int r = 0; r < 16; r++)
            for (int h = 0; h < 8; h++) G[h][r] = std::lrintf(*f++ * (256 << QSH));
        for (int h = 0; h < 8; h++) thr[h] = std::lrintf(*f++ * (32 << QSH)) + (1 << (QSH + AH) >> 1);
        loadO(f, 0);
        loadW(f, 0, F);
        if (NET_GEO) {
            for (int c = 0; c < 4; c++)
                for (int t = 0; t < 6; t++)
                    for (int a = 0; a < 64; a++)
                        for (int b = 0; b < 64; b++) {
                            const int flip = (c >> 1) * 56 ^ (c & 1) * 7, x = a ^ flip, y = b ^ flip,
                                      o = ((y >> 3) - (x >> 3) + 7) * 15 + (y & 7) - (x & 7) + 7;
                            for (int h = 0; h < 8; h++) geo[c][t][a][h][b] = q8(f[(t * 225 + o) * 8 + h], 128);
                        }
            f += 6 * 225 * 8;
        }
        loadPsqt(f, psq);
        h.load(f, 31.5f * (1 << NET_FINE), NET_RANGE ? 8 : 4, NET_RANGE ? IN / 12 : 0); // there can be eight pawns, so their steps are twice as large if the file says nothing else
        if (NET_DIRECT) h.loadDirect(f); // in slots that other kinds do not use
        if (NET_PAIR || NET_OWN3 || NET_OWNALL || NET_KINGS || NET_DIST) f += 128 + 128 + 256 * 32 + 256 + 256 + 8; // a head that is not used
        if (NET_DEEP) h.loadDeep(f), f += 8 * 32 * (h.MORE + 2);
        if (NET_PAIR)
            for (auto& r : u)
                for (auto& x : r) x = q8(*f++, 127);
        for (int i = 1; i < WSETS; i++) {
            loadW(f, i, GT);
            if (NET_OWN3) loadO(f, i);
        }
        if (NET_OWNALL)
            for (int i = 1; i < OSETS; i++) loadO(f, i);
        if (NET_KINGS)
            for (int r = 0; r < 2 * 6 * 225; r++)
                for (int d = 0; d < D; d++, f++) (d < GT ? kr[r][d] : krq[r][d - GT]) = q8(*f, cs(d));
        if (NET_LINES || NET_BIG) {
            if (!NET_LINES)
                for (auto& r : dr)
                    for (int k = 0; k < GT; k++) r[inRow(k)] = plus128(k, q8(*f++, ONE));
            for (int r = 0; NET_LINES && r < PairRows; r++)
                for (int k = 0; k < GT; k++, f++) {
                    const int a = q8(f[0], ONE), b = std::clamp<int>(q8(f[0] + f[PairRows * GT], ONE), a - 127, a + 127); // the difference has to fit into 8 bits too
                    dr[r][inRow(k)] = plus128(k, a), dr[PairRows + r][inRow(k)] = plus128(k, b), lr[r][inRow(k)] = plus128(k, b - a);
                }
            if (NET_LINES) f += PairRows * GT;
            if (NET_FACTS)
                for (auto& r : fact)
                    for (auto& x : r) x = i16(std::clamp<int>(int(lrintf(*f++ * ONE)), -16383, 16383));
            if (NET_SPARSE && !NET_WHOLE)
                for (int part = 0; part < FactParts; part++)
                    for (int r = 0; (NET_FACTS >> part & 1) && r < FactRows[part]; r++)
                        if (tellsNothing(part, r)) memset(fact[factsBefore(part) + r], 0, sizeof *fact);
            if (NET_FACTS & 12) joinFacts(move, 2, 28, 3, 4);
            if (NET_FACTS & 272) joinFacts(aim, 4, 12, 8, 11);
            if (NET_FACTS & 2048) joinFacts(risk, 11, 16, 10, 6);
            else if (NET_FACTS & 1536) joinFacts(risk, 9, 3, 10, 6);
            if (NET_ROUND2) {
                const auto steps = [](float x, float one, int most) { return std::clamp<int>(int(lrintf(x * one)), -most, most); };
                for (auto& r : m2)
                    for (auto& x : r) x = i16(steps(*f++, 32768.f * ONE / (16 * 252), 32767));
                const float *w = f, *bias = f + W * GT;
                own2 = false;
                for (int j = 0; j < GT; j++) {
                    const int to = (j & ~31) + (j >> 2 & 1) * 16 + (j >> 3 & 3) * 4 + (j & 3); // packing 32 to 16 bits mixes the numbers like this
                    c2[to] = steps(bias[j], 32 * ONE, 1 << 24) + 16;
                    for (int k = 0; k < W; k++) {
                        const int x = steps(w[k * GT + j], 32.f * ONE / 63, 127);
                        w2[k / 4][to][k % 4] = i8(x), c2[to] -= 128 * x, own2 |= x != 0;
                    }
                }
                f += (W + 1) * GT;
            }
        } else if (NET_DIST)
            for (auto& r : dr)
                for (int k = 0; k < GT; k++) r[inRow(k)] = plus128(k, q8(*f++, ONE));
#if NET_SYM
        int rows = 0, differ = 0;
        for (int pair = 0; pair < 72; pair++) {
            const bool pawn = pair / 12 == 0 || pair % 6 == 0;
            const auto first = [&](int o) { return pair * 225 + (pawn ? o / 15 : 7 + std::abs(o / 15 - 7)) * 15 + 7 + std::abs(o % 15 - 7); };
            for (int o = 0; o < 225; o++) differ += memcmp(dr[pair * 225 + o], dr[first(o)], GT) != 0;
            for (int o = 0; o < 225; o++)
                if (first(o) == pair * 225 + o) memmove(dr[rows], dr[first(o)], GT), rowAt[first(o)] = rows++;
            for (int o = 0; o < 225; o++) rowAt[pair * 225 + o] = rowAt[first(o)];
        }
        if (differ) fprintf(stderr, "net: %d rows differ from their mirror image, this net was not trained with shared rows\n", differ);
#endif
        return f;
    }
    void loadO(const float*& f, int i) {
        int cut = 0;
        for (int d = 0; d < GT; d++, f++) o[i][d] = q16(*f, 16384 << MS), cut += std::abs(*f) * (16384 << MS) > 32767;
        if (cut) fprintf(stderr, "net: %d of the %d attention output weights are beyond the range of this build, see MSUM in looped.h\n", cut, GT);
    }
    void loadW(const float*& f, int i, int n) { // n = channels in the file
        for (int k = 0; k < W; k++)
            for (int c = 0; c < n; c++) lraw[i][c][k] = q8(*f++, c < GT ? 64.5f : 91.9f);
        for (int k = 0; k < W; k++)
            for (int c = 0; c < n; c++) lw[i][k / 4][c / 16][(c % 16) * 4 + k % 4] = lraw[i][c][k];
        for (int c = 0; c < n; c++) lb[i][c] = std::lrintf(*f++ * (c < GT ? 127 * 64 : QKS * 256)) + (c < GT ? 32 : 128);
    }
};
static inline int ownRow(const State& S, int s) { return own(S.pc[s], s ^ MIR(S, S.pc[s] >> 3)); }
// Where one piece stands as seen from another, for king rows and pair rows: (ranks + 7) * 15 + files + 7, on the board as the side of
// the looking piece sees it. at[view][s] = 15 * rank + file of square s, so the offset is a difference of two codes plus 112.
struct SquareCodes {
    i16 at[4][64]; // [colour * 2 + mirrored]
    i16 square[4][64];
    constexpr SquareCodes() : at(), square() {
        for (int c = 0; c < 4; c++)
            for (int s = 0; s < 64; s++) {
                const int x = s ^ ((c >> 1) * 56) ^ ((c & 1) * 7);
                at[c][s] = (x >> 3) * 15 + (x & 7);
                square[c][s] = x;
            }
    }
};
static constexpr SquareCodes Codes;
static inline int offsetOf(const State& S, int s, int other) {
    const int c = S.pc[s] >> 3;
    const i16* code = Codes.at[c * 2 + (MIR(S, c) != 0)];
    return code[other] - code[s] + 112;
}
static inline int kingRow(const State& S, int s, int enemy) {
    const int pc = S.pc[s];
    return (enemy * 6 + (pc & 7) - 1) * 225 + offsetOf(S, s, S.king[pc >> 3 ^ enemy]);
}
static inline __m512i wide(const i8* p) { return _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i*)p)); }
// the part of a row that only depends on the piece itself (and the kings), G registers
template <int G, int E> static inline void startRow(const State& S, int s, i16* to, const i16 (*b)[E], const i8 (*kr)[E]) {
    const i16* x = b[ownRow(S, s)];
    if (!NET_KINGS) {
        copyRow<G>(to, x);
        return;
    }
    const i8 *p = kr[kingRow(S, s, 0)], *q = kr[kingRow(S, s, 1)];
    for (int g = 0; g < G; g++)
        _mm512_store_si512(to + 32 * g, _mm512_add_epi16(_mm512_load_si512(x + 32 * g), _mm512_add_epi16(wide(p + 32 * g), wide(q + 32 * g))));
}
// After a move of a king all rows change. For a piece that has not moved: to = from with the new places of the kings.
template <int G, int E> static inline void kingsMoved(const State& P, const State& S, int s, const i16* from, i16* to, const i8 (*kr)[E]) {
    __m512i a[G];
    for (int g = 0; g < G; g++) a[g] = _mm512_load_si512(from + 32 * g);
    for (int enemy = 0; enemy < 2; enemy++) {
        const int k = (S.pc[s] >> 3) ^ enemy;
        if (P.king[k] == S.king[k]) continue;
        const i8 *p = kr[kingRow(P, s, enemy)], *q = kr[kingRow(S, s, enemy)];
        for (int g = 0; g < G; g++) a[g] = _mm512_add_epi16(a[g], _mm512_sub_epi16(wide(q + 32 * g), wide(p + 32 * g)));
    }
    for (int g = 0; g < G; g++) _mm512_store_si512(to + 32 * g, a[g]);
}
static inline bool kingMoved(const State& P, const State& S) { return NET_KINGS && (P.king[0] != S.king[0] || P.king[1] != S.king[1]); }
// ---- distance rows. The number of the row for a piece on s that looks at one on t has a part for each of the two:
// (type of s * 2700 - code(s)) + ((enemy * 6 + type of t) * 225 + code(t) + 112). Places holds the second part of every piece.
static constexpr struct PlaceTypes {
    alignas(64) i16 v[2][32];
    constexpr PlaceTypes() : v() {
        for (int c = 0; c < 2; c++)
            for (int p = 0; p < 32; p++) v[c][p] = (((p >> 3 & 1) != c) * 6 + (p & 7) - 1) * (NET_EXACT ? 64 : 225) + (NET_EXACT ? 0 : 112);
    }
} PlaceType;
static inline int place(const State& S, int c, int s) { return (NET_EXACT ? Codes.square : Codes.at)[c * 2 + (MIR(S, c) != 0)][s] + PlaceType.v[c][S.pc[s]]; }
struct Places {
    alignas(64) i16 at[2][64]; // [side that looks]
    Places(const State& S, const u8* pc) {
        for (int c = 0; c < 2; c++)
            for (int i = 0; i < 64; i += 32)
                _mm512_store_si512(at[c] + i, _mm512_add_epi16(_mm512_loadu_si512((NET_EXACT ? Codes.square : Codes.at)[c * 2 + (MIR(S, c) != 0)] + i),
                                                               _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(pc + i))),
                                                                                        _mm512_load_si512(PlaceType.v[c]))));
    }
};
static inline int looking(const State& S, int pc, int s) { return NET_EXACT ? own(pc, s ^ MIR(S, pc >> 3)) * 768 : ((pc & 7) - 1) * 2700 - Codes.at[(pc >> 3) * 2 + (MIR(S, pc >> 3) != 0)][s]; }
template <bool ADD> static inline void distance(const Net& N, int row, __m512i* a) {
#pragma GCC unroll 8
    for (int g = 0; g < GR; g++) a[g] = ADD ? _mm512_add_epi16(a[g], wide(N.row(row) + 32 * g)) : _mm512_sub_epi16(a[g], wide(N.row(row) + 32 * g));
}
// Sum of pair rows. A row is stored so that the 16 bits of every two neighbours are channel k + 128 (low byte, 0 to 255) and channel k + 32
// (high byte). The sums of the 16 bits and of the high bytes together give both channels exactly: 2 loads per row instead of 4, no widening.
struct Rows {
    __m512i all[GR / 2], high[GR / 2];
    Rows(int n) { // n = rows added minus rows subtracted
        for (int g = 0; g < GR / 2; g++) all[g] = _mm512_set1_epi16(-128 * n), high[g] = _mm512_setzero_si512();
    }
    template <bool ADD> void take(const i8* row) {
#pragma GCC unroll 4
        for (int g = 0; g < GR / 2; g++) {
            const __m512i x = _mm512_load_si512(row + 64 * g), h = _mm512_srai_epi16(x, 8);
            all[g] = ADD ? _mm512_add_epi16(all[g], x) : _mm512_sub_epi16(all[g], x);
            high[g] = ADD ? _mm512_add_epi16(high[g], h) : _mm512_sub_epi16(high[g], h);
        }
    }
    void addTo(__m512i* a) const {
#pragma GCC unroll 4
        for (int g = 0; g < GR / 2; g++) {
            a[2 * g] = _mm512_add_epi16(a[2 * g], _mm512_sub_epi16(all[g], _mm512_slli_epi16(high[g], 8)));
            a[2 * g + 1] = _mm512_add_epi16(a[2 * g + 1], high[g]);
        }
    }
};
template <int G> static inline void loadRow(__m512i* a, const i16* from) {
    for (int g = 0; g < G; g++) a[g] = _mm512_load_si512(from + 32 * g);
}
template <int G> static inline void storeRow(i16* to, const __m512i* a) {
    for (int g = 0; g < G; g++) _mm512_store_si512(to + 32 * g, a[g]);
}
// Pieces "gone" from P and "born" in S change a row of every piece in K, which has not moved: to = from with the new rows
template <int E> static inline void distancesMoved(const Net& N, const State& P, const State& S, u64 gone, u64 born, u64 K, const i16** from, i16 (*to)[E]) {
    const Places now(S, S.pc), was(P, P.pc);
    int in[2][32], out[2][32], ni = 0, no = 0, s, t;
    FORB(t, born) in[0][ni] = now.at[0][t], in[1][ni++] = now.at[1][t];
    FORB(t, gone) out[0][no] = was.at[0][t], out[1][no++] = was.at[1][t];
    FORB(s, K) {
        const int pc = S.pc[s], c = pc >> 3, base = looking(S, pc, s);
        __m512i a[GR];
        loadRow<GR>(a, from[s]);
        for (int k = 0; k < ni; k++) distance<true>(N, base + in[c][k], a);
        for (int k = 0; k < no; k++) distance<false>(N, base + out[c][k], a);
        storeRow<GR>(to[s], a);
        if (E > GT) copyRow<(E - GT) / 32>(to[s] + GT, from[s] + GT);
        from[s] = to[s];
    }
}
// Open lines (see NET_LINES) only change the row of the piece that is attacked or defended.
#if NET_LINES || NET_FACTS
// From a square in the 8 directions: up, right, up right, up left, then the opposite ones in the same order. So number k & 3 is the line,
// the first four go to higher squares, and 0, 1, 4 and 5 are the ones a rook moves in.
struct Rays {
    alignas(64) u64 v[64][8];
    constexpr Rays() : v() {
        const int dx[] = {0, 1, 1, -1}, dy[] = {1, 0, 1, 1};
        for (int s = 0; s < 64; s++)
            for (int k = 0; k < 8; k++) {
                const int g = k < 4 ? 1 : -1;
                for (int x = (s & 7) + g * dx[k & 3], y = (s >> 3) + g * dy[k & 3]; x >= 0 && x < 8 && y >= 0 && y < 8; x += g * dx[k & 3], y += g * dy[k & 3])
                    v[s][k] |= 1ull << (y * 8 + x);
            }
    }
};
static constexpr Rays Ray;
// the first piece of occ in every direction, as a bit, or 0
static inline __m512i nearest(int s, u64 occ) {
    const __m512i x = _mm512_and_si512(_mm512_load_si512(Ray.v[s]), _mm512_set1_epi64(occ));
    return _mm512_mask_srlv_epi64(_mm512_and_si512(x, _mm512_sub_epi64(_mm512_setzero_si512(), x)), 0xF0, _mm512_set1_epi64(1ull << 63), _mm512_lzcnt_epi64(x));
}
// per direction, the pieces that move in it
static inline __m512i sliders(const State& S) {
    const __m512i pc = _mm512_and_si512(_mm512_loadu_si512(S.pc), _mm512_set1_epi8(7));
    const u64 q = _mm512_cmpeq_epi8_mask(pc, _mm512_set1_epi8(5)), b = _mm512_cmpeq_epi8_mask(pc, _mm512_set1_epi8(3)) | q, r = _mm512_cmpeq_epi8_mask(pc, _mm512_set1_epi8(4)) | q;
    return _mm512_mask_set1_epi64(_mm512_set1_epi64(r), 0xCC, b);
}
#endif
#if NET_LINES
static inline u64 linesTo(const State& S, int s, __m512i slide) { // the sliders that attack or defend s
    const __m512i x = nearest(s, S.occ);
    return _mm512_reduce_or_epi64(_mm512_and_si512(x, slide));
}
static inline u64 linesTo(const State& S, int s) { return linesTo(S, s, sliders(S)); }
static inline u64 linesFrom(const State& S, int s) { // the pieces that a slider on s attacks or defends
    static constexpr u8 moves[8] = {0, 0, 0, 0xCC, 0x33, 0xFF, 0, 0};
    const __mmask8 m = moves[S.pc[s] & 7];
    return m ? _mm512_reduce_or_epi64(_mm512_maskz_mov_epi64(m, nearest(s, S.occ))) : 0;
}
#else
static inline u64 linesTo(const State&, int) { return 0; }
static inline u64 linesFrom(const State&, int) { return 0; }
#endif
static inline int openRow(u64 open, int t) { return NET_LINES ? PairRows * int(open >> t & 1) : 0; }
// the gate of a piece that only depends on where the pieces stand: its own row and its king rows or distance rows
static inline void startGate(const Net& N, const State& S, int s, i16* to) {
    startRow<GR>(S, s, to, N.b, N.kr);
    if (NET_DIST) {
        const Places now(S, S.pc);
        const int pc = S.pc[s], base = looking(S, pc, s);
        int t;
        __m512i a[GR];
        loadRow<GR>(a, to);
        if (PackedRows) {
            Rows r(__builtin_popcountll(S.occ) - 1);
            const u64 open = linesTo(S, s);
            FORB(t, S.occ & ~(1ull << s)) r.take<true>(N.row(base + now.at[pc >> 3][t] + openRow(open, t)));
            r.addTo(a);
        } else
            FORB(t, S.occ & ~(1ull << s)) distance<true>(N, base + now.at[pc >> 3][t], a);
        storeRow<GR>(to, a);
    }
}
// startGate of a piece that has moved from t to s, minus what it was before, plus from. K: the pieces that have not moved
static inline void gateMoved(const Net& N, const State& P, const State& S, int t, int s, u64 K, const i16* from, i16* to) {
    const Places now(S, S.pc), was(P, P.pc);
    const int pc = S.pc[s], c = pc >> 3, bn = looking(S, pc, s), bo = looking(S, pc, t);
    const i16 *x = N.b[ownRow(S, s)], *y = N.b[ownRow(P, t)];
    __m512i a[GR];
    int q;
    for (int g = 0; g < GR; g++)
        a[g] = _mm512_add_epi16(_mm512_load_si512(from + 32 * g), _mm512_sub_epi16(_mm512_load_si512(x + 32 * g), _mm512_load_si512(y + 32 * g)));
    FORB(q, K) distance<true>(N, bn + now.at[c][q], a), distance<false>(N, bo + now.at[c][q], a);
    FORB(q, S.occ & ~K & ~(1ull << s)) distance<true>(N, bn + now.at[c][q], a);
    FORB(q, P.occ & ~K & ~(1ull << t)) distance<false>(N, bo + was.at[c][q], a);
    storeRow<GR>(to, a);
}
static inline void ownY(const Net& N, State& S, int s) {
    startGate(N, S, s, S.y[s]);
    startRow<4>(S, s, S.y[s] + GT, N.bq, N.krq);
    S.yp[s] = S.y[s];
}
static inline void refreshY(const Net& N, State& S) {
    setMirror(S);
    int s;
    refreshA(S, 0, N.v);
    refreshA(S, GT, N.vq);
    S.material = material(N.psq, S, S.pc, S.occ);
    FORB(s, S.occ) ownY(N, S, s);
    LinkList L;
    L.every(S);
    L.apply(S.y, 0, N.e);
    L.apply(S.y, GT, N.eq);
}
static inline void updateY(const Net& N, const State& P, State& S) {
    u64 chg = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(P.pc), _mm512_loadu_si512(S.pc)), gone = chg & P.occ, born = chg & S.occ;
    if (mirrorChanged(P, S) || __builtin_popcountll(gone) + __builtin_popcountll(born) > Rebuild) {
        refreshY(N, S);
        return;
    }
    int s;
    updateA<GR>(P, S, gone, born, 0, N.v);
    updateA<4>(P, S, gone, born, GT, N.vq);
    S.material = P.material - material(N.psq, S, P.pc, gone) + material(N.psq, S, S.pc, born);
    const u64 K = S.occ & ~chg;
    LinkList L;
    L.changes(P, S, chg, K, Same.s);
    sameRows(P.yp, S.yp);
    FORB(s, born) ownY(N, S, s);
    if (kingMoved(P, S))
        FORB(s, K) {
            kingsMoved<GR>(P, S, s, S.yp[s], S.y[s], N.kr);
            kingsMoved<4>(P, S, s, S.yp[s] + GT, S.y[s] + GT, N.krq);
            S.yp[s] = S.y[s];
        }
    else if (NET_DIST)
        distancesMoved(N, P, S, gone, born, K, S.yp, S.y);
    else
        FORB(s, L.touched & K) {
            copyRow<R>(S.y[s], S.yp[s]);
            S.yp[s] = S.y[s];
        }
    L.apply(S.y, 0, N.e);
    L.apply(S.y, GT, N.eq);
}
static inline void transposeB(const __m128i* a, __m128i* o) {
    __m128i x[16], y[16];
    for (int i = 0; i < 8; i++) {
        x[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]);
        x[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
    }
    for (int i = 0; i < 8; i++) {
        y[2 * i] = _mm_unpacklo_epi8(x[i], x[i + 8]);
        y[2 * i + 1] = _mm_unpackhi_epi8(x[i], x[i + 8]);
    }
    for (int i = 0; i < 8; i++) {
        x[2 * i] = _mm_unpacklo_epi8(y[i], y[i + 8]);
        x[2 * i + 1] = _mm_unpackhi_epi8(y[i], y[i + 8]);
    }
    for (int i = 0; i < 8; i++) {
        o[2 * i] = _mm_unpacklo_epi8(x[i], x[i + 8]);
        o[2 * i + 1] = _mm_unpackhi_epi8(x[i], x[i + 8]);
    }
}
static inline void transpose16(__m512i r[16]) {
    __m512i t[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 4; i++) {
        t[i] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
        t[i + 4] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xdd);
        t[i + 8] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xdd);
    }
    for (int i = 0; i < 4; i++) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
        r[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88);
        r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd);
    }
}
static inline __m512i pk8(const __m512i& a, const __m512i& b, bool u) {
    return _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7),
                                    u ? _mm512_packus_epi16(a, b) : _mm512_packs_epi16(a, b));
}
// A register holds 64 gate channels: 4 heads of 16 (one lane each), or 2 heads of 32 when GT = 256; then PP = 2 registers cover the
// four heads of one side. HI[p][g] gives every lane of register p the weights of its head for the pieces 4g to 4g + 3.
struct HeadIndex {
    alignas(64) i32 at[PP][4][16];
    constexpr HeadIndex() : at() {
        for (int p = 0; p < PP; p++)
            for (int g = 0; g < 4; g++)
                for (int k = 0; k < 16; k++) at[p][g][k] = 4 * g + (64 * p + k / 4 * 16) / HW;
    }
};
alignas(64) static constexpr HeadIndex HI;
// ---- pair rows: the sum of u[enemy][type][offset] over all other pieces, for one piece.
static inline int pairRow(const State& S, int s, int other) {
    return ((((S.pc[other] ^ S.pc[s]) >> 3) ? 6 : 0) + (S.pc[other] & 7) - 1) * 225 + offsetOf(S, s, other);
}
static inline void pairRows(const Net& N, const State& S, int s, i16* to) {
    __m512i a[GR];
    for (int g = 0; g < GR; g++) a[g] = _mm512_load_si512(to + 32 * g);
    int t;
    FORB(t, S.occ & ~(1ull << s)) {
        const i8* u = N.u[pairRow(S, s, t)];
#pragma GCC unroll 8
        for (int g = 0; g < GR; g++) a[g] = _mm512_add_epi16(a[g], wide(u + 32 * g));
    }
    for (int g = 0; g < GR; g++) _mm512_store_si512(to + 32 * g, a[g]);
}
// ---- full pass: runs the attention loops on y. If fOut is given, gate + attention result of every piece is written there (S.f).
static inline i32 fullOut(const Net& N, const State& S, int stm, i16 (*fOut)[GT] = nullptr, i16* poolOut = nullptr) {
    const __m512i zero = _mm512_setzero_si512(), mx = _mm512_set1_epi16(127), off = _mm512_set1_epi8((char)0x80),
                  ones = _mm512_set1_epi8(1);
    int s;
    // 1. Split the pieces by side: v = 0 is the side to move. sqs[v][i] = square of piece i.
    u64 side[2] = {0, 0};
    int n[2] = {0, 0};
    int sqs[2][16];
    FORB(s, S.occ) {
        int c = (S.pc[s] >> 3) ^ stm;
        if (n[c] < 16) {
            side[c] |= 1ull << s;
            sqs[c][n[c]++] = s;
        }
    }
    alignas(64) u8 at[2][64] = {}; // the squares as byte indices, for the offset preferences
    if (NET_GEO)
        for (int v = 0; v < 2; v++)
            for (int i = 0; i < n[v]; i++) at[v][i] = sqs[v][i];
    // 2. Link codes of all piece pairs as bytes: bit 0 = i attacks j, bit 1 = i x-rays j. The reversed links (bits 2 and 3) are
    //    the transposed matrix. base = y + A, the loop input.
    alignas(64) __m128i lk[2][2][16], lt[2][2][16];
    alignas(64) i16 base[2][16][D], cur[2][16][D], zz[2][16][W];
    alignas(64) __m512i rc[2][16][2];
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < n[v]; i++) {
            int q = sqs[v][i];
            const i16 *y = S.yp[q], *A = S.A[v ^ stm];
            for (int g = 0; g < R; g++)
                _mm512_store_si512(base[v][i] + 32 * g,
                                   _mm512_add_epi16(_mm512_load_si512(y + 32 * g), _mm512_load_si512(A + 32 * g)));
            if (NET_PAIR) pairRows(N, S, q, base[v][i]);
            for (int u = 0; u < 2; u++)
                lk[v][u][i] = _mm_or_si128(_mm_maskz_set1_epi8((__mmask16)_pext_u64(S.att[q], side[u]), 1),
                                           _mm_maskz_set1_epi8((__mmask16)_pext_u64(S.xr[q], side[u]), 2));
        }
    for (int v = 0; v < 2; v++)
        for (int u = 0; u < 2; u++) {
            for (int i = n[v]; i < 16; i++) lk[v][u][i] = _mm_setzero_si128();
            transposeB(lk[v][u], lt[u][v]);
        }
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < n[v]; i++)
            for (int f = 0; f < 2; f++) {
                int u = v ^ f;
                rc[v][i][f] = _mm512_cvtepu8_epi32(_mm_or_si128(lk[v][u][i], _mm_slli_epi16(lt[v][u][i], 2)));
            }
    constexpr int WZ = (SHARED ? GT : D) / 16;
    alignas(64) u8 q8[2][16][64];
    alignas(64) __m512i kp[2][16], corr[2][8], att[2][16][2];
    for (int l = 0; l < LOOPS; l++) {
        // 3. Per piece: gate input (loop 2 on: base + W*z), clipped values c8, and in the first loop queries q8 and keys kp.
        //    Keys are transposed so that one register holds one key component pair of all 16 pieces of a side.
        const bool first = l == 0 || !SHARED;
        alignas(64) u8 c8[2][16][GT];
        alignas(64) __m512i vp[2][4][2 * PP][4];
        for (int v = 0; v < 2; v++) {
            __m512i kr[16];
            for (int i = 0; i < 16; i++) kr[i] = zero;
            for (int i = 0; i < n[v]; i++) {
                i16* Y = cur[v][i];
                if (l == 0)
                    memcpy(Y, base[v][i], SHARED ? 2 * GT : 2 * D);
                else {
                    alignas(64) u8 zu[W];
                    __m512i a[D / 16];
                    for (int g = 0; g < WZ; g++) a[g] = _mm512_load_si512(N.lb[wSet(l)] + 16 * g);
                    u64 nz = 0;
                    for (int p = 0; p < W; p += 64) {
                        const __m512i x = pk8(_mm512_load_si512(zz[v][i] + p), _mm512_load_si512(zz[v][i] + p + 32), true);
                        _mm512_store_si512(zu + p, x);
                        nz |= (u64)_mm512_test_epi32_mask(x, x) << p / 4;
                    }
                    int k;
                    FORB(k, nz) {
                        __m512i x = _mm512_set1_epi32(((i32*)zu)[k]);
#pragma GCC unroll 24
                        for (int g = 0; g < WZ; g++) a[g] = _mm512_dpbusd_epi32(a[g], x, _mm512_load_si512(N.lw[wSet(l)][k][g]));
                    }
                    for (int g = 0; g < WZ / 2; g++) {
                        __m512i w = _mm512_permutexvar_epi64(
                            _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7),
                            _mm512_packs_epi32(_mm512_srai_epi32(a[2 * g], 6), _mm512_srai_epi32(a[2 * g + 1], 6)));
                        if (g >= GR) w = _mm512_srai_epi16(w, 2);
                        _mm512_store_si512(Y + 32 * g, _mm512_add_epi16(_mm512_load_si512(base[v][i] + 32 * g), w));
                    }
                }
                auto cu = [&](int o) { return _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(Y + o), zero), mx); };
                for (int p = 0; p < GT; p += 64) _mm512_store_si512(c8[v][i] + p, pk8(cu(p), cu(p + 32), true));
                if (first) {
                    const i16* YQ = SHARED ? base[v][i] : Y;
                    _mm512_store_si512(
                        q8[v][i], _mm512_xor_si512(off, pk8(qkDown(_mm512_load_si512(YQ + GT)), qkDown(_mm512_load_si512(YQ + GT + 32)), false)));
                    kr[i] = pk8(qkDown(_mm512_load_si512(YQ + GT + 64)), qkDown(_mm512_load_si512(YQ + GT + 96)), false);
                }
            }
            if (first) transpose16(kr);
            if (first)
                for (int i = 0; i < 16; i++) kp[v][i] = kr[i];
            if (first)
                for (int h = 0; h < 8; h++) {
                    __m512i x = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, ones, kr[2 * h]), ones, kr[2 * h + 1]);
                    corr[v][h] = _mm512_mask_mov_epi32(_mm512_set1_epi32(-(1 << 29)), (__mmask16)((1u << n[v]) - 1),
                                                       _mm512_sub_epi32(_mm512_set1_epi32(N.thr[h]), _mm512_slli_epi32(x, 7)));
                } // absent pieces can never be attended to
            // values interleaved in groups of 4 pieces for the u8 x i8 dot products below
            for (int g = 0; g * 4 < n[v]; g++)
                for (int f = 0; f < 2 * PP; f++) {
                    __m512i r[4];
                    for (int e = 0; e < 4; e++) r[e] = g * 4 + e < n[v] ? _mm512_load_si512(c8[v][g * 4 + e] + 64 * f) : zero;
                    __m512i a = _mm512_unpacklo_epi8(r[0], r[1]), b = _mm512_unpackhi_epi8(r[0], r[1]),
                            c = _mm512_unpacklo_epi8(r[2], r[3]), d = _mm512_unpackhi_epi8(r[2], r[3]);
                    vp[v][g][f][0] = _mm512_unpacklo_epi16(a, c);
                    vp[v][g][f][1] = _mm512_unpackhi_epi16(a, c);
                    vp[v][g][f][2] = _mm512_unpacklo_epi16(b, d);
                    vp[v][g][f][3] = _mm512_unpackhi_epi16(b, d);
                }
        }
        // 4. Per piece: attention weights att (heads 0-3 friends, f = 0; heads 4-7 enemies, f = 1), weighted sum of the values,
        //    gate = input + 4*o*sum, z = product of the two clipped gate halves.
        for (int v = 0; v < 2; v++)
            for (int i = 0; i < n[v]; i++) {
                alignas(64) i16 gt[GT];
                const i32* q = (const i32*)q8[v][i];
                for (int f = 0; f < 2; f++) {
                    int u = v ^ f;
                    __m512i X[4];
                    if (!n[u]) {
                        copyRow<GR / 2>(gt + W * f, cur[v][i] + W * f);
                        continue;
                    }
                    const int pc = S.pc[sqs[v][i]];
                    const auto* geo = NET_GEO ? N.geo[(pc >> 3) * 2 + (MIR(S, pc >> 3) != 0)][(pc & 7) - 1][sqs[v][i]] : nullptr;
                    if (first)
                        for (int h = 0; h < 4; h++) {
                            int H = f * 4 + h;
                            __m512i x =
                                _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(corr[u][H], _mm512_set1_epi32(q[2 * H]), kp[u][2 * H]),
                                                    _mm512_set1_epi32(q[2 * H + 1]), kp[u][2 * H + 1]);
                            if (NET_GEO)
                                x = _mm512_add_epi32(
                                    x, _mm512_slli_epi32(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi8(
                                                             _mm512_load_si512(at[u]), _mm512_load_si512(geo[H])))),
                                                         QSH + 1));
                            X[h] = _mm512_srai_epi32(
                                _mm512_add_epi32(x, _mm512_permutexvar_epi32(rc[v][i][f], _mm512_load_si512(N.G[H]))), QSH + AH);
                        }
                    if (first) att[v][i][f] = _mm512_packus_epi16(_mm512_packs_epi32(X[0], X[1]), _mm512_packs_epi32(X[2], X[3]));
                    const __m512i a = att[v][i][f];
                    // the saturating packs are the ReLU and the clip; lane = 4 keys, dword = head
                    for (int p = 0; p < PP; p++) {
                        __m512i ac[4] = {zero, zero, zero, zero};
                        for (int g = 0; g * 4 < n[u]; g++) {
                            __m512i w = _mm512_permutexvar_epi32(_mm512_load_si512(HI.at[p][g]), a);
                            for (int e = 0; e < 4; e++) ac[e] = _mm512_dpbusd_epi32(ac[e], w, vp[u][g][f * PP + p][e]);
                        }
                        for (auto& e : ac) e = _mm512_srai_epi32(e, 5 - AH + MS);
                        __m512i lo = _mm512_packs_epi32(ac[0], ac[1]),
                                hi = _mm512_packs_epi32(ac[2], ac[3]); // per lane: channels 0-7 | 8-15
                        __m512i m0 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi),
                                m1 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
                        const int at = W * f + 64 * p;
                        const i16* Y = cur[v][i] + at;
                        _mm512_store_si512(gt + at, _mm512_adds_epi16(_mm512_load_si512(Y),
                                                                          _mm512_mulhrs_epi16(m0, _mm512_load_si512(N.o[oSet(l)] + at))));
                        _mm512_store_si512(gt + at + 32,
                                           _mm512_adds_epi16(_mm512_load_si512(Y + 32),
                                                             _mm512_mulhrs_epi16(m1, _mm512_load_si512(N.o[oSet(l)] + at + 32))));
                    }
                }
                if (fOut && l == LOOPS - 1)
                    for (int g = 0; g < GR; g++)
                        _mm512_store_si512(fOut[sqs[v][i]] + 32 * g, _mm512_sub_epi16(_mm512_load_si512(gt + 32 * g),
                                                                                      _mm512_load_si512(S.A[v ^ stm] + 32 * g)));
                for (int g = 0; g < W / 32; g++) {
                    auto cu = [&](int o) { return _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(gt + o), zero), mx); };
                    _mm512_store_si512(zz[v][i] + 32 * g, _mm512_srli_epi16(_mm512_mullo_epi16(cu(32 * g), cu(W + 32 * g)), 7));
                }
            }
    }
    // 5. Read-out: sum z per side and piece type, then the head.
    alignas(64) i16 pool[2][6][W];
    memset(pool, 0, sizeof pool);
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < n[v]; i++) {
            i16* p = pool[v][(S.pc[sqs[v][i]] & 7) - 1];
            for (int g = 0; g < W / 32; g++)
                _mm512_store_si512(p + 32 * g,
                                   _mm512_add_epi16(_mm512_load_si512(p + 32 * g), _mm512_load_si512(zz[v][i] + 32 * g)));
        }
    if (poolOut) memcpy(poolOut, pool, sizeof pool);
    alignas(64) u8 xx[IN];
    poolToHead(&pool[0][0][0], xx, IN);
    return N.h.run(xx, (__builtin_popcountll(S.occ) - 1) / 4) + (stm ? -S.material : S.material) / 2;
}

// ---- carried-over attention: S.f = gate channels + what the loops added at the last node that ran them.
// Moves update f by adding and subtracting link vectors, so the attention part travels along by itself.
static inline void refreshF(const Net& N, State& S) {
    setMirror(S);
    int s;
    refreshA(S, 0, N.v);
    S.material = material(N.psq, S, S.pc, S.occ);
    FORB(s, S.occ) {
        startGate(N, S, s, S.f[s]);
        S.fp[s] = S.f[s];
    }
#if NET_LINKS
    LinkList L;
    L.every(S);
    L.apply(S.f, 0, N.e);
#endif
    S.age = 1000;
}
// a * b, rounded if NET_RANGE: 1.0 * 1.0 = 126 << NET_BITS
static inline __m512i product(__m512i a, __m512i b) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi16(ONE);
    a = _mm512_min_epi16(_mm512_max_epi16(a, zero), one);
    if (!NET_RANGE) return _mm512_srli_epi16(_mm512_mullo_epi16(a, _mm512_min_epi16(_mm512_max_epi16(b, zero), one)), 7);
    b = _mm512_min_epi16(_mm512_max_epi16(b, _mm512_set1_epi16(-ONE * NET_RANGE)), _mm512_set1_epi16(ONE * NET_RANGE));
    return _mm512_mulhrs_epi16(_mm512_slli_epi16(a, 7), _mm512_slli_epi16(b, ONE == 127 ? 1 + NET_BITS : NET_BITS - 1));
}
static inline void sumsToHead(const Net& N, const i16* p, u8* x, int side) { // 0: the side to move
    x += side * IN / 2;
    if (NET_RANGE) signedToHead(p, x, IN / 2, N.h.steps + side * IN / 2);
    else poolToHead(p, x, IN / 2);
}
#if NET_SINGLE && !NET_LINKS
// The sums of the read-out, made while the rows are still in registers. For the next reusedOut() of that state only.
struct Pooled {
    const State* of = nullptr;
    alignas(64) i16 v[2][6][W]; // [colour][type]
};
static thread_local Pooled Sums;
#if NET_KEEP
// The state (without the sum of its side) that a piece had when it last came to a square, and the board at that time. The search tries
// the same move again after another reply, and then most of that board is still the same.
struct Kept {
    alignas(64) i16 f[GT];
    alignas(64) u8 pc[64];
};
struct Keeper {
    unsigned net = 0;
    Kept at[2][16][64]; // [mirrored][piece][square]
};
static thread_local Keeper Keepers;
static inline Keeper& keeperOf(const Net& N) {
    Keeper& k = Keepers;
    if (k.net != N.number) memset(&k, 0, sizeof k), k.net = N.number;
    return k;
}
static inline void keptState(const Net& N, const State& S, const Places& now, int n, int s, __m512i* a, Keeper& keeper) {
    const int pc = S.pc[s], c = pc >> 3, m = MIR(S, c) != 0, base = looking(S, pc, s);
    Kept& k = keeper.at[m][pc][s];
    const __m512i board = _mm512_loadu_si512(S.pc), old = _mm512_load_si512(k.pc);
    const u64 chg = _mm512_cmpneq_epi8_mask(board, old), born = chg & S.occ, gone = chg & _mm512_test_epi8_mask(old, old);
    const int nb = __builtin_popcountll(born), no = __builtin_popcountll(gone);
    int t;
    if (k.pc[s] != pc || nb + no >= n - 1) { // never been here, or from scratch is shorter
        loadRow<GR>(a, N.b[ownRow(S, s)]);
        Rows r(n - 1);
        FORB(t, S.occ & ~(1ull << s)) r.take<true>(N.row(base + now.at[c][t]));
        r.addTo(a);
    } else {
        Rows r(nb - no);
        FORB(t, born) r.take<true>(N.row(base + now.at[c][t]));
        FORB(t, gone) r.take<false>(N.row(base + Codes.at[c * 2 + m][t] + PlaceType.v[c][k.pc[t]]));
        loadRow<GR>(a, k.f);
        r.addTo(a);
    }
    storeRow<GR>(k.f, a);
    _mm512_store_si512(k.pc, board);
}
#endif
static inline void toPool(const __m512i* a, const __m512i* A, i16* p) {
#pragma GCC unroll 4
    for (int g = 0; g < W / 32; g++)
        _mm512_store_si512(p + 32 * g, _mm512_add_epi16(_mm512_load_si512(p + 32 * g), product(_mm512_add_epi16(a[g], A[g]), _mm512_add_epi16(a[W / 32 + g], A[W / 32 + g]))));
}
// What the lines between pieces that have not moved change in their rows, by square and as in Rows. These are the lines through the squares
// where a piece has come or gone. One loop over all of them, because loops over the few lines of one piece end at a different place every
// time, and the processor guesses that wrong.
#if NET_LINES
struct LineSums {
    alignas(64) __m512i sum[65][GR]; // the last one is zero
    u64 any = 0;                     // squares with a sum
    const __m512i* of(int s) const { return sum[any >> s & 1 ? s : 64]; }
    void add(const Net& N, const State& S, const Places& now, int s, int t, __mmask32 closed) { // the line to t, for the piece on s
        const int pc = S.pc[s];
        const i8* row = N.lr[looking(S, pc, s) + now.at[pc >> 3][t]];
        __m512i* a = sum[s];
        const __mmask8 k = -(any >> s & 1);
        const __m512i bias = _mm512_set1_epi16(128), zero = _mm512_setzero_si512();
#pragma GCC unroll 4
        for (int g = 0; g < GR / 2; g++) {
            const __m512i x = _mm512_load_si512(row + 64 * g), h = _mm512_srai_epi16(x, 8), y = _mm512_sub_epi16(x, bias);
            _mm512_store_si512(a + g, _mm512_add_epi16(_mm512_maskz_load_epi64(k, a + g), _mm512_mask_sub_epi16(y, closed, zero, y)));
            _mm512_store_si512(a + GR / 2 + g, _mm512_add_epi16(_mm512_maskz_load_epi64(k, a + GR / 2 + g), _mm512_mask_sub_epi16(h, closed, zero, h)));
        }
        any |= 1ull << s;
    }
    // K: the pieces that have not moved. Two of them see each other along a line only through squares without a piece, so what is new
    // between them goes through a square of gone or born. Of the pieces in K, look at the nearest ones on both sides of these squares.
    LineSums(const Net& N, const State& S, const Places& now, u64 K, u64 gone, u64 born, __m512i slide) {
        for (auto& x : sum[64]) x = _mm512_setzero_si512();
        const u64 chg = gone | born;
        alignas(64) u8 from[256], to[256], shut[256];
        int n = 0, q;
        FORB(q, chg) {
            const __m512i ray = _mm512_load_si512(Ray.v[q]), a = nearest(q, K), one = _mm512_set1_epi64(1),
                          low = _mm512_sub_epi64(a, one), high = _mm512_add_epi64(low, a), // below the piece; up to the piece
                          way = _mm512_mask_andnot_epi64(_mm512_and_si512(ray, low), 0xF0, high, ray); // squares between q and the piece
            const auto hit = [&](u64 x) { return u32(_mm512_test_epi64_mask(way, _mm512_set1_epi64(x))); };
            const auto line = [&](u64 x) { const u32 h = hit(x); return (h | h >> 4 | -u32(x >> q & 1)) & 15; }; // something of x between the two pieces
            const u32 there = _mm512_test_epi64_mask(a, a), was = line(gone), is = line(born),
                      first = ~(hit(chg) >> 4),                                    // every pair once: at the lowest of its squares
                      now4 = (was ^ is) & there & there >> 4 & first & 15,
                      k = _mm512_test_epi64_mask(a, slide) & (now4 | now4 << 4);
            const __m512i sq = _mm512_sub_epi64(_mm512_set1_epi64(63), _mm512_lzcnt_epi64(a)), other = _mm512_shuffle_i64x2(sq, sq, 0x4E);
            _mm_storel_epi64((__m128i*)(from + n), _mm512_cvtepi64_epi8(_mm512_maskz_compress_epi64(k, sq)));
            _mm_storel_epi64((__m128i*)(to + n), _mm512_cvtepi64_epi8(_mm512_maskz_compress_epi64(k, other)));
            _mm_storel_epi64((__m128i*)(shut + n), _mm512_cvtepi64_epi8(_mm512_maskz_compress_epi64(k, _mm512_maskz_set1_epi64(is | is << 4, 1))));
            n += __builtin_popcount(k);
        }
        for (int i = 0; i < n; i++) add(N, S, now, to[i], from[i], -__mmask32(shut[i]));
    }
};
#endif
struct RowsMoved { // the pieces that have come (in) and gone (out)
    int in[2][32], out[2][32], ni = 0, no = 0; // their Places
    u64 inOpen[32], outOpen[32];               // the pieces they attack or defend along an open line
#if NET_LINES
    const LineSums* lines;
#endif
};
template <int NI, int NO> static inline void movedRows(const Net& N, const State& P, State& S, u64 K, const RowsMoved& M, i16 (*v)[6][W]) {
    __m512i A[2][GR];
    for (int c = 0; c < 2; c++) loadRow<GR>(A[c], S.A[c]);
    const int ni = NI ? NI : M.ni, no = NO ? NO : M.no;
    int s;
    FORB(s, K) {
        const int pc = S.pc[s], c = pc >> 3, base = looking(S, pc, s);
        __m512i a[GR];
        Rows r(ni - no);
#pragma GCC unroll 4
        for (int k = 0; k < ni; k++) r.take<true>(N.row(base + M.in[c][k] + openRow(M.inOpen[k], s)));
#pragma GCC unroll 4
        for (int k = 0; k < no; k++) r.take<false>(N.row(base + M.out[c][k] + openRow(M.outOpen[k], s)));
#if NET_LINES
        const __m512i* l = M.lines->of(s);
        for (int g = 0; g < GR / 2; g++) r.all[g] = _mm512_add_epi16(r.all[g], l[g]), r.high[g] = _mm512_add_epi16(r.high[g], l[GR / 2 + g]);
#endif
        loadRow<GR>(a, P.fp[s]);
        r.addTo(a);
        storeRow<GR>(S.f[s], a);
        S.fp[s] = S.f[s];
        if (!NET_LATE) toPool(a, A[c], v[c][(pc & 7) - 1]);
    }
}
// Without links nothing in a row needs an ancestor: a new or moved piece is summed up from scratch, the others change by one row per
// piece that has come or gone.
static inline void updatePairs(const Net& N, const State& P, State& S, u64 gone, u64 born, u64 K) {
    const Places now(S, S.pc);
    RowsMoved M;
    int s, t;
    FORB(t, born) M.in[0][M.ni] = now.at[0][t], M.in[1][M.ni] = now.at[1][t], M.inOpen[M.ni++] = linesFrom(S, t);
    FORB(t, gone) M.out[0][M.no] = place(P, 0, t), M.out[1][M.no] = place(P, 1, t), M.outOpen[M.no++] = linesFrom(P, t);
#if NET_LINES
    const LineSums lines(N, S, now, K, gone, born, sliders(S));
    M.lines = &lines;
#endif
    Pooled& sums = Sums; // looking up a thread's own variable is slow on Windows
    memset(sums.v, 0, sizeof sums.v);
    if (M.ni == 1 && M.no == 1) movedRows<1, 1>(N, P, S, K, M, sums.v);
    else if (M.ni == 1 && M.no == 2) movedRows<1, 2>(N, P, S, K, M, sums.v);
    else movedRows<0, 0>(N, P, S, K, M, sums.v);
    const int n = __builtin_popcountll(S.occ);
#if NET_KEEP
    Keeper& keeper = keeperOf(N);
#endif
    FORB(s, born) {
        const int pc = S.pc[s], c = pc >> 3;
        __m512i a[GR], A[GR];
        loadRow<GR>(A, S.A[c]);
#if NET_KEEP
        keptState(N, S, now, n, s, a, keeper);
#else
        const int base = looking(S, pc, s);
        loadRow<GR>(a, N.b[ownRow(S, s)]);
        Rows r(n - 1);
        const u64 open = linesTo(S, s);
        FORB(t, S.occ & ~(1ull << s)) r.take<true>(N.row(base + now.at[c][t] + openRow(open, t)));
        r.addTo(a);
#endif
        storeRow<GR>(S.f[s], a);
        S.fp[s] = S.f[s];
        if (!NET_LATE) toPool(a, A, sums.v[c][(pc & 7) - 1]);
    }
    sums.of = &S;
}
#endif
static inline void updateF(const Net& N, const State& P, State& S, int plies) {
    const u64 chg = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(P.pc), _mm512_loadu_si512(S.pc)), gone = chg & P.occ,
              born = chg & S.occ;
    if (mirrorChanged(P, S) || __builtin_popcountll(gone) + __builtin_popcountll(born) > Rebuild) {
        refreshF(N, S);
        return;
    }
    int s, t;
    updateA<GR>(P, S, gone, born, 0, N.v);
    S.material = P.material - material(N.psq, S, P.pc, gone) + material(N.psq, S, S.pc, born);
#if NET_SINGLE && !NET_LINKS
    updatePairs(N, P, S, gone, born, S.occ & ~chg);
    S.age = std::min(1000, P.age + plies);
    return;
#endif
    sameRows(P.fp, S.fp);
    // a moved piece keeps its state, with the square vector exchanged and its old links removed; so it also keeps its attention
    // part
    alignas(64) u8 to[64];
    _mm512_store_si512(to, _mm512_load_si512(Same.s));
    const u64 K = S.occ & ~chg;
    [[maybe_unused]] u64 live = K; // only for the links
    u64 left = gone;
    FORB(s, born) {
        S.fp[s] = S.f[s];
        const u64 same = left & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(P.pc), _mm512_set1_epi8(S.pc[s]));
        if (!same) { // a pawn has become this piece
            startGate(N, S, s, S.f[s]);
            continue;
        }
        t = __builtin_ctzll(same);
        if (NET_DIST)
            gateMoved(N, P, S, t, s, K, P.fp[t], S.f[s]);
        else {
            const i16 *f = P.fp[t], *bo = N.b[ownRow(P, t)], *bn = N.b[ownRow(S, s)];
            alignas(64) i16 old[GT];
            if (NET_KINGS) startGate(N, P, t, old), startGate(N, S, s, S.f[s]), bo = old, bn = S.f[s];
            for (int g = 0; g < GT; g += 32)
                _mm512_store_si512(S.f[s] + g, _mm512_add_epi16(_mm512_sub_epi16(_mm512_load_si512(f + g), _mm512_load_si512(bo + g)),
                                                                _mm512_load_si512(bn + g)));
        }
        to[t] = s;
        live |= 1ull << t;
        left &= ~(1ull << t);
    }
    LinkList L;
#if NET_LINKS
    L.changes(P, S, chg, live, to);
#endif
    if (kingMoved(P, S))
        FORB(s, K) {
            kingsMoved<GR>(P, S, s, S.fp[s], S.f[s], N.kr);
            S.fp[s] = S.f[s];
        }
    else if (NET_DIST)
        distancesMoved(N, P, S, gone, born, K, S.fp, S.f);
    else
        FORB(s, L.touched & K) {
            copyRow<GR>(S.f[s], S.fp[s]);
            S.fp[s] = S.f[s];
        }
#if NET_LINKS
    L.apply(S.f, 0, N.e);
#endif
    S.age = std::min(1000, P.age + plies);
}
#if NET_LATE || NET_FACTS
static constexpr struct Steps { // where a pawn (by colour), a knight and a king attack
    u64 v[4][64];
    constexpr Steps() : v() {
        const int d[4][8][2] = {{{-1, 1}, {1, 1}}, {{-1, -1}, {1, -1}}, {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}}, {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}}};
        for (int k = 0; k < 4; k++)
            for (int s = 0; s < 64; s++)
                for (int i = 0; i < (k < 2 ? 2 : 8); i++) {
                    const int x = (s & 7) + d[k][i][0], y = (s >> 3) + d[k][i][1];
                    if (x >= 0 && x < 8 && y >= 0 && y < 8) v[k][s] |= 1ull << (y * 8 + x);
                }
    }
} Step;
#endif
#if NET_FACTS
#include "facts.h"
#endif
#if NET_ROUND2
// Sums of the products of all pieces after the second round, as movedRows makes them after the first one
static inline void secondRound(const Net& N, const State& S, i16 (*pool)[6][W]) {
    static_assert(NET_BITS == 1 && ONE == 254);
    constexpr int F = GT / 32, H = F / 2; // vectors of a state and of its products
    const Places now(S, S.pc);
    alignas(64) i16 z[32][W];
    __m512i A[2][F];
    for (int c = 0; c < 2; c++) loadRow<F>(A[c], S.A[c]);
    u64 hear[64];
    u8 at[64];
    int n = 0, s, t;
    FORB(s, S.occ) hear[s] = 0;
    FORB(s, S.occ) {
        const int pc = S.pc[s], c = pc >> 3, type = pc & 7;
        const u64 a = type >= 3 && type <= 5 ? linesFrom(S, s) : Step.v[type == 1 ? c : type == 2 ? 2 : 3][s] & S.occ;
        hear[s] |= a;
        FORB(t, a) hear[t] |= 1ull << s;
        const i16* y = S.fp[s];
        for (int h = 0; h < H; h++) // 1.0 = 16 * 252
            _mm512_store_si512(z[n] + 32 * h, _mm512_slli_epi16(product(_mm512_add_epi16(A[c][h], _mm512_load_si512(y + 32 * h)), _mm512_add_epi16(A[c][H + h], _mm512_load_si512(y + W + 32 * h))), 4));
        at[s] = u8(n++);
    }
    memset(pool, 0, 2 * sizeof *pool);
    FORB(s, S.occ) {
        const int pc = S.pc[s], c = pc >> 3, base = looking(S, pc, s);
        const i16* own = z[at[s]];
        __m512i a[F], sum[2 * F];
        for (int g = 0; g < 2 * F; g++) sum[g] = _mm512_load_si512(N.c2 + 16 * g);
        if (N.own2) {
            alignas(64) u8 x[W]; // 1.0 = 63, plus 128
            for (int h = 0; h < H; h++)
                _mm256_store_si256((__m256i*)(x + 32 * h), _mm512_cvtepi16_epi8(_mm512_add_epi16(_mm512_srai_epi16(_mm512_load_si512(own + 32 * h), 6), _mm512_set1_epi16(128))));
            for (int k = 0; k < W / 4; k++) {
                const __m512i in = _mm512_set1_epi32(((const i32*)x)[k]);
                for (int g = 0; g < 2 * F; g++) sum[g] = _mm512_dpbusd_epi32(sum[g], in, _mm512_load_si512(N.w2[k][16 * g]));
            }
        }
        for (int g = 0; g < F; g++)
            a[g] = _mm512_add_epi16(_mm512_load_si512(S.fp[s] + 32 * g), _mm512_packs_epi32(_mm512_srai_epi32(sum[2 * g], 5), _mm512_srai_epi32(sum[2 * g + 1], 5)));
        FORB(t, hear[s]) {
            const i16 *r = N.m2[base + now.at[c][t]], *x = z[at[t]];
            for (int g = 0; g < F; g++) a[g] = _mm512_add_epi16(a[g], _mm512_mulhrs_epi16(_mm512_load_si512(r + 32 * g), _mm512_load_si512(x + 32 * (g % H))));
        }
        toPool(a, A[c], pool[c][(pc & 7) - 1]);
    }
}
#endif
// score from the fresh links plus the carried-over attention result; at the node that ran the loops it equals the full score
static inline i32 reusedOut(const Net& N, const State& S, int stm, i16* poolOut = nullptr) {
    alignas(64) i16 pool[2][6][W];
#if NET_LATE
    if (!poolOut) {
#if NET_FACTS
        poolWithFacts(N, S, stm, pool);
#else
        secondRound(N, S, pool);
#endif
        alignas(64) u8 xx[IN];
        for (int c = 0; c < 2; c++) sumsToHead(N, pool[c ^ stm][0], xx, c);
        return N.h.run<NET_DIRECT>(xx, (__builtin_popcountll(S.occ) - 1) / 4) + (stm ? -S.material : S.material) / 2;
    }
#endif
#if NET_SINGLE && !NET_LINKS
    Pooled& sums = Sums;
    if (sums.of == &S && !poolOut) {
        sums.of = nullptr;
#if NET_SPARSE
        factsOfSome(N, S, stm, sums.v);
#endif
        alignas(64) u8 xx[IN];
        for (int c = 0; c < 2; c++) sumsToHead(N, sums.v[c ^ stm][0], xx, c);
#ifdef NET_TEMPO // test: only this part (percent) of what the side to move is worth goes into the score
        alignas(64) u8 yy[IN];
        memcpy(yy, xx + IN / 2, IN / 2), memcpy(yy + IN / 2, xx, IN / 2);
        const int B = (__builtin_popcountll(S.occ) - 1) / 4, one = N.h.run<NET_DIRECT>(xx, B), two = N.h.run<NET_DIRECT>(yy, B);
        return ((one - two) * 100 + (one + two) * NET_TEMPO) / 200 + (stm ? -S.material : S.material) / 2;
#endif
        return N.h.run<NET_DIRECT>(xx, (__builtin_popcountll(S.occ) - 1) / 4) + (stm ? -S.material : S.material) / 2;
    }
#endif
    memset(pool, 0, sizeof pool);
    int s;
    FORB(s, S.occ) {
        const int pc = S.pc[s], rc = pc >> 3, c = rc ^ stm;
        i16* p = pool[c][(pc & 7) - 1];
        const i16 *A = S.A[rc], *y = S.fp[s];
        auto at = [&](int o) { return _mm512_add_epi16(_mm512_load_si512(y + o), _mm512_load_si512(A + o)); };
        for (int g = 0; g < W; g += 32) _mm512_store_si512(p + g, _mm512_add_epi16(_mm512_load_si512(p + g), product(at(g), at(W + g))));
    }
#if NET_SPARSE
    if (!poolOut) factsOfSome(N, S, stm, pool, stm);
#endif
    if (poolOut) memcpy(poolOut, pool, sizeof pool);
    alignas(64) u8 xx[IN];
    for (int c = 0; c < 2; c++) sumsToHead(N, pool[c][0], xx, c);
#ifdef NET_TEMPO
    alignas(64) u8 yy[IN];
    memcpy(yy, xx + IN / 2, IN / 2), memcpy(yy + IN / 2, xx, IN / 2);
    const int B = (__builtin_popcountll(S.occ) - 1) / 4, one = N.h.run<NET_DIRECT>(xx, B), two = N.h.run<NET_DIRECT>(yy, B);
    return ((one - two) * 100 + (one + two) * NET_TEMPO) / 200 + (stm ? -S.material : S.material) / 2;
#endif
    return N.h.run<NET_DIRECT>(xx, (__builtin_popcountll(S.occ) - 1) / 4) + (stm ? -S.material : S.material) / 2;
}
// exactness: f must equal what a scalar walk gives (pure state + attention part) and the vector read-out must equal the scalar
// one
static inline int checkReused(const Net& N, const State& S) {
    i16 a[IN], b[IN];
    reusedOut(N, S, 0, a);
    if (S.age >= 1000 && !NET_SINGLE)
        for (int s = 0; s < 64; s++)
            if ((S.occ >> s & 1) && memcmp(S.fp[s], S.yp[s], 2 * GT)) return 1;
    memset(b, 0, sizeof b);
    auto cu = [](i32 x) { return std::clamp(x, 0, ONE); };
    auto second = [&](i32 x) { return NET_RANGE ? std::clamp(x, -ONE * NET_RANGE, ONE * NET_RANGE) : cu(x); };
    constexpr int down = (ONE == 127 ? 7 : 9) - NET_BITS;
    for (int s = 0; s < 64; s++)
        if (S.occ >> s & 1) {
            int pc = S.pc[s];
            i32 g[GT];
            for (int k = 0; k < GT; k++) g[k] = S.fp[s][k] + S.A[pc >> 3][k];
            for (int k = 0; k < W; k++) b[((pc >> 3) * 6 + (pc & 7) - 1) * W + k] += (cu(g[k]) * second(g[k + W]) + (NET_RANGE ? 1 << (down - 1) : 0)) >> down;
        }
    return memcmp(a, b, sizeof a) != 0;
}

// scalar reference of the attention loops
static inline void refPool(const Net& N, const State& S, int stm, i16* pool) {
    memset(pool, 0, 2 * IN);
    int L[32], n = 0;
    for (int s = 0; s < 64; s++)
        if (S.occ >> s & 1) L[n++] = s;
    static i32 Y0[32][D], Y[32][D], z[32][W];
    auto cu = [](i32 x) { return x < 0 ? 0 : x > 127 ? 127 : x; };
    auto s8 = [](i32 x) { return x < -128 ? -128 : x > 127 ? 127 : x; };
    auto qd = [](i32 x) { return QD ? (x + (1 << QD >> 1)) >> QD : x; };
    auto s16 = [](i32 x) { return x < -32768 ? -32768 : x > 32767 ? 32767 : x; };
    auto bit = [](u64 b, int i) { return int(b >> i & 1); };
    for (int i = 0; i < n; i++)
        for (int k = 0; k < D; k++) {
            Y0[i][k] = (i16)(S.yp[L[i]][k] + S.A[S.pc[L[i]] >> 3][k]);
            for (int j = 0; NET_PAIR && k < GT && j < n; j++)
                if (j != i) Y0[i][k] += N.u[pairRow(S, L[i], L[j])][k];
        }
    for (int l = 0; l < LOOPS; l++) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < D; k++) {
                Y[i][k] = Y0[i][k];
                if (l && (!SHARED || k < GT)) {
                    i32 a = N.lb[wSet(l)][k];
                    for (int q = 0; q < W; q++) a += N.lraw[wSet(l)][k][q] * z[i][q];
                    Y[i][k] = (i16)(Y[i][k] + (k < GT ? s16(a >> 6) : s16(a >> 6) >> 2));
                }
            }
        static i32 z2[32][W];
        for (int i = 0; i < n; i++) {
            i32 gt[GT];
            int a = L[i], va = S.pc[a] >> 3;
            for (int H = 0; H < 8; H++) {
                i32 m[HW] = {};
                for (int j = 0; j < n; j++) {
                    int b = L[j];
                    if (((S.pc[b] >> 3) != va) != (H >= 4)) continue;
                    i32 x = N.thr[H];
                    for (int k = 0; k < 8; k++) x += s8(qd(Y[i][GT + H * 8 + k])) * s8(qd(Y[j][GT + 64 + H * 8 + k]));
                    x += N.G[H][bit(S.att[a], b) + 2 * bit(S.xr[a], b) + 4 * bit(S.att[b], a) + 8 * bit(S.xr[b], a)];
                    if (NET_GEO) x += N.geo[va * 2 + (MIR(S, va) != 0)][(S.pc[a] & 7) - 1][a][H][b] * (2 << QSH);
                    x = x >> (QSH + AH);
                    x = x < 0 ? 0 : x > 255 ? 255 : x;
                    for (int k = 0; k < HW; k++) m[k] += x * cu(Y[j][H * HW + k]);
                }
                for (int k = 0; k < HW; k++)
                    gt[H * HW + k] = s16(Y[i][H * HW + k] + ((((s16(m[k] >> (5 - AH + MS)) * N.o[oSet(l)][H * HW + k]) >> 14) + 1) >> 1));
            }
            for (int k = 0; k < W; k++) z2[i][k] = (cu(gt[k]) * cu(gt[k + W])) >> 7;
        }
        memcpy(z, z2, sizeof z);
    }
    for (int i = 0; i < n; i++) {
        int pc = S.pc[L[i]];
        i16* p = pool + (((pc >> 3) ^ stm) * 6 + (pc & 7) - 1) * W;
        for (int k = 0; k < W; k++) p[k] += z[i][k];
    }
}
// whether the piece on t is a bishop, rook or queen that attacks or defends s, one square at a time
static inline bool openTo(const State& S, int s, int t) {
    const int x = (s & 7) - (t & 7), y = (s >> 3) - (t >> 3), type = S.pc[t] & 7, dx = (x > 0) - (x < 0), dy = (y > 0) - (y < 0);
    if (!(x == 0 || y == 0 ? type == 4 || type == 5 : std::abs(x) == std::abs(y) && (type == 3 || type == 5))) return false;
    for (int q = t + dy * 8 + dx; q != s; q += dy * 8 + dx)
        if (S.occ >> q & 1) return false;
    return true;
}
static inline int checkFull(const Net& N, const State& S) {
    constexpr int E = NET_SINGLE ? GT : D; // channels that are kept up to date
    int bad = S.material != material(N.psq, S, S.pc, S.occ);
    for (int v = 0; v < 2; v++)
        for (int d = 0; d < E; d++) {
            i16 a = 0;
            for (int s = 0; s < 64; s++)
                if (S.occ >> s & 1) a += (d < GT ? N.v[key(S.pc[s], s ^ MIR(S, v), v)][d] : N.vq[key(S.pc[s], s ^ MIR(S, v), v)][d - GT]);
            bad += a != S.A[v][d];
        }
    for (int i = 0; i < 64; i++)
        if (S.occ >> i & 1) {
            for (int d = 0; d < E; d++) {
                const int r = ownRow(S, i), k = d < GT ? d : d - GT;
                auto e = [&](int j, int t) { return d < GT ? N.e[j][t][k] : N.eq[j][t][k]; };
                i16 y = d < GT ? N.b[r][k] : N.bq[r][k];
                for (int f = 0; NET_KINGS && f < 2; f++) y += d < GT ? N.kr[kingRow(S, i, f)][k] : N.krq[kingRow(S, i, f)][k];
                for (int s = 0; NET_DIST && d < GT && s < 64; s++)
                    if (s != i && (S.occ >> s & 1)) y += plus128(k, N.row((NET_LINES && openTo(S, i, s) ? PairRows : 0) + (NET_EXACT ? ownRow(S, i) * 768 + key(S.pc[s], s ^ MIR(S, S.pc[i] >> 3), S.pc[i] >> 3) : ((S.pc[i] & 7) - 1) * 2700 + pairRow(S, i, s)))[inRow(k)]);
                for (int s = 0; NET_LINKS && s < 64; s++)
                    if (S.occ >> s & 1) {
                        int j = linkRow(S, S.pc[i], S.pc[s], s);
                        y += (S.att[i] >> s & 1) * e(j, 0) + (S.xr[i] >> s & 1) * e(j, 1) +
                             (S.att[s] >> i & 1) * e(j, 2) + (S.xr[s] >> i & 1) * e(j, 3);
                    }
                bad += y != (NET_SINGLE ? S.fp : S.yp)[i][d];
            }
        }
    alignas(64) i16 p0[IN], p1[IN];
    for (int c = 0; c < 2 && !NET_SINGLE; c++) {
        fullOut(N, S, c, nullptr, p0);
        refPool(N, S, c, p1);
        bad += memcmp(p0, p1, sizeof p0) != 0;
    }
    return bad;
}
} // namespace net
