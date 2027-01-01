// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// The fast engine code of kinds 518 and 528 (pairnet19 and pairnet19w): the same scores as looped.h and facts.h, to the bit.
//   Every piece has a fixed slot, 16 per side: 0 to 7 pawns, then two knights, two bishops, two rooks, the queen and the king. A new piece
//   takes the slot of its kind if that is empty, else the one of the pawn (then the slot is "odd").
//   A position is always brought up to date from the one before it, one move at a time. So every other piece changes by one row that comes
//   and one or two that go.
//   What happens around the pieces (the facts) is worked out first, so that every piece makes its products only once.
//   All rows are bytes. A vector of a row holds, per lane of 16 bytes, 8 numbers of the first factor and the 8 of the second factor that they
//   are multiplied with. Two rows are interleaved, and one instruction adds or subtracts them as 16-bit numbers.
#include "looped.h"
#include <array>
#include <utility>
#include <type_traits>
#include <vector>
#undef NetState
#if defined(__AVX512F__) // registers of 64 bytes, else 32
#define ZMM 1
#else
#define ZMM 0
#endif
namespace slots {
using namespace net;
using State1 = NetState;
using i64 = int64_t;
#if ZMM
using V = __m512i;
static inline V load(const void* p) { return _mm512_load_si512(p); }
static inline void store(void* p, V x) { _mm512_store_si512(p, x); }
static inline V add16(V a, V b) { return _mm512_add_epi16(a, b); }
static inline V sub16(V a, V b) { return _mm512_sub_epi16(a, b); }
static inline V add32(V a, V b) { return _mm512_add_epi32(a, b); }
static inline V sub32(V a, V b) { return _mm512_sub_epi32(a, b); }
static inline V max16(V a, V b) { return _mm512_max_epi16(a, b); }
static inline V min16(V a, V b) { return _mm512_min_epi16(a, b); }
static inline V mulhrs(V a, V b) { return _mm512_mulhrs_epi16(a, b); }
static inline V maddubs(V a, V b) { return _mm512_maddubs_epi16(a, b); }
static inline V low8(V a, V b) { return _mm512_unpacklo_epi8(a, b); }
static inline V high8(V a, V b) { return _mm512_unpackhi_epi8(a, b); }
template <int N> static inline V shl16(V a) { return _mm512_slli_epi16(a, N); }
template <int N> static inline V sar16(V a) { return _mm512_srai_epi16(a, N); }
template <int N> static inline V shl32(V a) { return _mm512_slli_epi32(a, N); }
static inline V subsu16(V a, V b) { return _mm512_subs_epu16(a, b); }
static inline V all16(int x) { return _mm512_set1_epi16(short(x)); }
static inline V all8(int x) { return _mm512_set1_epi8(char(x)); }
static inline V all32(int x) { return _mm512_set1_epi32(x); }
static inline V packs(V a, V b) { return _mm512_packs_epi16(a, b); }
static inline V max8(V a, V b) { return _mm512_max_epi8(a, b); }
static inline V min8(V a, V b) { return _mm512_min_epi8(a, b); }
static inline bool anyByte(V a, V b) { return _mm512_cmpeq_epi8_mask(a, b); } // that is the same
static inline V adds16(V a, V b) { return _mm512_adds_epi16(a, b); }
static inline V xor_(V a, V b) { return _mm512_xor_si512(a, b); }
static inline V and_(V a, V b) { return _mm512_and_si512(a, b); }
static inline V shr3(V a) { return _mm512_srli_epi16(a, 3); }
static inline V dot(V sum, V u, V s) { return _mm512_dpbusd_epi32(sum, u, s); } // bytes without a sign times bytes with one
static inline V sarv32(V a, V b) { return _mm512_srav_epi32(a, b); }
static inline V bytes32(const void* p) { return _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)p)); }
static inline V packs32(V a, V b) { return _mm512_packs_epi32(a, b); }
static inline V packus(V a, V b) { return _mm512_packus_epi16(a, b); }
static inline V mullo32(V a, V b) { return _mm512_mullo_epi32(a, b); }
static inline V madd(V a, V b) { return _mm512_madd_epi16(a, b); }
static inline V abs16(V a) { return _mm512_abs_epi16(a); }
static inline V minu16(V a, V b) { return _mm512_min_epu16(a, b); }
static inline V mullo16(V a, V b) { return _mm512_mullo_epi16(a, b); }
static inline V mulhiu16(V a, V b) { return _mm512_mulhi_epu16(a, b); }
static inline V sarBy16(V a, __m128i n) { return _mm512_sra_epi16(a, n); }
static inline i32 total(V a) { return _mm512_reduce_add_epi32(a); }
#else
using V = __m256i;
static inline V load(const void* p) { return _mm256_load_si256((const V*)p); }
static inline void store(void* p, V x) { _mm256_store_si256((V*)p, x); }
static inline V add16(V a, V b) { return _mm256_add_epi16(a, b); }
static inline V sub16(V a, V b) { return _mm256_sub_epi16(a, b); }
static inline V add32(V a, V b) { return _mm256_add_epi32(a, b); }
static inline V sub32(V a, V b) { return _mm256_sub_epi32(a, b); }
static inline V max16(V a, V b) { return _mm256_max_epi16(a, b); }
static inline V min16(V a, V b) { return _mm256_min_epi16(a, b); }
static inline V mulhrs(V a, V b) { return _mm256_mulhrs_epi16(a, b); }
static inline V maddubs(V a, V b) { return _mm256_maddubs_epi16(a, b); }
static inline V low8(V a, V b) { return _mm256_unpacklo_epi8(a, b); }
static inline V high8(V a, V b) { return _mm256_unpackhi_epi8(a, b); }
template <int N> static inline V shl16(V a) { return _mm256_slli_epi16(a, N); }
template <int N> static inline V sar16(V a) { return _mm256_srai_epi16(a, N); }
template <int N> static inline V shl32(V a) { return _mm256_slli_epi32(a, N); }
static inline V subsu16(V a, V b) { return _mm256_subs_epu16(a, b); }
static inline V all16(int x) { return _mm256_set1_epi16(short(x)); }
static inline V all8(int x) { return _mm256_set1_epi8(char(x)); }
static inline V all32(int x) { return _mm256_set1_epi32(x); }
static inline V packs(V a, V b) { return _mm256_packs_epi16(a, b); }
static inline V max8(V a, V b) { return _mm256_max_epi8(a, b); }
static inline V min8(V a, V b) { return _mm256_min_epi8(a, b); }
static inline bool anyByte(V a, V b) { return _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)); } // that is the same
static inline V adds16(V a, V b) { return _mm256_adds_epi16(a, b); }
static inline V xor_(V a, V b) { return _mm256_xor_si256(a, b); }
static inline V and_(V a, V b) { return _mm256_and_si256(a, b); }
static inline V sarv32(V a, V b) { return _mm256_srav_epi32(a, b); }
static inline V bytes32(const void* p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)); }
static inline V packs32(V a, V b) { return _mm256_packs_epi32(a, b); }
static inline V packus(V a, V b) { return _mm256_packus_epi16(a, b); }
static inline V mullo32(V a, V b) { return _mm256_mullo_epi32(a, b); }
static inline V madd(V a, V b) { return _mm256_madd_epi16(a, b); }
static inline V abs16(V a) { return _mm256_abs_epi16(a); }
static inline V minu16(V a, V b) { return _mm256_min_epu16(a, b); }
static inline V mullo16(V a, V b) { return _mm256_mullo_epi16(a, b); }
static inline V mulhiu16(V a, V b) { return _mm256_mulhi_epu16(a, b); }
static inline V sarBy16(V a, __m128i n) { return _mm256_sra_epi16(a, n); }
static inline i32 total(V a) {
    __m128i x = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    x = _mm_add_epi32(x, _mm_unpackhi_epi64(x, x));
    return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 1)));
}
static inline V shr3(V a) { return _mm256_srli_epi16(a, 3); }
static inline V dot(V sum, V u, V s) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(sum, u, s);
#else // one product at a time, because the sum of two may not fit into 16 bits
    const V odd = all16(short(0xFF00)), one = all16(1);
    return add32(sum, add32(_mm256_madd_epi16(maddubs(_mm256_andnot_si256(odd, u), s), one), _mm256_madd_epi16(maddubs(_mm256_and_si256(odd, u), s), one)));
#endif
}
#endif
// Without an instruction for four products the first output layer takes the weights as they are, times the size of an input, with the sign of the
// input moved to the weight. The sums of two products of two groups of inputs fit into 16 bits, except for a few groups with large weights
#if !ZMM && !defined(__AVXVNNI__)
#define SIGNED 1
#else
#define SIGNED 0
#endif
static inline V dotSmall(V sum, V u, V s) { // the same as dot() if no byte of u is larger than 127
#if SIGNED
    return add32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#else
    return dot(sum, u, s);
#endif
}
// four bytes of memory in every place. Clang likes to do this with shuffles, which wait for the same ports as the products
static inline V repeat(const void* p) {
#ifdef __aarch64__
    const __m128i v = vreinterpretq_u8_u32(vld1q_dup_u32((const u32*)p));
    return {v, v};
#else
    V v;
    __asm__("vpbroadcastd %1, %0" : "=v"(v) : "m"(*(const char(*)[4])p));
    return v;
#endif
}
// Two rows of bytes p and q on the numbers of 16 bits x (the low halves of their lanes) and y (the high ones): x += p + q with signs 1, x += p - q with
// signs 0xFF01. An ARM processor has instructions for just that
static inline void addRows(V& x, V& y, V p, V q, [[maybe_unused]] V plus) {
#ifdef __aarch64__
    const auto add = [](__m128i& to, uint16x8_t by) __attribute__((always_inline)) { to = vreinterpretq_u8_u16(vaddq_u16(vreinterpretq_u16_u8(to), by)); };
    add(x.a, vaddl_u8(vget_low_u8(p.a), vget_low_u8(q.a))), add(x.b, vaddl_u8(vget_low_u8(p.b), vget_low_u8(q.b)));
    add(y.a, vaddl_high_u8(p.a, q.a)), add(y.b, vaddl_high_u8(p.b, q.b));
#else
    x = add16(x, maddubs(low8(p, q), plus)), y = add16(y, maddubs(high8(p, q), plus));
#endif
}
static inline void addRowLessRow(V& x, V& y, V p, V q, [[maybe_unused]] V plusMinus) {
#ifdef __aarch64__
    const auto add = [](__m128i& to, uint16x8_t by) __attribute__((always_inline)) { to = vreinterpretq_u8_u16(vaddq_u16(vreinterpretq_u16_u8(to), by)); };
    add(x.a, vsubl_u8(vget_low_u8(p.a), vget_low_u8(q.a))), add(x.b, vsubl_u8(vget_low_u8(p.b), vget_low_u8(q.b)));
    add(y.a, vsubl_high_u8(p.a, q.a)), add(y.b, vsubl_high_u8(p.b, q.b));
#else
    x = add16(x, maddubs(low8(p, q), plusMinus)), y = add16(y, maddubs(high8(p, q), plusMinus));
#endif
}
#if ZMM
// sixteen bytes in every quarter. Clang would make four reads of four bytes out of this and the shuffles behind it
static inline V fourTimes(const void* p) {
    V v;
    __asm__("vbroadcasti32x4 %1, %0" : "=v"(v) : "m"(*(const char(*)[16])p));
    return v;
}
#endif
constexpr int B = sizeof(V), Half = B / 2, G = W / Half; // bytes and 16-bit numbers per vector, vectors per factor
constexpr int Pack = (G + 1) / 2 * B;                    // bytes of a pool on its way into the output layers. With G odd, half of the last vector is empty
static_assert(NET_WHOLE && NET_FACTS == 10494 && ONE == 254 && NET_BITS == 1 && NET_FINE == 1 && NET_RANGE == 2 && NET_NEURONS == 32);
constexpr int L1 = NET_NEURONS;
// Where channel k (0 to GT) of a row is in its bytes
static constexpr int inBytes(int k) { return k < W ? k / 8 * 16 + k % 8 : (k - W) / 8 * 16 + 8 + k % 8; }
// Where input k (0 to W) of a pool is after packing
static constexpr int packed(int k) {
    const int v = k / Half, lane = k % Half / 8;
    return v / 2 * B + lane * 16 + (v & 1) * 8 + k % 8;
}
// The dwords of a pool that hold inputs: all, except with an odd number of vectors per factor
static constexpr bool holds(int dword) { return G % 2 == 0 || dword < Pack / 4 - B / 4 || dword % 4 < 2; }
#if ZMM && defined(__AVX512VBMI__)
#define TURN 1
#else
#define TURN 0
#endif
// How many inputs of the output layers are left out together when all of them are zero. Two of them have 64 bytes of weights in the first layer, one line of the
// cache. Four are simpler, as that is what the instructions for the sums take, but then a quarter more lines have to be read
#if TURN && defined(__AVX512VBMI2__)
constexpr int Together = 2;
#else
constexpr int Together = 4;
#endif
// Number k of the sums of the first layer as they come out of it: which neuron that is
static constexpr int neuronAt(int k) { return Together == 2 ? k % 16 / 4 * 8 + k / 16 * 4 + k % 4 : k; }
// The results of the first output layer are packed twice before they go into the second one: where each group of four of them ends up
static constexpr int natural(int dword) { // dword 0 to 15 of the packed ones, back to its number in order (0 to 7 the values, 8 to 15 the squares)
#if ZMM
    return Together == 2 ? dword % 4 / 2 * 8 + dword / 4 * 2 + dword % 2 : dword % 4 * 4 + dword / 4;
#else
    return dword / 8 * 8 + dword % 4 * 2 + dword % 8 / 4;
#endif
}
static constexpr int naturalOf32(int k) { // number k after 32 numbers of 32 bits have been packed to 16 bits
#if ZMM
    return k / 8 * 4 + k % 4 + k / 4 % 2 * 16;
#else
    return k / 16 * 16 + k % 16 / 8 * 4 + k % 4 + k / 4 % 2 * 8;
#endif
}
constexpr int NoSquare = 64;
static inline u32 bitsOf(u64 x, const u64* sets) { // which of 8 sets have something of x
#if ZMM
    return _mm512_test_epi64_mask(_mm512_set1_epi64((long long)x), _mm512_load_si512(sets));
#else
    const __m256i v = _mm256_set1_epi64x((long long)x), z = _mm256_setzero_si256();
    const __m256i a = _mm256_cmpeq_epi64(_mm256_and_si256(v, _mm256_load_si256((const __m256i*)sets)), z), b = _mm256_cmpeq_epi64(_mm256_and_si256(v, _mm256_load_si256((const __m256i*)(sets + 4))), z);
    return ~u32(_mm256_movemask_pd(_mm256_castsi256_pd(a)) | _mm256_movemask_pd(_mm256_castsi256_pd(b)) << 4) & 255;
#endif
}
// ---- numbers of the rows for what happens around a piece, see facts.h. "who" = kind * 2 + (its side is not to move)
// Every piece with facts has three rows, a passed pawn has one more:
//  one    part 1: a number of 8 bits per square, see code()
//  two    parts 2 and 11: goes * 16 + safe, how many squares it can go to and how many safe ones. For pawns and kings also part 3, for kings part 6
//  three  part 4: the most valuable piece that is attacked, + 6 if that is worth it. Together with part 3, for pawns part 7 and for kings part 5
constexpr int Codes = 256, Most = 12;
constexpr int Room[6] = {48, 28 * 16, 28 * 16, 28 * 16, 28 * 16, 144}; // of the table "two", for goes * 16 + safe
constexpr int Twos[6] = {4 * 48, 28 * 16, 28 * 16, 28 * 16, 28 * 16, 16 * 2 * 144}, Threes[6] = {8 * 36 * Most, 4 * Most, 4 * Most, 4 * Most, 4 * Most, 6 * 9 * Most};
constexpr int firstOf(const int* rows, int who) {
    int r = who % 2 * rows[(who / 2) % 6];
    for (int k = 0; k < who / 2; k++) r += 2 * rows[k];
    return r;
}
static constexpr struct Firsts {
    int two[12], three[12];
    constexpr Firsts() : two(), three() { for (int w = 0; w < 12; w++) two[w] = firstOf(Twos, w), three[w] = firstOf(Threes, w); }
} First;
// ---- numbers of the rows. The row of a piece that looks at another one has a part for each of the two, see looking() and PlaceType in looped.h
static constexpr struct Codes2 {
    i16 look[4][6][65], place[4][16][65]; // [colour * 2 + mirrored]
    constexpr Codes2() : look(), place() {
        for (int v = 0; v < 4; v++)
            for (int s = 0; s < 64; s++) {
                const int x = s ^ (v >> 1) * 56 ^ (v & 1) * 7, code = (x >> 3) * 15 + (x & 7);
                for (int t = 0; t < 6; t++) look[v][t][s] = i16(t * 2700 - code);
                for (int p = 0; p < 16; p++) place[v][p][s] = i16(((p >> 3 != v >> 1) * 6 + (p & 7) - 1) * 225 + 112 + code);
            }
    }
} Code;
struct Weights {
    // What a piece that comes to a square or leaves it changes, in a single read: its part of the rows of pairs and its row of "side", for each of the two
    // sides that look, and its value (material and piece-square term, black pieces count negative)
    struct alignas(16) Event {
        i16 place[2];
        u16 side[2];
        i32 value;
    };
    Event event[4][16][65]; // [mirrored views][piece][square], all zero for square 64
    alignas(64) u8 pair[PairRows + 1][GT];   // of the pieces, plus 128. The last one is zero (128)
    alignas(64) i16 one[12 * Codes][GT], two[firstOf(Twos, 12)][GT], three[firstOf(Threes, 12)][GT], race[2 * 36 * 3][GT]; // race: part 13
#if ZMM
    // The rows of one, two and three once more, in half the space and in the order of those of pairs. What belongs to the same kind of piece has been
    // moved between the tables so that nearly all of it fits. A number that does not is TooWide, and then the tables above are needed
    static constexpr i8 TooWide = -128;
    alignas(64) i8 one8[12 * Codes][GT], two8[firstOf(Twos, 12)][GT], three8[firstOf(Threes, 12)][GT];
#endif
    alignas(64) i16 own[384][GT], side[768][GT];
    // The rows of "side" once more for a piece that moves: in half the space, with a number per kind of piece and channel added, which cancels out. The order
    // is that of the rows of pairs. sideWide: kinds of pieces with numbers that are too far apart for a byte
    alignas(64) u8 side8[768][GT];
    bool sideWide[12];
    // output layers, per number of pieces. First the largest one, per group of four inputs, plus 128. The last row is never used
#if SIGNED
    static constexpr int Shift = 12 * Pack / 4; // room for second halves, see "again"
#else
    static constexpr int Shift = 0;
#endif
    alignas(4096) u8 l1[8 * (12 * Pack / 4 + Shift) + 1][4 * L1];
    const auto* first(int b) const { return l1 + b * (12 * Pack / 4 + Shift); }
#if SIGNED
    // Two products of 8 bits have to fit into 16 bits together. So something is added to the weights of every input, such that they start at 0, and is taken off
    // again at the end. A group for which that isn't enough is there twice, each time with half of the weights: "again" are these groups
    alignas(64) u8 plus[8][12 * Pack];
    u16 again[8][12 * Pack / 4];
    int agains[8];
#endif
    struct Layers {
        alignas(64) i32 l1b[L1], direct[L1];
        alignas(64) i8 l2[L1 / 2][128];
        alignas(64) i32 l2b[32];
        alignas(64) u8 s1[L1], s2[32];
        alignas(64) i16 l3[32];
        i32 l3b;
        bool calm; // two groups of inputs of the second layer always fit into 16 bits together
    } out[8];
    // With AVX-512 the inputs of every pool get an order of their own: byte b of the packed ones is number turn[pool][b] before that
#if TURN
    alignas(64) u8 turn[12][Pack];
#endif
    int place[12][W]; // where channel k of the net goes among the inputs of a pool
    unsigned number = 0;
    int order[W]; // The channels in another order than in the net, see betterOrder(): channel k of the net is number order[k] here
    int at(int k) const { return k < W ? order[k] : W + order[k - W]; }
    void start() { // the inputs as they are packed
        for (int k = 0; k < 12; k++)
            for (int i = 0; i < W; i++) place[k][i] = packed(order[i]);
#if TURN
        for (int k = 0; k < 12; k++)
            for (int b = 0; b < Pack; b++) turn[k][b] = u8(b);
#endif
    }
    void take(const Net& N) { // with the order that is there, see betterOrder()
        for (int r = 0; r < PairRows; r++)
            for (int k = 0; k < GT; k++) pair[r][inBytes(at(k))] = u8(plus128(k, N.dr[r][inRow(k)]) + 128);
        memset(pair[PairRows], 128, GT);
        memset(one, 0, sizeof one), memset(two, 0, sizeof two), memset(three, 0, sizeof three), memset(race, 0, sizeof race);
        const auto add = [&](i16* to, int part, int row) {
            for (int k = 0; k < GT; k++) to[at(k)] = i16(to[at(k)] + N.fact[factsBefore(part) + row][k]);
        };
        for (int who = 0; who < 12; who++) {
            const int t = who / 2, side = who % 2;
            for (int attacker = 0; attacker < 6; attacker++)
                for (int defender = 0; defender < 6; defender++)
                    for (int twice = 0; twice < 4; twice++) add(one[who * Codes + code(attacker, defender, twice >> 1, twice & 1)], 1, ((who * 6 + attacker) * 6 + defender) * 4 + twice);
            const auto squares = [&](i16* to, int goes, int safe) { add(to, 2, who * 28 + goes), add(to, 11, who * 16 + std::min(15, safe)); };
            const auto attacks = [&](i16* to, int most) { add(to, 4, who * 12 + most % 6 * 2 + most / 6); };
            if (t == 0) {
                for (int r = 0; r < Twos[0]; r++) squares(two[First.two[who] + r], r / 16 % 3, r % 16), add(two[First.two[who] + r], 3, who * 4 + r / 48);
                for (int r = 0; r < Threes[0]; r++) attacks(three[First.three[who] + r], r % Most), add(three[First.three[who] + r], 7, side * 288 + r / Most);
            } else if (t == 5) {
                for (int r = 0; r < Twos[5]; r++) squares(two[First.two[who] + r], r / 16 % 9, r % 16), add(two[First.two[who] + r], 3, who * 4 + r / 144 % 2), add(two[First.two[who] + r], 6, side * 16 + r / 288);
                for (int r = 0; r < Threes[5]; r++) attacks(three[First.three[who] + r], r % Most), add(three[First.three[who] + r], 5, side * 54 + r / Most);
            } else {
                for (int r = 0; r < Twos[t]; r++) squares(two[First.two[who] + r], r / 16, r % 16);
                for (int r = 0; r < Threes[t]; r++) attacks(three[First.three[who] + r], r % Most), add(three[First.three[who] + r], 3, who * 4 + r / Most);
            }
        }
        for (int r = 0; r < 2 * 36 * 3; r++) add(race[r], 13, r);
#if ZMM
        memset(one8, TooWide, sizeof one8), memset(two8, TooWide, sizeof two8), memset(three8, TooWide, sizeof three8);
#endif
        for (int k = 0; k < GT; k++) {
            for (int r = 0; r < 384; r++) own[r][at(k)] = i16(N.b[r][k] + (k < W ? 16256 : 0)); // see Bias1
            for (int r = 0; r < 768; r++) side[r][at(k)] = N.v[r][k];
        }
        for (int p = 0; p < 12; p++) {
            sideWide[p] = false;
            for (int k = 0; k < GT; k++) {
                int least = 1 << 20;
                for (int r = 64 * p; r < 64 * p + 64; r++) least = std::min<int>(least, side[r][k]);
                for (int r = 64 * p; r < 64 * p + 64; r++) {
                    const int v = side[r][k] - least;
                    side8[r][inBytes(k)] = u8(v), sideWide[p] |= v > 255;
                }
            }
        }
        for (int m = 0; m < 4; m++) {
            State S{};
            S.mir[0] = m & 1 ? 7 : 0, S.mir[1] = m & 2 ? 7 : 0;
            for (int pc = 0; pc < 16; pc++)
                for (int s = 0; s < 64 && (pc & 7) && (pc & 7) < 7; s++) {
                    Event& e = event[m][pc][s];
                    e.value = (pc >> 3 ? -1 : 1) * pieceValue(N.psq, S, pc, s);
                    for (int c = 0; c < 2; c++) e.place[c] = Code.place[c * 2 + (m >> c & 1)][pc][s], e.side[c] = u16(key(pc, s ^ S.mir[c], c));
                }
        }
        for (int b = 0; b < 8; b++) {
            Layers& O = out[b];
            memset(&O, 0, sizeof O);
            const auto& h = N.h;
            u8* const rows = (u8*)l1[b * (12 * Pack / 4 + Shift)];
            for (int i = 0; i < IN; i++)
                for (int o = 0; o < L1; o++) {
                    const i8 w = i8(h.l1[b][i / 4][o * 4 + i % 4] ^ 0x80);
                    rows[(i / W * Pack + place[i / W][i % W]) / Together * (Together * L1) + o * Together + place[i / W][i % W] % Together] = u8(w + 128);
                }
#if SIGNED
            constexpr int Groups = 12 * Pack / 4;
            agains[b] = 0;
            for (int g = 0; g < Groups; g++) {
                u8 *const row = rows + g * 4 * L1, *const half = rows + (Groups + agains[b]) * 4 * L1;
                int most = 0;
                for (int j = 0; j < 4; j++) {
                    int least = 255;
                    for (int o = 0; o < L1; o++) least = std::min<int>(least, row[4 * o + j]);
                    least = std::min(least, 128), plus[b][4 * g + j] = u8(128 - least);
                    for (int o = 0; o < L1; o++) row[4 * o + j] = u8(row[4 * o + j] - least);
                }
                for (int k = 0; k < 4 * L1; k += 2) most = std::max(most, row[k] + row[k + 1]);
                if (most * 127 <= 32767) continue;
                for (int k = 0; k < 4 * L1; k++) half[k] = row[k] / 2, row[k] = u8(row[k] - half[k]);
                again[b][agains[b]++] = u16(g);
            }
#endif
            for (int k = 0; k < L1; k++) O.l1b[k] = h.l1b[b][neuronAt(k)], O.s1[k] = u8(h.s1[b][neuronAt(k)]), O.direct[k] = h.dw[b][neuronAt(k)];
            for (int d = 0; d < L1 / 2; d++)
                for (int k = 0; k < 32; k++) memcpy(O.l2[ZMM ? (d - k) & 15 : d] + 4 * k, h.l2[b][natural(d)] + 4 * k, 4);
            memcpy(O.l2b, h.l2b[b], sizeof O.l2b);
            for (int k = 0; k < 32; k++) O.s2[k] = u8(h.s2[b][k]);
            for (int k = 0; k < 32; k++) O.l3[k] = h.l3[b][naturalOf32(k)];
            O.l3b = h.l3b[b], O.calm = true;
            for (int d = 0; d < L1 / 2; d += 2)
                for (int k = 0; k < 128; k += 2) O.calm &= (std::abs(O.l2[d][k]) + std::abs(O.l2[d][k + 1]) + std::abs(O.l2[d + 1][k]) + std::abs(O.l2[d + 1][k + 1])) * 126 <= 32767;
        }
    }
#if ZMM
    void fillBytes(const std::vector<u32>* used) { // of one8, two8 and three8. used: how often every row has been needed in some positions
        constexpr int Far = 1024;
        for (int who = 0; who < 12; who++) {
            const int first[3] = {who * Codes, First.two[who], First.three[who]}, rows[3] = {Codes, Twos[who / 2], Threes[who / 2]};
            const i16(*const from[3])[GT] = {one + first[0], two + first[1], three + first[2]};
            i8(*const to[3])[GT] = {one8 + first[0], two8 + first[1], three8 + first[2]};
            for (int k = 0; k < GT; k++) {
                // What is moved between the tables has to add up to nothing. Look for the moves with the fewest numbers that are too wide
                u64 upTo[3][2 * Far + 2] = {}; // how often a number below v - Far is needed
                for (int q = 0; q < 3; q++) {
                    for (int r = 0; r < rows[q]; r++) upTo[q][std::max(-Far, std::min(Far - 1, int(from[q][r][k]))) + Far + 1] += used[q][first[q] + r] * 1000ull + 1;
                    for (int v = 1; v < 2 * Far + 2; v++) upTo[q][v] += upTo[q][v - 1];
                }
                const auto wide = [&](int q, int move) { return upTo[q][2 * Far + 1] - upTo[q][Far + 128 - move] + upTo[q][Far - 127 - move]; };
                u64 least = ~0ull;
                int move[3] = {};
                for (int a = 0; a < 512 && least; a++)
                    for (int b = 0; b < 512 && least; b++) { // small moves first
                        const int x = a & 1 ? -(a + 1) / 2 : a / 2, y = b & 1 ? -(b + 1) / 2 : b / 2;
                        if (wide(1, x) >= least) break;
                        if (const u64 n = wide(1, x) + wide(2, y) + wide(0, -x - y); n < least) least = n, move[0] = -x - y, move[1] = x, move[2] = y;
                    }
                for (int q = 0; q < 3; q++)
                    for (int r = 0; r < rows[q]; r++) {
                        const int v = from[q][r][k] + move[q];
                        to[q][r][inBytes(k)] = v < -127 || v > 127 ? TooWide : i8(v);
                    }
            }
        }
    }
#endif
    // The bits of a number of part 1: 0 to 2 the cheapest defender (0 none, 1 pawn, 2 knight or bishop, 3 rook, 4 queen, 5 king), 3 to 5 the
    // cheapest attacker, 6 more than one defender, 7 more than one attacker
    static constexpr int code(int attacker, int defender, int attackedTwice, int defendedTwice) { return defender | attacker << 3 | defendedTwice << 6 | attackedTwice << 7; }
};
// ---- what moves on a chess board, with an entry 64 for a piece that is not there
struct Moves {
    alignas(64) u64 lines[65][4]; // diagonal, the other diagonal, file, rank, all without the square itself
    u64 knight[65], king[65];
    u8 apart[64][72]; // how many king moves from one square to another, 5 at most
    constexpr Moves() : lines(), knight(), king(), apart() {
        for (int a = 0; a < 64; a++) {
            for (int b = 0; b < 64; b++) {
                const int x = (b & 7) - (a & 7), y = (b >> 3) - (a >> 3), ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
                if (a != b) {
                    if (x == y) lines[a][0] |= 1ull << b;
                    if (x == -y) lines[a][1] |= 1ull << b;
                    if (!x) lines[a][2] |= 1ull << b;
                    if (!y) lines[a][3] |= 1ull << b;
                    if (ax * ay == 2) knight[a] |= 1ull << b;
                    if (ax < 2 && ay < 2) king[a] |= 1ull << b;
                }
            }
            for (int b = 0; b < 72; b++) {
                const int x = (b & 7) - (a & 7), y = (b >> 3) - (a >> 3), ax = x < 0 ? -x : x, ay = y < 0 ? -y : y, m = ax > ay ? ax : ay;
                apart[a][b] = u8(m < 5 ? m : 5);
            }
        }
    }
};
static constexpr Moves Move;
// What a bishop, rook or queen attacks along a line: subtract twice its bit from the pieces on the line, also with all bits in reverse order.
// No large tables that push other things out of the cache
template <class T> static inline T reversed(T x) { // the bits of every number of 64 bits in reverse order
#ifdef __aarch64__
    return {vrev64q_u8(vrbitq_u8(x.a)), vrev64q_u8(vrbitq_u8(x.b))};
#else
    const __m256i bytes = _mm256_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
#ifndef __GFNI__
    const __m256i four = _mm256_set1_epi8(15), high = _mm256_setr_epi8(0, 128 - 256, 64, 192 - 256, 32, 160 - 256, 96, 224 - 256, 16, 144 - 256, 80, 208 - 256, 48, 176 - 256, 112, 240 - 256, 0, 128 - 256, 64, 192 - 256, 32, 160 - 256, 96, 224 - 256, 16, 144 - 256, 80, 208 - 256, 48, 176 - 256, 112, 240 - 256);
    const __m256i low = _mm256_and_si256(_mm256_srli_epi16(high, 4), four);
#endif
#if ZMM
    if constexpr (sizeof(T) == 64) {
        x = _mm512_shuffle_epi8(x, _mm512_broadcast_i64x4(bytes));
#ifdef __GFNI__
        return _mm512_gf2p8affine_epi64_epi8(x, _mm512_set1_epi64(0x8040201008040201), 0);
#else
        const __m512i f = _mm512_set1_epi8(15);
        return _mm512_or_si512(_mm512_shuffle_epi8(_mm512_broadcast_i64x4(high), _mm512_and_si512(x, f)), _mm512_shuffle_epi8(_mm512_broadcast_i64x4(low), _mm512_and_si512(_mm512_srli_epi16(x, 4), f)));
#endif
    } else
#endif
    {
        x = _mm256_shuffle_epi8(x, bytes);
#ifdef __GFNI__
        return _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(0x8040201008040201), 0);
#else
        return _mm256_or_si256(_mm256_shuffle_epi8(high, _mm256_and_si256(x, four)), _mm256_shuffle_epi8(low, _mm256_and_si256(_mm256_srli_epi16(x, 4), four)));
#endif
    }
#endif
}
static inline __m256i along(__m256i line, __m256i squares, __m256i occ) {
    const __m256i on = _mm256_and_si256(occ, line), twice = _mm256_sllv_epi64(_mm256_set1_epi64x(2), squares), back = _mm256_srlv_epi64(_mm256_set1_epi64x((long long)(1ull << 63)), squares);
    return _mm256_and_si256(_mm256_xor_si256(_mm256_sub_epi64(on, twice), reversed(_mm256_sub_epi64(reversed(on), _mm256_add_epi64(back, back)))), line);
}
#if ZMM
static inline __m512i along(__m512i line, __m512i squares, __m512i occ) {
    const __m512i on = _mm512_and_si512(occ, line), twice = _mm512_sllv_epi64(_mm512_set1_epi64(2), squares), back = _mm512_srlv_epi64(_mm512_set1_epi64((long long)(1ull << 63)), squares);
    return _mm512_ternarylogic_epi64(_mm512_sub_epi64(on, twice), reversed(_mm512_sub_epi64(reversed(on), _mm512_add_epi64(back, back))), line, 0x28); // (a ^ b) & c
}
#endif
struct Lines { u64 bishop, rook; };
static inline Lines linesFrom(int s, u64 occ) { // of one square
    alignas(32) u64 x[4];
    _mm256_store_si256((__m256i*)x, along(_mm256_load_si256((const __m256i*)Move.lines[s]), _mm256_set1_epi64x(s), _mm256_set1_epi64x((long long)occ)));
    return {x[0] | x[1], x[2] | x[3]};
}
static constexpr int SlotKind[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5};
static constexpr struct SlotCodes { // the same per slot, for pieces of the usual kind
    alignas(64) i16 look[32], place[2][32];
    constexpr SlotCodes() : look(), place() {
        for (int i = 0; i < 32; i++) {
            look[i] = i16(SlotKind[i % 16] * 2700);
            for (int c = 0; c < 2; c++) place[c][i] = i16(((i / 16 != c) * 6 + SlotKind[i % 16]) * 225 + 112);
        }
    }
} OfSlot;
constexpr int Vectors = 64 / B; // for 32 numbers of 16 bits
static inline V wide16(const u8* p) { // 16 or 32 bytes to 16 bits
#if ZMM
    return _mm512_cvtepu8_epi16(_mm256_load_si256((const __m256i*)p));
#else
    return _mm256_cvtepu8_epi16(_mm_load_si128((const __m128i*)p));
#endif
}
static inline V perSide(int v, int a, int b) { // a for the slots of white and b for those of black, in vector v of all slots
#if ZMM
    (void)v;
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(short(a))), _mm256_set1_epi16(short(b)), 1);
#else
    return _mm256_set1_epi16(short(v ? b : a));
#endif
}
static inline V codeOf(V square) { // rank * 15 + file
    const V r = shr3(square);
    return add16(square, sub16(shl16<3>(r), r));
}
static inline int viewOf(const State1& S, int c) { return c * 2 + (S.mir[c] != 0); }
static inline int viewsOf(const State1& S) { return (S.mir[0] != 0) + 2 * (S.mir[1] != 0); } // of both sides
static inline u32 alive(const State1& S) {
#if ZMM
    return ~_mm256_movepi8_mask(_mm256_slli_epi16(_mm256_load_si256((const __m256i*)S.sq), 1));
#else
    return ~u32(_mm256_movemask_epi8(_mm256_slli_epi16(_mm256_load_si256((const __m256i*)S.sq), 1)));
#endif
}
static inline int pieceOf(const State1& S, int i) { return S.kind[i] + 1 + (i >> 4 << 3); }
// ---- products
// The first factor is kept so much larger than it is, Bias1 in the state of the piece and Bias2 in the sums of the side, that its upper limit is
// that of numbers of 16 bits, and that a subtraction down to zero gives the lower one
constexpr int Bias1 = 16256, Bias2 = 32767 - ONE - Bias1;
struct Steady { // constants for the loops over the pieces, made before them
    const V plusMinus = all16(short(0xFF01)), under = all16(32767 - ONE), least = all16(-2 * ONE), most = all16(2 * ONE);
};
static inline V product(const V a, const V side, const V b, const Steady& C) { // see product() in looped.h
    const V x = shl16<7>(subsu16(adds16(a, side), C.under)), y = min16(max16(b, C.least), C.most);
    return mulhrs(x, y);
}
// ---- states
template <int F> static inline void addRow(i16* a, const i16* x) { // F = 1 or -1
    for (int g = 0; g < 2 * G; g++) store(a + g * Half, F > 0 ? add16(load(a + g * Half), load(x + g * Half)) : sub16(load(a + g * Half), load(x + g * Half)));
}
static inline const i16* sideRow(const Weights& N, const State1& S, int view, int pc, int s) { return N.side[key(pc, s ^ S.mir[view], view)]; }
static inline void sideSum(const Weights& N, State1& S, int c) { // from scratch
    for (int g = 0; g < 2 * G; g++) store(S.A[c] + g * Half, all16(g < G ? Bias2 : 0));
    int i;
    FORB(i, alive(S)) addRow<1>(S.A[c], sideRow(N, S, c, pieceOf(S, i), S.sq[i]));
}
static inline i32 sumValues(const Weights& N, const State1& S) {
    const auto& v = N.event[viewsOf(S)];
    i32 x = 0;
    int i;
    FORB(i, alive(S)) x += v[pieceOf(S, i)][S.sq[i]].value;
    return x;
}
// Rows of the pieces: number "look" of the one that looks + number "place" of the one that is seen
struct Looks {
    alignas(64) i16 v[32];                // look alone
    // The rows with the places that have been filled and left, in bytes from the first row
#if ZMM // what belongs to a piece side by side, for a single read (see Inputs)
    alignas(64) u32 way[2][32][2], last[32]; // filled and left, twice; left the second time if only one place has been filled
#else
    alignas(64) i32 in[2][32], out[2][32];
#endif
};
struct Way { // the rows of a piece
    const u8 *in, *out, *in2, *out2;
};
template <int NI, int NO> static inline Way wayOf(const Looks& L, const u8* pair, int i) {
    Way w{};
#if ZMM
    u64 a;
    if (NI) memcpy(&a, L.way[0][i], 8), w.in = pair + u32(a), w.out = pair + (a >> 32);
    if (NI > 1) memcpy(&a, L.way[1][i], 8), w.in2 = pair + u32(a), w.out2 = pair + (a >> 32);
    else if (NO > 1) w.out2 = pair + L.last[i];
#else
    if (NI) w.in = pair + L.in[0][i], w.out = pair + L.out[0][i];
    if (NI > 1) w.in2 = pair + L.in[1][i];
    if (NO > 1) w.out2 = pair + L.out[1][i];
#endif
    return w;
}
static inline void noWay(Looks& L, int i) { // rows of zeros, for a piece that is ready
    constexpr u32 none = u32(PairRows * GT);
#if ZMM
    const u64 both = none | u64(none) << 32;
    memcpy(L.way[0][i], &both, 8), memcpy(L.way[1][i], &both, 8), L.last[i] = none;
#else
    L.in[0][i] = L.in[1][i] = L.out[0][i] = L.out[1][i] = i32(none);
#endif
}
static inline void looksOf(const State1& S, Looks& L) {
#pragma GCC unroll 2
    for (int v = 0; v < Vectors; v++) store(L.v + v * Half, sub16(load(OfSlot.look + v * Half), codeOf(xor_(wide16(S.sq + v * Half), perSide(v, S.mir[0], 56 ^ S.mir[1])))));
    if (__builtin_expect(S.odd != 0, 0)) {
        int i;
        FORB(i, S.odd) L.v[i] = Code.look[viewOf(S, i >> 4)][S.kind[i]][S.sq[i]];
    }
}
static inline void offsets(i32* to, V rows) { // of 32 or 16 rows, in bytes
#if ZMM
    const V a = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(rows)), b = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(rows, 1));
#else
    const V a = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(rows)), b = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(rows, 1));
#endif
    if (GT == 128) store(to, shl32<7>(a)), store(to + B / 4, shl32<7>(b));
    else store(to, mullo32(a, all32(GT))), store(to + B / 4, mullo32(b, all32(GT)));
}
#if ZMM
static inline void bothOffsets(u32 (*to)[2], V rows, V rows2) { // the same of two such lists, in pairs
    const auto bytes = [](V a) { return GT == 128 ? shl32<7>(a) : mullo32(a, all32(GT)); };
    alignas(64) static constexpr struct Pairs {
        i32 v[2][16];
        constexpr Pairs() : v() { for (int k = 0; k < 32; k++) v[k / 16][k % 16] = k / 2 + k % 2 * 16; }
    } pairs;
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++) {
        const V a = bytes(_mm512_cvtepi16_epi32(h ? _mm512_extracti64x4_epi64(rows, 1) : _mm512_castsi512_si256(rows))), b = bytes(_mm512_cvtepi16_epi32(h ? _mm512_extracti64x4_epi64(rows2, 1) : _mm512_castsi512_si256(rows2)));
        store(to[16 * h], _mm512_permutex2var_epi32(a, load(pairs.v[0]), b)), store(to[16 * h + 8], _mm512_permutex2var_epi32(a, load(pairs.v[1]), b));
    }
}
#endif
static inline void placesOf(const State1& S, int c, i16* at) { // of all pieces, in the view of side c
#pragma GCC unroll 2
    for (int v = 0; v < Vectors; v++) store(at + v * Half, add16(load(OfSlot.place[c] + v * Half), codeOf(xor_(wide16(S.sq + v * Half), all16(c * 56 ^ S.mir[c])))));
    if (__builtin_expect(S.odd != 0, 0)) {
        int i;
        FORB(i, S.odd) at[i] = Code.place[viewOf(S, c)][pieceOf(S, i)][S.sq[i]];
    }
}
// ---- facts, see facts.h and trainer/facts.h
using Board = NetBoard;
struct Facts {
    alignas(16) u64 hit[2], free[2], moves[2], calm[2]; // what the other side attacks, passed pawns, squares that no piece of its own stands on and no pawn attacks, safe squares
    u64 occ;                     // all pieces
    u32 some;                    // slots of the pieces with a row that tells something. These get all their rows
    alignas(64) u64 to[32];      // what every piece attacks
    alignas(64) u8 cheap[2][64]; // by side and square: number of the row of part 1
    alignas(64) u8 info[2][64];  // by side and square: 1 beside or behind an own pawn (see mates), 2 a passed pawn, 4 pinned, 8 uncovers, 16 own piece, 32 enemy, 64 attacked, 128 defended
    alignas(64) u8 goes[32], safe[32]; // by slot: how many squares it can go to, and how many safe ones. For pawns only allFacts() has them
    u32 passed;                  // slots of the passed pawns
    u32 worth;                   // slots of the pieces that attack something that is worth it
    int king[2], check[2];       // rows of the king: how it is attacked (without the side), which checks there are
    alignas(64) i16 one[32], two[32], three[32]; // the rows of the tables by slot, see numbers(). To three belongs what the piece attacks
};
// 64 bytes, one per square, from 8 sets of squares: set k gives bit k
static inline void perSquare(const u64* sets, u8* to) {
#if ZMM && defined(__AVX512VBMI__) && defined(__GFNI__)
    alignas(64) static constexpr struct Turn {
        u8 v[64];
        constexpr Turn() : v() {
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++) v[r * 8 + 7 - k] = u8(k * 8 + r);
        }
    } turn;
    _mm512_store_si512(to, _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x8040201008040201), _mm512_permutexvar_epi8(_mm512_load_si512(turn.v), _mm512_load_si512(sets)), 0));
#elif defined(__GFNI__)
    const __m256i a = _mm256_load_si256((const __m256i*)sets), b = _mm256_load_si256((const __m256i*)(sets + 4)); // sets 0 to 3 and 4 to 7
    const __m256i swapped = _mm256_setr_epi8(8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7, 8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7);
    // the affine instruction wants the sets in reverse order
    const __m256i x = _mm256_shuffle_epi8(_mm256_permute2x128_si256(a, b, 0x20), swapped), y = _mm256_shuffle_epi8(_mm256_permute2x128_si256(a, b, 0x31), swapped); // 1 0 | 5 4 and 3 2 | 7 6, by rank
    const __m256i lo = _mm256_unpacklo_epi16(y, x), hi = _mm256_unpackhi_epi16(y, x);    // 3 2 1 0 | 7 6 5 4 for ranks 0 to 3 and 4 to 7
    const __m256i order = _mm256_setr_epi32(4, 0, 5, 1, 6, 2, 7, 3), ones = _mm256_set1_epi64x(0x8040201008040201);
    _mm256_store_si256((__m256i*)to, _mm256_gf2p8affine_epi64_epi8(ones, _mm256_permutevar8x32_epi32(lo, order), 0));
    _mm256_store_si256((__m256i*)(to + 32), _mm256_gf2p8affine_epi64_epi8(ones, _mm256_permutevar8x32_epi32(hi, order), 0));
#else
    for (int r = 0; r < 8; r++) {
        // the 8 bytes of rank r of all sets, as a matrix of 8 x 8 bits that is turned
        u64 x = 0;
        for (int k = 0; k < 8; k++) x |= u64(u8(sets[k] >> 8 * r)) << 8 * k;
        u64 t = (x ^ x >> 7) & 0x00AA00AA00AA00AA;
        x ^= t ^ t << 7, t = (x ^ x >> 14) & 0x0000CCCC0000CCCC;
        x ^= t ^ t << 14, t = (x ^ x >> 28) & 0x00000000F0F0F0F0;
        x ^= t ^ t << 28;
        memcpy(to + 8 * r, &x, 8);
    }
#endif
}
static inline void pawnsTo(const u8* q, int c, u64* to) { // what the pawns on these 8 squares attack. Nothing for 64
#if ZMM
    const __m512i b = _mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)q)));
    const __m512i l = _mm512_and_si512(b, _mm512_set1_epi64(NotA)), r = _mm512_and_si512(b, _mm512_set1_epi64(NotH));
    _mm512_store_si512(to, c ? _mm512_or_si512(_mm512_srli_epi64(l, 9), _mm512_srli_epi64(r, 7)) : _mm512_or_si512(_mm512_slli_epi64(l, 7), _mm512_slli_epi64(r, 9)));
#else
#pragma GCC unroll 2
    for (int k = 0; k < 8; k += 4) {
        int four;
        memcpy(&four, q + k, 4);
        const __m256i b = _mm256_sllv_epi64(_mm256_set1_epi64x(1), _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(four)));
        const __m256i l = _mm256_and_si256(b, _mm256_set1_epi64x(NotA)), r = _mm256_and_si256(b, _mm256_set1_epi64x(NotH));
        _mm256_store_si256((__m256i*)(to + k), c ? _mm256_or_si256(_mm256_srli_epi64(l, 9), _mm256_srli_epi64(r, 7)) : _mm256_or_si256(_mm256_slli_epi64(l, 7), _mm256_slli_epi64(r, 9)));
    }
#endif
}
static inline u32 pawnsWith(const u64* to, u64 aims, const u8* q, u64 marked, u32& worth) { // which of 8 pawns attack one of the aims or stand on a marked square
#if ZMM
    const __m512i b = _mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)q)));
    worth = _mm512_test_epi64_mask(_mm512_load_si512(to), _mm512_set1_epi64((long long)aims));
    return worth | _mm512_test_epi64_mask(b, _mm512_set1_epi64((long long)marked));
#else
    u32 on = 0;
    worth = 0;
    const __m256i zero = _mm256_setzero_si256();
#pragma GCC unroll 2
    for (int k = 0; k < 8; k += 4) {
        int four;
        memcpy(&four, q + k, 4);
        const __m256i b = _mm256_sllv_epi64(_mm256_set1_epi64x(1), _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(four)));
        worth |= (_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_load_si256((const __m256i*)(to + k)), _mm256_set1_epi64x((long long)aims)), zero))) ^ 15) << k;
        on |= (_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(b, _mm256_set1_epi64x((long long)marked)), zero))) ^ 15) << k;
    }
    return on | worth;
#endif
}
static inline u32 slotsOf(const State1& S, u64 squares) { // slots of the pieces on these squares
    u32 x = 0;
    for (; squares; squares &= squares - 1) x |= u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)S.sq), _mm256_set1_epi8(char(__builtin_ctzll(squares))))));
    return x;
}
static inline void findFacts(const State1& S, const Board& P, int stm, Facts& X) {
    u64 by[2][6], once[2], twice[2], all[2], blockers[2];
    for (int c = 0; c < 2; c++) all[c] = P.men[c][0] | P.men[c][1] | P.men[c][2] | P.men[c][3] | P.men[c][4] | P.men[c][5];
    const u64 occ = all[0] | all[1];
    // The lines of the queens and those from the squares of the kings, and the only pieces between a king and a bishop, rook or queen of
    // the other side: the first piece on a line, if such a piece is the next one behind it
    alignas(64) u64 ofQueen[8], ofKing[8], blocks[8]; // four lines per side. The first number of two has both diagonals, the third one file and rank
    const u64(*const L)[4] = Move.lines;
    const auto cat = [](const u64* a, const u64* b) { return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i*)a)), _mm_load_si128((const __m128i*)b), 1); };
    {
        const int k0 = S.sq[15], k1 = S.sq[31], q0 = S.sq[14], q1 = S.sq[30];
        const auto diagonal = [&](int c) { return (long long)(P.men[c][2] | P.men[c][4]); };
        const auto straight = [&](int c) { return (long long)(P.men[c][3] | P.men[c][4]); };
#if ZMM
        const auto both = [](__m256i a, __m256i b) { return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1); };
        const auto of = [&](int a, int b) { return both(_mm256_load_si256((const __m256i*)L[a]), _mm256_load_si256((const __m256i*)L[b])); };
        const auto at = [&](int a, int b) { return both(_mm256_set1_epi64x(a), _mm256_set1_epi64x(b)); };
        const auto pairs = [](__m512i x) { return _mm512_or_si512(x, _mm512_shuffle_epi32(x, _MM_PERM_ENUM(0x4E))); };
        const __m512i every = _mm512_set1_epi64((long long)occ), line = of(k0, k1), k = at(k0, k1);
        _mm512_store_si512(ofQueen, pairs(along(of(q0, q1), at(q0, q1), every)));
        const __m512i a = along(line, k, every), first = _mm512_and_si512(a, every), rest = _mm512_andnot_si512(first, every);
        _mm512_store_si512(ofKing, pairs(a));
        const __m512i far = both(_mm256_setr_epi64x(diagonal(1), diagonal(1), straight(1), straight(1)), _mm256_setr_epi64x(diagonal(0), diagonal(0), straight(0), straight(0)));
        const __m512i next = _mm512_and_si512(along(line, k, rest), _mm512_and_si512(rest, far)), up = _mm512_sllv_epi64(_mm512_set1_epi64(-1), k);
        const __mmask8 above = _mm512_test_epi64_mask(next, up), below = _mm512_test_epi64_mask(_mm512_andnot_si512(up, next), next);
        _mm512_store_si512(blocks, _mm512_mask_or_epi64(_mm512_maskz_and_epi64(above, first, up), below, _mm512_maskz_and_epi64(above, first, up), _mm512_andnot_si512(up, first)));
#else
        const __m256i every = _mm256_set1_epi64x((long long)occ);
#pragma GCC unroll 2
        for (int c = 0; c < 2; c++) {
            const auto pairs = [](__m256i x) { return _mm256_or_si256(x, _mm256_unpackhi_epi64(x, x)); };
            const __m256i line = _mm256_load_si256((const __m256i*)L[c ? k1 : k0]), k = _mm256_set1_epi64x(c ? k1 : k0), zero = _mm256_setzero_si256();
            _mm256_store_si256((__m256i*)(ofQueen + 4 * c), pairs(along(_mm256_load_si256((const __m256i*)L[c ? q1 : q0]), _mm256_set1_epi64x(c ? q1 : q0), every)));
            const __m256i a = along(line, k, every), first = _mm256_and_si256(a, every), rest = _mm256_andnot_si256(first, every);
            _mm256_store_si256((__m256i*)(ofKing + 4 * c), pairs(a));
            const __m256i far = _mm256_setr_epi64x(diagonal(c ^ 1), diagonal(c ^ 1), straight(c ^ 1), straight(c ^ 1));
            const __m256i next = _mm256_and_si256(along(line, k, rest), _mm256_and_si256(rest, far)), up = _mm256_sllv_epi64(_mm256_set1_epi64x(-1), k);
            const __m256i noneAbove = _mm256_cmpeq_epi64(_mm256_and_si256(next, up), zero), noneBelow = _mm256_cmpeq_epi64(_mm256_andnot_si256(up, next), zero);
            _mm256_store_si256((__m256i*)(blocks + 4 * c), _mm256_or_si256(_mm256_andnot_si256(noneAbove, _mm256_and_si256(first, up)), _mm256_andnot_si256(noneBelow, _mm256_andnot_si256(up, first))));
        }
#endif
        for (int c = 0; c < 2; c++) blockers[c] = blocks[4 * c] | blocks[4 * c + 1] | blocks[4 * c + 2] | blocks[4 * c + 3];
    }
#if ZMM
    const __m512i every = _mm512_set1_epi64((long long)occ);
#else
    const __m256i every = _mm256_set1_epi64x((long long)occ);
#endif
    for (int c = 0; c < 2; c++) {
        const u8* q = S.sq + 16 * c;
        u64* to = X.to + 16 * c;
        const u64 m = P.men[c][0], l = c ? (m & NotA) >> 9 : (m & NotA) << 7, r = c ? (m & NotH) >> 7 : (m & NotH) << 9;
        pawnsTo(q, c, to);
        const __m128i eight = _mm_loadl_epi64((const __m128i*)(q + 8));
#if ZMM
        const __m512i line = _mm512_inserti64x4(_mm512_castsi256_si512(cat(L[q[10]], L[q[11]])), cat(L[q[12]] + 2, L[q[13]] + 2), 1);
        const __m512i a = along(line, _mm512_cvtepu8_epi64(_mm_shuffle_epi8(eight, _mm_setr_epi8(2, 2, 3, 3, 4, 4, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1))), every);
        // knights | king and queen
        const __m512i others = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_castsi128_si256(_mm_set_epi64x((long long)Move.knight[q[9]], (long long)Move.knight[q[8]]))), _mm256_castsi128_si256(_mm_set_epi64x((long long)Move.king[q[15]], (long long)(ofQueen[4 * c] | ofQueen[4 * c + 2]))), 1);
        _mm512_store_si512(to + 8, _mm512_permutex2var_epi64(_mm512_or_si512(a, _mm512_shuffle_epi32(a, _MM_PERM_ENUM(0x4E))), _mm512_setr_epi64(8, 9, 0, 2, 4, 6, 12, 13), others));
#else
        alignas(32) u64 x[8];
        const auto four = [&](int k, __m256i line, __m128i squares) __attribute__((always_inline)) {
            const __m256i a = along(line, _mm256_cvtepu8_epi64(squares), every);
            _mm256_store_si256((__m256i*)(x + 4 * k), _mm256_or_si256(a, _mm256_unpackhi_epi64(a, a)));
        };
        four(0, cat(L[q[10]], L[q[11]]), _mm_shuffle_epi8(eight, _mm_setr_epi8(2, 2, 3, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)));
        four(1, cat(L[q[12]] + 2, L[q[13]] + 2), _mm_shuffle_epi8(eight, _mm_setr_epi8(4, 4, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)));
        to[8] = Move.knight[q[8]], to[9] = Move.knight[q[9]], to[10] = x[0], to[11] = x[2], to[12] = x[4], to[13] = x[6], to[14] = ofQueen[4 * c] | ofQueen[4 * c + 2], to[15] = Move.king[q[15]];
#endif
        u64 o = l | r, t = l & r;
        by[c][0] = o;
        if (__builtin_expect(S.odd >> 16 * c & 0xFFFF, 0)) { // pieces in the slot of another kind
            for (int k = 1; k < 6; k++) by[c][k] = 0;
            for (int i = 0; i < 16; i++)
                if (const int k = S.kind[16 * c + i]) {
                    const Lines y = linesFrom(q[i], occ);
                    to[i] = k == 1 ? Move.knight[q[i]] : k == 5 ? Move.king[q[i]] : (k != 3 ? y.bishop : 0) | (k != 2 ? y.rook : 0), by[c][k] |= to[i], t |= o & to[i], o |= to[i];
                }
        } else {
#pragma GCC unroll 8
            for (int i = 8; i < 16; i++) t |= o & to[i], o |= to[i];
            by[c][1] = to[8] | to[9], by[c][2] = to[10] | to[11], by[c][3] = to[12] | to[13], by[c][4] = to[14], by[c][5] = to[15];
        }
        once[c] = o, twice[c] = t;
    }
    u32 some = 0, worth = 0;
    for (int c = 0; c < 2; c++) {
        const int e = c ^ 1, k = S.sq[15 + 16 * c];
        const u64 own = all[c], enemy = all[e], held = once[c], hit = once[e], ring = Step.v[3][k], *b = by[e], *men = P.men[e], *mine = P.men[c];
        const u64 pinned = blockers[c], uncovers = blockers[e];
        // the king: how many pieces attack squares next to it, how many of these are weak, and which safe checks there are
        int hits = __builtin_popcountll(men[0] & byPawns(ring, c));
        if (__builtin_expect(S.odd >> 16 * e & 0xFFFF, 0)) {
            hits = 0;
            for (int i = 0; i < 16; i++) hits += (X.to[16 * e + i] & ring) != 0;
        } else {
#pragma GCC unroll 8
            for (int i = 8; i < 16; i++) hits += (X.to[16 * e + i] & ring) != 0;
        }
        const u64 open = ~enemy & (~held | (twice[e] & ~twice[c] & ring)), r4 = ofKing[4 * c + 2] & open, b4 = ofKing[4 * c] & open;
        X.king[c] = std::min(5, hits) * 9 + __builtin_popcountll(ring & hit & ~twice[c]);
        X.check[c] = ((Step.v[2][k] & open & b[1]) != 0) + ((b4 & b[2]) != 0) * 2 + ((r4 & b[3]) != 0) * 4 + (((b4 | r4) & b[4]) != 0) * 8;
        u64 x = men[0], y = mine[0];
        x |= beside(x);
        for (int d = 8; d < 64; d *= 2) x |= c ? x << d : x >> d, y |= y << d | y >> d;
        const u64 free = ~(c ? x << 8 : x >> 8) & mine[0], bare = enemy & ~hit;
        const u64 big = bare | men[3] | men[4] | men[5], moves = ~own & ~b[0], calm = ~own & (~hit | twice[c]);
        alignas(64) u64 aims[8] = {bare | (enemy & ~men[0]), big, big, bare | men[4] | men[5], bare | men[5], bare, 0, 0};
        const u64 r1 = calm & ~b[0], r3 = r1 & ~(b[1] | b[2]), r5 = r3 & ~b[3];
        alignas(64) u64 rest[8] = {calm, r1, r1, r3, r5, r5 & ~b[4], 0, 0};
        // The cheapest attacker is a pawn, a knight or bishop, a rook, a queen or the king
        const u64 minor = b[1] | b[2], aP = b[0], aM = minor & ~aP, u2 = aP | minor, aR = b[3] & ~u2, u3 = u2 | b[3], aQ = b[4] & ~u3, u4 = u3 | b[4], aK = b[5] & ~u4;
        const u64 *d = by[c], dP = d[0], minor2 = d[1] | d[2], dM = dP | minor2, dR = dM | d[3], dQ = dR | d[4], qK = d[5] & ~dQ;
        // a defended piece that costs the other side more than it can win back
        const u64 bad = (aK & dQ) | (mine[0] & ((aM & dP) | (aR & dM) | (aQ & dR))) | ((mine[1] | mine[2]) & ((aR & dP) | (aQ & dR))) | (mine[3] & aQ & dM);
        const u64 marked = pinned | uncovers | free | (hit & ~bad);
        const u64 onlyR = d[3] & ~dM, onlyM = minor2 & ~dP;
        alignas(64) const u64 z[8] = {dP | onlyR | qK, onlyM | onlyR, (d[4] & ~dR) | qK, aP | aR | aK, aM | aR, aQ | aK, twice[c], twice[e]};
        perSquare(z, X.cheap[c]);
        alignas(64) const u64 z2[8] = {beside(y), free, pinned, uncovers, own, enemy, hit, held};
        perSquare(z2, X.info[c]);
        const u8 *q = S.sq + 16 * c, *kind = S.kind + 16 * c;
        const u64* to = X.to + 16 * c;
        const u64 kingMoves = ~own & ~hit;
        u32 on, w;
        X.moves[c] = moves, X.calm[c] = calm;
        const auto one = [&](int i, int t) __attribute__((always_inline)) {
            const int goes = __builtin_popcountll(to[i] & (t == 5 ? kingMoves : moves)), safe = std::min(15, __builtin_popcountll(to[i] & rest[t]));
            const u32 good = (to[i] & aims[t]) != 0;
            X.goes[16 * c + i] = u8(goes), X.safe[16 * c + i] = u8(safe), w |= good << i;
            on |= (good | u32(marked >> (q[i] & 63) & 1) | u32(goes <= 3) | u32(safe <= 1)) << i;
        };
        if (__builtin_expect(S.odd >> 16 * c & 0xFFFF, 0)) {
            on = w = 0;
            for (int i = 0; i < 16; i++) {
                const u32 before = on;
                if (q[i] == NoSquare) continue;
                one(i, kind[i]);
                if (!kind[i]) on = before | (w & 1u << i) | u32(marked >> q[i] & 1) << i;
            }
        } else {
            on = pawnsWith(to, aims[0], q, marked, w);
#if ZMM
            const __m512i t8 = _mm512_load_si512(to + 8), b = _mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(q + 8))));
            const auto every = [](u64 x) { return _mm512_set1_epi64((long long)x); };
            const __m512i aim = _mm512_mask_set1_epi64(_mm512_mask_set1_epi64(_mm512_mask_set1_epi64(every(big), 0x30, (long long)aims[3]), 0x40, (long long)aims[4]), 0x80, (long long)bare);
            const __m512i calm8 = _mm512_mask_set1_epi64(_mm512_mask_set1_epi64(_mm512_mask_set1_epi64(every(r1), 0x30, (long long)r3), 0x40, (long long)r5), 0x80, (long long)rest[5]);
            const __m512i goes = _mm512_popcnt_epi64(_mm512_and_si512(t8, _mm512_mask_set1_epi64(every(moves), 0x80, (long long)kingMoves))), safe = _mm512_min_epu64(_mm512_popcnt_epi64(_mm512_and_si512(t8, calm8)), every(15));
            const u32 good = _mm512_test_epi64_mask(t8, aim);
            on |= (good | _mm512_test_epi64_mask(b, every(marked)) | _mm512_cmple_epi64_mask(goes, every(3)) | _mm512_cmple_epi64_mask(safe, every(1))) << 8, w |= good << 8;
            _mm_storel_epi64((__m128i*)(X.goes + 16 * c + 8), _mm512_cvtepi64_epi8(goes)), _mm_storel_epi64((__m128i*)(X.safe + 16 * c + 8), _mm512_cvtepi64_epi8(safe));
#else
            one(8, 1), one(9, 1), one(10, 2), one(11, 2), one(12, 3), one(13, 3), one(14, 4), one(15, 5);
#endif
        }
        on |= 0x8000; // the king always
        some |= on << 16 * c, worth |= w << 16 * c, X.free[c] = free;
    }
    X.occ = occ, X.hit[0] = once[1], X.hit[1] = once[0], X.passed = slotsOf(S, X.free[0] | X.free[1]);
    X.some = some & alive(S), X.worth = worth;
}
static constexpr struct Picks {
    u8 most[64]; // from the kinds of pieces that are attacked to the number of the most valuable one, see Kinds
    alignas(16) u8 ahead8[16], here8[16];
    i16 ahead[16], here[4]; // for the rows of part 7: from bits 4 to 7 of info in front of a pawn, and from bits 0 and 1 where it stands
    constexpr Picks() : most(), ahead8(), here8(), ahead(), here() {
        for (int m = 0; m < 64; m++) most[m] = Kind.most[m];
        for (int m = 0; m < 16; m++) ahead[m] = i16(((m & 1 ? 1 : m & 2 ? 2 : 0) * 3 + (!(m & 4) ? 0 : m & 8 ? 1 : 2)) * 2);
        for (int m = 0; m < 4; m++) here[m] = i16((m >> 1) * 18 + (m & 1));
        for (int m = 0; m < 16; m++) ahead8[m] = u8(ahead[m]), here8[m] = u8(here[m & 3]);
    }
} Pick;
// The rows of the three tables for a piece. The table three also needs what the piece attacks, see attacked()
static constexpr struct SlotRows { // where the rows of a slot begin, by the side to move. For pieces of the usual kind
    alignas(64) i16 one[2][32], two[2][32], three[2][32], pinsTwo[32], pinsThree[32]; // the last two: how far on if it is pinned or uncovers something
    constexpr SlotRows() : one(), two(), three(), pinsTwo(), pinsThree() {
        for (int i = 0; i < 32; i++) {
            const int t = SlotKind[i & 15];
            for (int stm = 0; stm < 2; stm++) {
                const int who = t * 2 + (i >> 4 != stm);
                one[stm][i] = i16(who * Codes), two[stm][i] = i16(First.two[who]), three[stm][i] = i16(First.three[who]);
            }
            pinsTwo[i] = i16(t % 5 ? 0 : Room[t]), pinsThree[i] = i16(t % 5 ? Most : 0);
        }
    }
} SlotRow;
#if ZMM && defined(__AVX512VBMI__) && defined(__GFNI__) && defined(__AVX512VPOPCNTDQ__)
#define WIDE_FACTS 1
#else
#define WIDE_FACTS 0
#endif
#if WIDE_FACTS
// The same as findFacts() for both sides at once, for positions without odd pieces. "Pairs" are two sets of squares, for white and for black
struct Orders {
    alignas(64) u8 cheap[2][64], info[2][64]; // for perSquare(): byte 8 * rank + 7 - k is the rank of set k
    constexpr Orders() : cheap(), info() {
        for (int c = 0; c < 2; c++) {
            // sets of the first register: 0 to 5 three pairs, 6 and 7 the squares that are attacked twice. Of the other two: pawns beside, free pawns, blockers, pieces, 8 and 9 attacked
            const int one[8] = {c, 2 + c, 4 + c, c ^ 1, 2 + (c ^ 1), 4 + (c ^ 1), 6 + c, 6 + (c ^ 1)}, two[8] = {c, 2 + c, 4 + c, 4 + (c ^ 1), 6 + c, 6 + (c ^ 1), 8 + (c ^ 1), 8 + c};
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++) cheap[c][r * 8 + 7 - k] = u8(one[k] * 8 + r), info[c][r * 8 + 7 - k] = u8(two[k] * 8 + r);
        }
    }
};
static constexpr Orders Order;
static inline __m128i pairOf(long long white, long long black) { return _mm_set_epi64x(black, white); }
static inline __m128i swapped(__m128i x) { return _mm_shuffle_epi32(x, 0x4E); } // the other side first
static inline __m128i or3(__m128i a, __m128i b, __m128i c) { return _mm_ternarylogic_epi64(a, b, c, 0xFE); }
static inline __m128i besidePair(__m128i x) { return _mm_or_si128(_mm_and_si128(_mm_add_epi64(x, x), _mm_set1_epi64x((long long)NotA)), _mm_and_si128(_mm_srli_epi64(x, 1), _mm_set1_epi64x(NotH))); }
static inline __m128i two(const u64& a, const u64& b) { return _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)&a)), (const __m64*)&b)); }
static inline __m512i four(__m128i a, __m128i b, __m128i c, __m128i d) { return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1)), _mm256_inserti128_si256(_mm256_castsi128_si256(c), d, 1), 1); }
// Numbers of places for permutations
alignas(64) static constexpr u64 Places[][8] = {
    {7, 7, 7, 7, 15, 15, 15, 15},
    {6, 6, 6, 6, 14, 14, 14, 14},
    {0, 0, 8, 8, 1, 1, 9, 9},
    {2, 2, 3, 3, 4, 4, 5, 5},
    {8, 9, 0, 2, 4, 6, 11, 10},
    {0, 0, 0, 0, 2, 2, 4, 6},
    {0, 0, 0, 0, 0, 0, 0, 2},
    {1, 1, 1, 1, 3, 3, 5, 7},
    {1, 1, 1, 1, 1, 1, 1, 3},
    {0, 0, 0, 4, 2, 6, 8, 12},
};
static inline __m512i places(int k) { return _mm512_load_si512(Places[k]); }
static inline void allFacts(const State1& S, const Board& P, int stm, Facts& X) {
    const u64(*const L)[4] = Move.lines;
    const __m512i one = _mm512_set1_epi64(1), notA = _mm512_set1_epi64((long long)NotA), notH = _mm512_set1_epi64(NotH);
    const auto lane = [](__m512i x, auto k) { return _mm512_extracti64x2_epi64(x, decltype(k)::value); };
    constexpr std::integral_constant<int, 1> l1;
    constexpr std::integral_constant<int, 2> l2;
    constexpr std::integral_constant<int, 3> l3;
    // the pieces
    const __m512i m0 = _mm512_load_si512(P.men[0]), m1 = _mm512_load_si512(P.men[1]), lo = _mm512_unpacklo_epi64(m0, m1), hi = _mm512_unpackhi_epi64(m0, m1);
    const __m128i pawns = _mm512_castsi512_si128(lo), bishops = lane(lo, l1), queens = lane(lo, l2), knights = _mm512_castsi512_si128(hi), rooks = lane(hi, l1), kings = lane(hi, l2);
    const __m512i some = _mm512_or_si512(lo, hi);
    const __m128i own = or3(_mm512_castsi512_si128(some), lane(some, l1), lane(some, l2)), enemy = swapped(own);
    const __m512i occ = _mm512_broadcastq_epi64(_mm_or_si128(own, enemy));
    // lines
    const auto both = [](__m256i a, __m256i b) { return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1); };
    const auto linesOf = [&](int a, int b) { return both(_mm256_load_si256((const __m256i*)L[a]), _mm256_load_si256((const __m256i*)L[b])); };
    const auto pairsOf = [](__m512i x) { return _mm512_or_si512(x, _mm512_shuffle_epi32(x, _MM_PERM_ENUM(0x4E))); };
    const __m512i squares0 = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(S.sq + 8))), squares1 = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(S.sq + 24)));
    const int k0 = S.sq[15], k1 = S.sq[31];
    const __m512i kk = _mm512_permutex2var_epi64(squares0, places(0), squares1), qq = _mm512_permutex2var_epi64(squares0, places(1), squares1);
    __m512i ofQueens = pairsOf(along(linesOf(S.sq[14], S.sq[30]), qq, occ));
    ofQueens = _mm512_or_si512(ofQueens, _mm512_permutex_epi64(ofQueens, 0x4E)); // in all places of a side
    const __m512i ofKings = linesOf(k0, k1), near = along(ofKings, kk, occ), first = _mm512_and_si512(near, occ), rest = _mm512_andnot_si512(first, occ);
    const __m512i fromKings = pairsOf(near); // bishop, bishop, rook, rook for white and the same for black
    const __m128i diagonal = swapped(_mm_or_si128(bishops, queens)), straight = swapped(_mm_or_si128(rooks, queens));
    const __m512i far = _mm512_permutex2var_epi64(_mm512_castsi128_si512(diagonal), places(2), _mm512_castsi128_si512(straight));
    const __m512i next = _mm512_ternarylogic_epi64(along(ofKings, kk, rest), rest, far, 0x80), up = _mm512_sllv_epi64(_mm512_set1_epi64(-1), kk);
    const __mmask8 above = _mm512_test_epi64_mask(next, up), below = _mm512_test_epi64_mask(_mm512_andnot_si512(up, next), next);
    __m512i block = _mm512_mask_or_epi64(_mm512_maskz_and_epi64(above, first, up), below, _mm512_maskz_and_epi64(above, first, up), _mm512_andnot_si512(up, first));
    block = pairsOf(block), block = _mm512_or_si512(block, _mm512_permutex_epi64(block, 0x4E));
    const __m128i blockers = _mm_unpacklo_epi64(_mm512_castsi512_si128(block), lane(block, l2));
    // what every piece attacks
    const __m512i pawnsAt0 = _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)S.sq))), pawnsAt1 = _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(S.sq + 16))));
    const __m512i pawnsTo0 = _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(pawnsAt0, notA), 7), _mm512_slli_epi64(_mm512_and_si512(pawnsAt0, notH), 9));
    const __m512i pawnsTo1 = _mm512_or_si512(_mm512_srli_epi64(_mm512_and_si512(pawnsAt1, notA), 9), _mm512_srli_epi64(_mm512_and_si512(pawnsAt1, notH), 7));
    const auto officers = [&](const u8* q, __m512i squares) __attribute__((always_inline)) {
        const auto cat = [](const u64* a, const u64* b) { return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i*)a)), _mm_load_si128((const __m128i*)b), 1); };
        const __m512i line = both(cat(L[q[10]], L[q[11]]), cat(L[q[12]] + 2, L[q[13]] + 2));
        const __m512i a = pairsOf(along(line, _mm512_permutexvar_epi64(places(3), squares), occ));
        const __m512i steps = _mm512_inserti64x2(_mm512_castsi128_si512(two(Move.knight[q[8]], Move.knight[q[9]])), _mm_loadl_epi64((const __m128i*)&Move.king[q[15]]), 1);
        return _mm512_permutex2var_epi64(a, places(4), steps); // no queen yet
    };
    const __m512i to0 = _mm512_mask_permutexvar_epi64(officers(S.sq, squares0), 0x40, _mm512_setzero_si512(), ofQueens), to1 = _mm512_mask_permutexvar_epi64(officers(S.sq + 16, squares1), 0x40, _mm512_set1_epi64(4), ofQueens);
    _mm512_store_si512(X.to, pawnsTo0), _mm512_store_si512(X.to + 8, to0), _mm512_store_si512(X.to + 16, pawnsTo1), _mm512_store_si512(X.to + 24, to1);
    // what the kinds of pieces of both sides attack, and what is attacked at least twice
    const __m128i left = _mm_rolv_epi64(_mm_and_si128(pawns, _mm_set1_epi64x((long long)NotA)), pairOf(7, 55)), right = _mm_rolv_epi64(_mm_and_si128(pawns, _mm_set1_epi64x(NotH)), pairOf(9, 57)); // black: 9 and 7 to the right
    const __m128i bP = _mm_or_si128(left, right);
    const __m512i even = _mm512_unpacklo_epi64(to0, to1), uneven = _mm512_unpackhi_epi64(to0, to1), any = _mm512_or_si512(even, uneven), two1 = _mm512_and_si512(even, uneven);
    const __m512i turned = _mm512_shuffle_i64x2(any, any, 0xB1), any2 = _mm512_or_si512(any, turned), two2 = _mm512_ternarylogic_epi64(_mm512_or_si512(two1, _mm512_shuffle_i64x2(two1, two1, 0xB1)), any, turned, 0xF8);
    const __m128i a0 = _mm512_castsi512_si128(any2), a1 = lane(any2, l2), any3 = _mm_or_si128(a0, a1), two3 = _mm_ternarylogic_epi64(_mm_or_si128(_mm512_castsi512_si128(two2), lane(two2, l2)), a0, a1, 0xF8);
    const __m128i held = _mm_or_si128(any3, bP), hit = swapped(held), twice = _mm_ternarylogic_epi64(_mm_ternarylogic_epi64(two3, left, right, 0xF8), any3, bP, 0xF8);
    const __m128i minor = _mm512_castsi512_si128(any2), bR = lane(any, l2), bQ = lane(even, l3), bK = lane(uneven, l3);
    // the squares by the cheapest piece that attacks them, and those that something at least as cheap attacks
    const __m128i dM = _mm_or_si128(bP, minor), dR = _mm_or_si128(dM, bR), dQ = _mm_or_si128(dR, bQ);
    const __m128i oM = _mm_andnot_si128(bP, minor), oR = _mm_andnot_si128(dM, bR), oQ = _mm_andnot_si128(dR, bQ), oK = _mm_andnot_si128(dQ, bK);
    const __m128i eM = swapped(oM), eR = swapped(oR), eQ = swapped(oQ), eK = swapped(oK);
    // a defended piece that costs the other side more than it can win back
    const __m128i badP = or3(_mm_and_si128(eM, bP), _mm_and_si128(eR, dM), _mm_and_si128(eQ, dR)), badM = _mm_or_si128(_mm_and_si128(eR, bP), _mm_and_si128(eQ, dR));
    const __m128i bad = _mm_or_si128(or3(_mm_and_si128(eK, dQ), _mm_and_si128(pawns, badP), _mm_ternarylogic_epi64(badM, knights, bishops, 0xE0)), _mm_ternarylogic_epi64(rooks, eQ, dM, 0x80));
    // pawns
    __m128i x = swapped(pawns), y = pawns;
    x = _mm_or_si128(x, besidePair(x));
    const auto fill = [&](long long d) { x = or3(x, _mm_srlv_epi64(x, pairOf(d, 64)), _mm_sllv_epi64(x, pairOf(64, d))), y = or3(y, _mm_srli_epi64(y, int(d)), _mm_slli_epi64(y, int(d))); };
    fill(8), fill(16), fill(32);
    const __m128i free = _mm_andnot_si128(_mm_or_si128(_mm_srlv_epi64(x, pairOf(8, 64)), _mm_sllv_epi64(x, pairOf(64, 8))), pawns);
    // what is worth attacking, and the squares to go to, per kind of piece
    const __m128i bare = _mm_andnot_si128(hit, enemy), nearly = _mm_or_si128(bare, swapped(kings)), more = _mm_or_si128(nearly, swapped(queens)), big = _mm_or_si128(more, swapped(rooks));
    const __m128i byPawn = swapped(bP), moves = _mm_ternarylogic_epi64(own, byPawn, byPawn, 0x03), calm = _mm_andnot_si128(own, _mm_ternarylogic_epi64(hit, twice, twice, 0xCF)), kingMoves = _mm_ternarylogic_epi64(own, hit, hit, 0x03);
    const __m128i r1 = _mm_andnot_si128(byPawn, calm), r3 = _mm_andnot_si128(swapped(minor), r1), r4 = _mm_andnot_si128(swapped(bR), r3), r5 = _mm_andnot_si128(swapped(bQ), r4);
    const __m128i marked = _mm_or_si128(or3(blockers, swapped(blockers), free), _mm_andnot_si128(bad, hit));
    const __m512i aims = four(big, more, nearly, bare), calms = four(r1, r3, r4, r5), goings = _mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(moves), kingMoves, 1));
    const __m128i aimP = _mm_or_si128(bare, _mm_andnot_si128(swapped(pawns), enemy));
    const auto side = [&](int c, __m512i to, __m512i toP, __m512i squares, __m512i pawnsAt, __m512i sort, __m512i goSort) __attribute__((always_inline)) {
        const auto every = [&](__m128i x) __attribute__((always_inline)) { return _mm512_broadcastq_epi64(c ? _mm_unpackhi_epi64(x, x) : x); };
        const __m512i mark = every(marked), three = _mm512_set1_epi64(3);
        const u32 goodP = _mm512_test_epi64_mask(toP, every(aimP)), good = _mm512_test_epi64_mask(to, _mm512_permutexvar_epi64(sort, aims));
        const __m512i goes = _mm512_popcnt_epi64(_mm512_and_si512(to, _mm512_permutexvar_epi64(goSort, goings))), safe = _mm512_min_epu64(_mm512_popcnt_epi64(_mm512_and_si512(to, _mm512_permutexvar_epi64(sort, calms))), _mm512_set1_epi64(15));
        const u32 on = good | _mm512_test_epi64_mask(_mm512_sllv_epi64(one, squares), mark) | _mm512_cmple_epi64_mask(goes, three) | _mm512_cmple_epi64_mask(safe, one), onP = goodP | _mm512_test_epi64_mask(pawnsAt, mark);
        _mm_storel_epi64((__m128i*)(X.goes + 16 * c + 8), _mm512_cvtepi64_epi8(goes)), _mm_storel_epi64((__m128i*)(X.safe + 16 * c + 8), _mm512_cvtepi64_epi8(safe));
        _mm_storel_epi64((__m128i*)(X.goes + 16 * c), _mm512_cvtepi64_epi8(_mm512_popcnt_epi64(_mm512_and_si512(toP, every(moves))))), _mm_storel_epi64((__m128i*)(X.safe + 16 * c), _mm512_cvtepi64_epi8(_mm512_popcnt_epi64(_mm512_and_si512(toP, every(calm)))));
        X.worth |= (goodP | good << 8) << 16 * c, X.some |= (onP | on << 8) << 16 * c;
    };
    X.worth = 0, X.some = 0x80008000; // the kings always
    side(0, to0, pawnsTo0, squares0, pawnsAt0, places(5), places(6));
    side(1, to1, pawnsTo1, squares1, pawnsAt1, places(7), places(8));
    X.some &= alive(S);
    // the kings: how many pieces attack squares next to them, how many of these are weak, and which safe checks there are
    const __m128i ring = two(Move.king[k0], Move.king[k1]), weak = _mm_popcnt_epi64(_mm_ternarylogic_epi64(ring, hit, twice, 0x40));
    const __m512i ring0 = _mm512_broadcastq_epi64(ring), ring1 = _mm512_broadcastq_epi64(_mm_unpackhi_epi64(ring, ring));
    const int hits0 = __builtin_popcount(_mm512_test_epi64_mask(to1, ring0) | u32(_mm512_test_epi64_mask(pawnsTo1, ring0)) << 8), hits1 = __builtin_popcount(_mm512_test_epi64_mask(to0, ring1) | u32(_mm512_test_epi64_mask(pawnsTo0, ring1)) << 8);
    X.king[0] = std::min(5, hits0) * 9 + _mm_cvtsi128_si32(weak), X.king[1] = std::min(5, hits1) * 9 + _mm_extract_epi32(weak, 2);
    const __m128i open = _mm_andnot_si128(enemy, _mm_or_si128(_mm_ternarylogic_epi64(held, held, held, 0x0F), _mm_ternarylogic_epi64(swapped(twice), twice, ring, 0x20)));
    const __m512i byAll = _mm512_shuffle_epi32(_mm512_mask_mov_epi64(any, 0xC0, even), _MM_PERM_ENUM(0x4E)); // knights, bishops, rooks and queens of the other side
    __m512i from = _mm512_permutex2var_epi64(fromKings, places(9), _mm512_or_si512(fromKings, _mm512_permutex_epi64(fromKings, 0x4E)));
    from = _mm512_inserti64x2(from, two(Move.knight[k0], Move.knight[k1]), 0);
    const u32 checks = _mm512_test_epi64_mask(_mm512_and_si512(from, _mm512_broadcast_i64x2(open)), byAll);
    X.check[0] = int(_pext_u32(checks, 0x55)), X.check[1] = int(_pext_u32(checks, 0xAA));
    // numbers per square
    const __m512i z = four(or3(bP, oR, oK), _mm_or_si128(oM, oR), _mm_or_si128(oQ, oK), twice), z2 = four(besidePair(y), free, blockers, own), z3 = _mm512_castsi128_si512(held), bits = _mm512_set1_epi64(0x8040201008040201);
#pragma GCC unroll 2
    for (int c = 0; c < 2; c++) {
        _mm512_store_si512(X.cheap[c], _mm512_gf2p8affine_epi64_epi8(bits, _mm512_permutexvar_epi8(_mm512_load_si512(Order.cheap[c]), z), 0));
        _mm512_store_si512(X.info[c], _mm512_gf2p8affine_epi64_epi8(bits, _mm512_permutex2var_epi8(z2, _mm512_load_si512(Order.info[c]), z3), 0));
    }
    _mm_store_si128((__m128i*)X.free, free), _mm_store_si128((__m128i*)X.moves, moves), _mm_store_si128((__m128i*)X.calm, calm), _mm_store_si128((__m128i*)X.hit, hit);
    X.occ = u64(_mm_cvtsi128_si64(_mm512_castsi512_si128(occ)));
}
#elif !ZMM
// The same for AVX2: findFacts() and numbers() for both sides at once, for positions without odd pieces. "Pairs" are two sets of squares, for white and
// for black. What a set says about the squares of all pieces is looked up in one step, so that nothing has to be written down per square
static inline __m128i pairOf(long long white, long long black) { return _mm_set_epi64x(black, white); }
static inline __m128i swapped(__m128i x) { return _mm_shuffle_epi32(x, 0x4E); } // the other side first
static inline __m128i or2(__m128i a, __m128i b) { return _mm_or_si128(a, b); }
static inline __m128i or3(__m128i a, __m128i b, __m128i c) { return or2(or2(a, b), c); }
static inline __m128i and2(__m128i a, __m128i b) { return _mm_and_si128(a, b); }
static inline __m128i without(__m128i a, __m128i b) { return _mm_andnot_si128(b, a); } // a without b
static inline __m128i besidePair(__m128i x) { return or2(and2(_mm_add_epi64(x, x), _mm_set1_epi64x((long long)NotA)), and2(_mm_srli_epi64(x, 1), _mm_set1_epi64x(NotH))); }
static inline __m256i cat(__m128i a, __m128i b) { return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1); }
static inline int nothing(__m256i x) { return _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, _mm256_setzero_si256()))); } // which of the four numbers are zero
static inline __m256i counts(__m256i x) { // of the bits of four numbers
#ifdef __aarch64__
    const auto two = [](__m128i v) { return vreinterpretq_u8_u64(vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(v))))); };
    return {two(x.a), two(x.b)};
#else
    const __m256i table = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4), four = _mm256_set1_epi8(15);
    return _mm256_sad_epu8(_mm256_add_epi8(_mm256_shuffle_epi8(table, _mm256_and_si256(x, four)), _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(x, 4), four))), _mm256_setzero_si256());
#endif
}
static inline void allFacts(const State1& S, const Board& P, int stm, Facts& X) {
    const u64(*const L)[4] = Move.lines;
    const auto load2 = [](const u64* p) { return _mm_load_si128((const __m128i*)p); };
    const auto lines = [&](int s) { return _mm256_load_si256((const __m256i*)L[s]); };
    const auto pairsOf = [](__m256i x) { return _mm256_or_si256(x, _mm256_unpackhi_epi64(x, x)); };
    const auto low = [](__m256i x) { return _mm256_castsi256_si128(x); };
    const auto high = [](__m256i x) { return _mm256_extracti128_si256(x, 1); };
    const auto lo2 = [](__m128i a, __m128i b) { return _mm_unpacklo_epi64(a, b); };
    const auto hi2 = [](__m128i a, __m128i b) { return _mm_unpackhi_epi64(a, b); };
    const auto white = [](__m128i x) { return _mm256_broadcastq_epi64(x); };
    const auto black = [](__m128i x) { return _mm256_permute4x64_epi64(_mm256_castsi128_si256(x), 0x55); };
    // the pieces
    const u64 *m0 = P.men[0], *m1 = P.men[1];
    const __m128i a0 = load2(m0), a1 = load2(m1), b0 = load2(m0 + 2), b1 = load2(m1 + 2), c0 = load2(m0 + 4), c1 = load2(m1 + 4);
    const __m128i pawns = lo2(a0, a1), knights = hi2(a0, a1), bishops = lo2(b0, b1), rooks = hi2(b0, b1), queens = lo2(c0, c1), kings = hi2(c0, c1);
    const __m128i own = or3(or2(pawns, knights), or2(bishops, rooks), or2(queens, kings)), enemy = swapped(own), all = or2(own, enemy);
    const __m256i occ = _mm256_broadcastq_epi64(all);
    // lines
    const int k0 = S.sq[15], k1 = S.sq[31];
    const __m128i diagonal = swapped(or2(bishops, queens)), straight = swapped(or2(rooks, queens));
    const auto ofKing = [&](int k, __m256i far, __m128i& block) __attribute__((always_inline)) { // what a queen on the square of the king attacks; the only pieces between it and a piece that would attack it
        const __m256i line = lines(k), kk = _mm256_set1_epi64x(k), near = along(line, kk, occ), first = _mm256_and_si256(near, occ), rest = _mm256_andnot_si256(first, occ), zero = _mm256_setzero_si256();
        const __m256i next = _mm256_and_si256(along(line, kk, rest), _mm256_and_si256(rest, far)), up = _mm256_sllv_epi64(_mm256_set1_epi64x(-1), kk);
        const __m256i noneAbove = _mm256_cmpeq_epi64(_mm256_and_si256(next, up), zero), noneBelow = _mm256_cmpeq_epi64(_mm256_andnot_si256(up, next), zero);
        const __m256i b = pairsOf(_mm256_or_si256(_mm256_andnot_si256(noneAbove, _mm256_and_si256(first, up)), _mm256_andnot_si256(noneBelow, _mm256_andnot_si256(up, first))));
        block = or2(low(b), high(b));
        return pairsOf(near);
    };
    __m128i block0, block1;
    const __m256i from0 = ofKing(k0, cat(lo2(diagonal, diagonal), lo2(straight, straight)), block0), from1 = ofKing(k1, cat(hi2(diagonal, diagonal), hi2(straight, straight)), block1);
    const __m128i blockers = lo2(block0, block1);
    // what the officers attack: per side knights and bishops, and then rooks, the queen and the king
    const auto officers = [&](const u8* q, __m256i& nb, __m256i& rqk) __attribute__((always_inline)) {
        const auto at = [](int a, int b) { return _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(a * 0x101 | b * 0x1010000)); };
        const auto two = [&](int k, int a, int b) { return _mm256_inserti128_si256(_mm256_castsi128_si256(load2(L[a] + k)), load2(L[b] + k), 1); };
        const __m256i b = pairsOf(along(two(0, q[10], q[11]), at(q[10], q[11]), occ)), r = pairsOf(along(two(2, q[12], q[13]), at(q[12], q[13]), occ));
        const __m256i v = pairsOf(along(lines(q[14]), _mm256_set1_epi64x(q[14]), occ));
        const auto one = [](const u64& x) { return _mm_loadl_epi64((const __m128i*)&x); };
        nb = cat(lo2(one(Move.knight[q[8]]), one(Move.knight[q[9]])), lo2(low(b), high(b)));
        rqk = cat(lo2(low(r), high(r)), lo2(or2(low(v), high(v)), one(Move.king[q[15]])));
    };
    __m256i nb0, rqk0, nb1, rqk1;
    officers(S.sq, nb0, rqk0), officers(S.sq + 16, nb1, rqk1);
    pawnsTo(S.sq, 0, X.to), pawnsTo(S.sq + 16, 1, X.to + 16);
    const auto put = [&](int i, __m256i x) { _mm256_store_si256((__m256i*)(X.to + i), x); };
    put(8, nb0), put(12, rqk0), put(24, nb1), put(28, rqk1);
    // what the kinds of pieces of both sides attack, and what is attacked at least twice
    const __m128i notA = _mm_set1_epi64x((long long)NotA), notH = _mm_set1_epi64x(NotH), pawnA = and2(pawns, notA), pawnH = and2(pawns, notH);
    const auto leftOf = [](__m128i x) { return or2(_mm_sllv_epi64(x, pairOf(7, 64)), _mm_srlv_epi64(x, pairOf(64, 9))); };
    const auto rightOf = [](__m128i x) { return or2(_mm_sllv_epi64(x, pairOf(9, 64)), _mm_srlv_epi64(x, pairOf(64, 7))); };
    const __m128i left = leftOf(pawnA), right = rightOf(pawnH), bP = or2(left, right);
    const __m256i e = _mm256_unpacklo_epi64(nb0, nb1), o = _mm256_unpackhi_epi64(nb0, nb1), e2 = _mm256_unpacklo_epi64(rqk0, rqk1), o2 = _mm256_unpackhi_epi64(rqk0, rqk1);
    const __m256i minors = _mm256_or_si256(e, o), minors2 = _mm256_and_si256(e, o);
    const __m128i bN = low(minors), bB = high(minors), minor = or2(bN, bB), minorTwice = or3(low(minors2), high(minors2), and2(bN, bB));
    const __m128i bR = or2(low(e2), low(o2)), rookTwice = and2(low(e2), low(o2)), bQ = high(e2), bK = high(o2);
    const __m128i heavy = or2(bR, bQ), light = or2(minor, bP), dR = or2(light, bR), dQ = or2(light, heavy), held = or2(dQ, bK), hit = swapped(held);
    __m128i twice = or3(minorTwice, rookTwice, and2(left, right));
    twice = or2(twice, or3(and2(minor, bP), and2(light, bR), or2(and2(dR, bQ), and2(dQ, bK))));
    // the squares by the cheapest piece that attacks them, and those that something at least as cheap attacks
    const __m128i oM = without(minor, bP), oR = without(bR, light), oQ = without(bQ, dR), oK = without(bK, dQ), eM = swapped(oM), eR = swapped(oR), eQ = swapped(oQ), eK = swapped(oK);
    // a defended piece that costs the other side more than it can win back
    const __m128i badP = or3(and2(eM, bP), and2(eR, light), and2(eQ, dR)), badM = or2(and2(eR, bP), and2(eQ, dR));
    const __m128i bad = or3(or2(and2(eK, dQ), and2(pawns, badP)), and2(badM, or2(knights, bishops)), and2(rooks, and2(eQ, light)));
    // pawns
    __m128i x = swapped(pawns), y = pawns;
    x = or2(x, besidePair(x));
    const auto back = [](__m128i x, int d) { return or2(_mm_srlv_epi64(x, pairOf(d, 64)), _mm_sllv_epi64(x, pairOf(64, d))); };
#pragma GCC unroll 3
    for (int d = 8; d < 64; d *= 2) x = or2(x, back(x, d)), y = or3(y, _mm_srli_epi64(y, d), _mm_slli_epi64(y, d));
    const __m128i free = without(pawns, back(x, 8));
    // what is worth attacking, and the squares to go to, per kind of piece
    const __m128i bare = without(enemy, hit), nearly = or2(bare, swapped(kings)), more = or2(nearly, swapped(queens)), big = or2(more, swapped(rooks));
    const __m128i taken = or2(own, swapped(bP)), calmNot = or2(own, without(hit, twice)); // the squares a piece can't go to, and those that are not safe
    const __m128i ones = _mm_set1_epi64x(-1), moves = without(ones, taken), calm = without(ones, calmNot), kingMoves = without(ones, or2(own, hit));
    const __m128i r1 = without(calm, swapped(bP)), r3 = without(r1, swapped(minor)), r4 = without(r3, swapped(bR)), r5 = without(r4, swapped(bQ));
    const __m128i marked = or3(blockers, swapped(blockers), or2(free, without(hit, bad))), aimP = or2(bare, without(enemy, swapped(pawns)));
    const auto four0 = [&](__m128i a, __m128i b, __m128i c) { return cat(lo2(a, a), lo2(b, c)); };
    const auto four1 = [&](__m128i a, __m128i b, __m128i c) { return cat(hi2(a, a), hi2(b, c)); };
    const auto both = [](__m256i a, __m256i b) { return _mm256_and_si256(a, b); };
    const u32 useless = u32(nothing(both(nb0, white(big))) | nothing(both(rqk0, four0(more, nearly, bare))) << 4) << 8 | u32(nothing(both(nb1, black(big))) | nothing(both(rqk1, four1(more, nearly, bare))) << 4) << 24;
    const auto together = [](__m256i a, __m256i b, __m256i c, __m256i d) { return _mm256_or_si256(_mm256_or_si256(a, _mm256_slli_epi64(b, 8)), _mm256_or_si256(_mm256_slli_epi64(c, 16), _mm256_slli_epi64(d, 24))); };
    __m256i goes = together(counts(both(nb0, white(moves))), counts(both(rqk0, four0(moves, moves, kingMoves))), counts(both(nb1, black(moves))), counts(both(rqk1, four1(moves, moves, kingMoves))));
    __m256i safe = together(counts(both(nb0, white(r1))), counts(both(rqk0, four0(r3, r4, r5))), counts(both(nb1, black(r1))), counts(both(rqk1, four1(r3, r4, r5))));
    // from piece 1 of the four kinds, piece 2 of ... to the slots 8 to 15 and 24 to 31
    __m256i g = _mm256_permutevar8x32_epi32(_mm256_or_si256(goes, _mm256_slli_epi64(safe, 32)), _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
    g = _mm256_shuffle_epi8(g, _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    // The pieces by slot: is their square in a set? Byte rank of the set, bit file
    const __m256i sq = _mm256_and_si256(_mm256_load_si256((const __m256i*)S.sq), _mm256_set1_epi8(63)), rank = _mm256_and_si256(_mm256_srli_epi16(sq, 3), _mm256_set1_epi8(7));
    const __m256i bit = _mm256_shuffle_epi8(_mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128), _mm256_and_si256(sq, _mm256_set1_epi8(7)));
    const __m256i front = _mm256_add_epi8(rank, _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    const auto inAt = [&](__m128i set, __m256i at) __attribute__((always_inline)) { return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_castsi128_si256(set), 0x50), at), bit), bit); };
    const auto in = [&](__m128i set, int weight) __attribute__((always_inline)) { return _mm256_and_si256(inAt(set, rank), _mm256_set1_epi8(char(weight))); };
    const auto ahead = [&](__m128i set, int weight) __attribute__((always_inline)) { return _mm256_and_si256(inAt(set, front), _mm256_set1_epi8(char(weight))); };
    const auto sum4 = [](__m256i a, __m256i b, __m256i c, __m256i d) __attribute__((always_inline)) { return _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d)); };
    // pawns can go to the left or to the right: the squares from which that takes them to one of a set
    const auto fromLeft = [&](__m128i to) { return and2(or2(_mm_srlv_epi64(to, pairOf(7, 64)), _mm_sllv_epi64(to, pairOf(64, 9))), notA); };
    const auto fromRight = [&](__m128i to) { return and2(or2(_mm_srlv_epi64(to, pairOf(9, 64)), _mm_sllv_epi64(to, pairOf(64, 7))), notH); };
    const __m256i pawnGoes = _mm256_add_epi8(in(fromLeft(moves), 1), in(fromRight(moves), 1)), pawnSafe = _mm256_add_epi8(in(fromLeft(calm), 1), in(fromRight(calm), 1));
    const auto slots = [](__m256i pawn, __m128i officer) __attribute__((always_inline)) { return _mm256_blend_epi32(pawn, _mm256_permute4x64_epi64(_mm256_castsi128_si256(officer), 0x50), 0xCC); };
    goes = slots(pawnGoes, low(g)), safe = slots(pawnSafe, _mm_min_epu8(high(g), _mm_set1_epi8(15)));
    const u32 onlyPawns = 0x00FF00FF, alive_ = alive(S);
    const u32 worth = (~useless & ~onlyPawns) | (u32(_mm256_movemask_epi8(in(or2(fromLeft(aimP), fromRight(aimP)), -1))) & onlyPawns);
    const u32 stuck = u32(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(4), goes), _mm256_cmpgt_epi8(_mm256_set1_epi8(2), safe)))) & ~onlyPawns;
    X.worth = worth, X.some = (worth | stuck | u32(_mm256_movemask_epi8(in(marked, -1))) | 0x80008000) & alive_; // the kings always
    // the kings: how many pieces attack squares next to them, how many of these are weak, and which safe checks there are
    const __m128i ring = pairOf((long long)Move.king[k0], (long long)Move.king[k1]), weak = without(and2(ring, hit), twice);
    const __m128i ringPawns = swapped(and2(pawns, or2(fromLeft(swapped(ring)), fromRight(swapped(ring))))); // pawns of the other side that attack the ring
    const auto hits = [&](__m256i a, __m256i b, __m256i r) { return 8 - __builtin_popcount(nothing(both(a, r)) | nothing(both(b, r)) << 4); };
    const int hits0 = hits(nb1, rqk1, white(ring)) + __builtin_popcountll(_mm_cvtsi128_si64(ringPawns)), hits1 = hits(nb0, rqk0, black(ring)) + __builtin_popcountll(_mm_extract_epi64(ringPawns, 1));
    X.king[0] = std::min(5, hits0) * 9 + __builtin_popcountll(_mm_cvtsi128_si64(weak)), X.king[1] = std::min(5, hits1) * 9 + __builtin_popcountll(_mm_extract_epi64(weak, 1));
    const __m128i open = without(ones, or2(enemy, without(held, without(and2(swapped(twice), ring), twice))));
    const __m256i open2 = cat(open, open), d = _mm256_unpacklo_epi64(from0, from1); // bishop and rook from the squares of the kings
    const __m256i c1a = both(both(open2, cat(pairOf((long long)Move.knight[k0], (long long)Move.knight[k1]), low(d))), cat(swapped(bN), swapped(bB))), c1b = both(both(open2, cat(high(d), or2(low(d), high(d)))), cat(swapped(bR), swapped(bQ)));
    const int no = nothing(c1a) | nothing(c1b) << 4;
    X.check[0] = (~no & 1) | (~no >> 1 & 2) | (~no >> 2 & 4) | (~no >> 3 & 8), X.check[1] = (~no >> 1 & 1) | (~no >> 2 & 2) | (~no >> 3 & 4) | (~no >> 4 & 8);
    _mm_store_si128((__m128i*)X.free, free), _mm_store_si128((__m128i*)X.hit, hit), X.occ = u64(_mm_cvtsi128_si64(all));
    // the rows of the tables, see numbersOf()
    const __m256i cheap = _mm256_or_si256(sum4(in(or3(bP, oR, oK), 1), in(or2(oM, oR), 2), in(or2(oQ, oK), 4), in(swapped(or3(bP, oR, oK)), 8)), sum4(in(swapped(or2(oM, oR)), 16), in(swapped(or2(oQ, oK)), 32), in(twice, 64), in(swapped(twice), 128)));
    const __m256i pins = _mm256_or_si256(in(blockers, 2), in(swapped(blockers), 1)), here = _mm256_or_si256(in(besidePair(y), 1), in(free, 2)), there = sum4(ahead(own, 1), ahead(enemy, 2), ahead(hit, 4), ahead(held, 8));
    const auto look = [](const u8* table, __m256i at) { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)table)), at); };
    const __m256i place = _mm256_add_epi8(look(Pick.here8, here), look(Pick.ahead8, there)), come = _mm256_xor_si256(rank, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7));
    X.passed = u32(_mm256_movemask_epi8(_mm256_slli_epi16(here, 6)));
    const __m256i pawnSlots = _mm256_setr_epi16(-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
#pragma GCC unroll 2
    for (int v = 0; v < 2; v++) {
        const auto wide = [&](__m256i b) __attribute__((always_inline)) { return _mm256_cvtepu8_epi16(v ? high(b) : low(b)); };
        const auto get = [&](const i16* p) __attribute__((always_inline)) { return load(p + 16 * v); };
        const __m256i p = wide(pins);
        store(X.one + 16 * v, add16(get(SlotRow.one[stm]), wide(cheap)));
        store(X.two + 16 * v, add16(add16(get(SlotRow.two[stm]), mullo16(p, get(SlotRow.pinsTwo))), add16(_mm256_slli_epi16(wide(goes), 4), wide(safe))));
        const __m256i pawn = add16(mullo16(wide(come), all16(36 * Most)), mullo16(wide(place), all16(Most)));
        store(X.three + 16 * v, add16(add16(get(SlotRow.three[stm]), mullo16(p, get(SlotRow.pinsThree))), _mm256_and_si256(pawn, pawnSlots)));
    }
    for (int c = 0; c < 2; c++) X.two[15 + 16 * c] = i16(X.two[15 + 16 * c] + X.check[c] * 2 * Room[5]), X.three[15 + 16 * c] = i16(X.three[15 + 16 * c] + X.king[c] * Most);
}
#endif
static inline void numbersOf(const State1& S, int stm, Facts& X, int i) { // of one piece
    const int c = i >> 4, t = S.kind[i], s = S.sq[i], who = t * 2 + (c != stm), info = X.info[c][s], pins = ((info & 4) >> 1) | ((info & 8) >> 3);
    const int goes = t ? X.goes[i] : __builtin_popcountll(X.to[i] & X.moves[c]), safe = t ? X.safe[i] : __builtin_popcountll(X.to[i] & X.calm[c]);
    int two = First.two[who] + goes * 16 + safe, three = First.three[who];
    if (t == 0) two += pins * Room[0], three += ((c ? 7 - (s >> 3) : s >> 3) * 36 + Pick.here[info & 3] + Pick.ahead[X.info[c][c ? s - 8 : s + 8] >> 4]) * Most;
    else if (t == 5) two += (X.check[c] * 2 + pins) * Room[5], three += X.king[c] * Most;
    else three += pins * Most;
    X.one[i] = i16(who * Codes + X.cheap[c][s]), X.two[i] = i16(two), X.three[i] = i16(three);
}
static inline void factsOf(const State1& S, const Board& P, int stm, Facts& X) {
#if WIDE_FACTS || !ZMM
    if (__builtin_expect(!S.odd, 1)) return allFacts(S, P, stm, X);
#endif
    findFacts(S, P, stm, X);
}
static inline int attacked(const Facts& X, const Board& P, int i) { return Pick.most[bitsOf(X.to[i], P.men[(i >> 4) ^ 1]) & 63] + (X.worth >> i & 1) * 6; }
static inline void numbers(const State1& S, int stm, Facts& X) { // of all pieces with facts
#if !ZMM
    if (__builtin_expect(!S.odd, 1)) return; // allFacts() has done that
#endif
#if WIDE_FACTS
    if (__builtin_expect(!S.odd, 1)) {
        const __m256i sq = _mm256_and_si256(_mm256_load_si256((const __m256i*)S.sq), _mm256_set1_epi8(63)), second = _mm256_inserti128_si256(_mm256_setzero_si256(), _mm_set1_epi8(64), 1);
        const auto look = [&](const u8 (*x)[64], __m256i at) __attribute__((always_inline)) { return _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_load_si512(x[0]), _mm512_castsi256_si512(at), _mm512_load_si512(x[1]))); };
        const auto wide = [](__m256i x) __attribute__((always_inline)) { return _mm512_cvtepu8_epi16(x); };
        const auto get = [](const i16* x) __attribute__((always_inline)) { return _mm512_load_si512(x); };
        const __m256i at = _mm256_or_si256(sq, second), cheap = look(X.cheap, at), info = look(X.info, at);
        // bits 2 and 3 of info to bits 1 and 0
        const __m512i pins = wide(_mm256_gf2p8affine_epi64_epi8(info, _mm256_set1_epi64x(0x0804000000000000), 0));
        X.passed = u32(_mm256_movemask_epi8(_mm256_slli_epi16(info, 6)));
        const __m512i goes = wide(_mm256_load_si256((const __m256i*)X.goes)), safe = wide(_mm256_load_si256((const __m256i*)X.safe));
        _mm512_store_si512(X.one, _mm512_add_epi16(get(SlotRow.one[stm]), wide(cheap)));
        _mm512_store_si512(X.two, _mm512_add_epi16(_mm512_add_epi16(get(SlotRow.two[stm]), _mm512_mullo_epi16(pins, get(SlotRow.pinsTwo))), _mm512_add_epi16(_mm512_slli_epi16(goes, 4), safe)));
        // pawns: the square in front, how far it has come
        const __m256i ahead = _mm256_inserti128_si256(_mm256_set1_epi8(8), _mm_set1_epi8(-8), 1), front = look(X.info, _mm256_add_epi8(at, ahead)), four = _mm256_set1_epi8(15);
        const __m256i here = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)Pick.here8)), _mm256_and_si256(info, _mm256_set1_epi8(3)));
        const __m256i there = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)Pick.ahead8)), _mm256_and_si256(_mm256_srli_epi16(front, 4), four));
        const __m256i rank = _mm256_and_si256(_mm256_srli_epi16(_mm256_xor_si256(sq, _mm256_inserti128_si256(_mm256_setzero_si256(), _mm_set1_epi8(56), 1)), 3), _mm256_set1_epi8(7));
        const __m512i place = _mm512_add_epi16(_mm512_mullo_epi16(wide(rank), _mm512_set1_epi16(36 * Most)), _mm512_mullo_epi16(wide(_mm256_add_epi8(here, there)), _mm512_set1_epi16(Most)));
        const __m512i three = _mm512_add_epi16(get(SlotRow.three[stm]), _mm512_mullo_epi16(pins, get(SlotRow.pinsThree)));
        _mm512_store_si512(X.three, _mm512_mask_add_epi16(three, 0x00FF00FF, three, place));
        for (int c = 0; c < 2; c++) X.two[15 + 16 * c] = i16(X.two[15 + 16 * c] + X.check[c] * 2 * Room[5]), X.three[15 + 16 * c] = i16(X.three[15 + 16 * c] + X.king[c] * Most);
        return;
    }
#endif
    int i;
    FORB(i, X.some) numbersOf(S, stm, X, i);
}
static inline const i16* raceOf(const Weights& N, const State1& S, const Facts& X, int stm, int i) { // of a passed pawn
    const int c = i >> 4, s = S.sq[i], f = c ? s - 8 : s + 8;
    const u64 way = Ray.v[s][c ? 4 : 0];
    return N.race[(((c != stm) * 6 + Move.apart[S.sq[15 + 16 * c]][f]) * 6 + Move.apart[S.sq[31 - 16 * c]][f]) * 3 + (way & X.occ ? 2 : (way & X.hit[c]) != 0)];
}
// ---- one move
template <int NO> static inline void oneRow(V& x, V& y, const u8* in, const u8* out, const u8* out2, int g, const Steady& C) { // plus in, minus out, minus out2
    const V p = load(in + g * B), q = load(out + g * B), plusMinus = C.plusMinus;
    addRowLessRow(x, y, p, q, plusMinus);
    if (NO > 1) {
        const V z = load(out2 + g * B); // every number of a row is 128 too much
        addRowLessRow(x, y, all8(-128), z, plusMinus);
    }
}
template <int NI, int NO> static inline void changed(V& x, V& y, const u8* in, const u8* out, const u8* in2, const u8* out2, int g, const Steady& C) { // the rows that come and go
    if (NI > 1) oneRow<1>(x, y, in, out, nullptr, g, C), oneRow<1>(x, y, in2, out2, nullptr, g, C);
    else if (NI) oneRow<NO>(x, y, in, out, out2, g, C);
}
struct Task { // what the loops over the pieces need
    const Weights& N;
    const State1& P; // before
    State1& S;       // after
    Looks& L;
};
// New states of pieces that have not moved, without a score
template <int NI, int NO> static inline void pieces(const Task& T, u32 slots) {
    const u8* const pair = T.N.pair[0];
    const Looks& L = T.L;
    const char* const before = (const char*)T.P.f;
    char* const after = (char*)T.S.f;
    const Steady C;
    int i;
    FORB(i, slots) {
        const Way w = wayOf<NI, NO>(L, pair, i);
        const i16* f = (const i16*)(before + i64(i) * GT * 2);
        i16* t = (i16*)(after + i64(i) * GT * 2);
#pragma GCC unroll 8
        for (int g = 0; g < G; g++) {
            V x = load(f + g * Half), y = load(f + W + g * Half);
            changed<NI, NO>(x, y, w.in, w.out, w.in2, w.out2, g, C);
            store(t + g * Half, x), store(t + W + g * Half, y);
        }
    }
}
// Pieces that have moved, or all of a side: the own row and those of all other pieces for it
#if ZMM
static inline void gathered(u16* to, u32 set, V rows) { // the chosen ones of 32 rows, and behind them the row of zeros
#ifdef __AVX512VBMI2__
    store(to, _mm512_mask_compress_epi16(all16(PairRows), set, rows));
#else
    store(to, all16(PairRows));
    const V a = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(rows)), b = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(rows, 1));
    const int n = __builtin_popcount(set & 0xFFFF);
    _mm512_mask_cvtepi32_storeu_epi16(to, __mmask16((1u << n) - 1), _mm512_maskz_compress_epi32(__mmask16(set), a));
    _mm512_mask_cvtepi32_storeu_epi16(to + n, __mmask16((1u << __builtin_popcount(set >> 16)) - 1), _mm512_maskz_compress_epi32(__mmask16(set >> 16), b));
#endif
}
static inline void fresh(const Task& T, u32 which) {
    const Weights& N = T.N;
    State1& S = T.S;
    constexpr int Block = G > 4 ? G / 2 : G; // vectors per factor at a time, as many as there are registers for
    const u32 all = alive(S);
    const u8* const pair = N.pair[0];
    const V plus = all8(1);
#pragma GCC unroll 2
    for (int c = 0; c < 2; c++)
        if (const u32 mine = which & 0xFFFFu << 16 * c) {
            alignas(64) i16 at[32];
            alignas(64) u16 rows[32];
            placesOf(S, c, at);
            const V places = load(at);
            int i;
            FORB(i, mine) {
                const i16* own = N.own[::own(S.kind[i] + 1 + 8 * c, S.sq[i] ^ S.mir[c])];
                const u32 others = all & ~(1u << i);
                gathered(rows, others, add16(places, all16(T.L.v[i])));
                const int n = __builtin_popcount(others);
                const V bias = all16(-128 * ((n + 3) & ~3));
                for (int from = 0; from < G; from += Block) {
                    V x[Block], y[Block];
#pragma GCC unroll 4
                    for (int g = 0; g < Block; g++) x[g] = add16(load(own + (from + g) * Half), bias), y[g] = add16(load(own + W + (from + g) * Half), bias);
                    for (int k = 0; k < n; k += 4) { // four rows with every read, see Inputs
                        u64 four;
                        memcpy(&four, rows + k, 8);
                        const u8 *const a = pair + i64(u16(four)) * GT, *const b = pair + i64(u16(four >> 16)) * GT, *const d = pair + i64(u16(four >> 32)) * GT, *const e = pair + i64(four >> 48) * GT;
#pragma GCC unroll 4
                        for (int g = 0; g < Block; g++) {
                            const V p = load(a + (from + g) * B), q = load(b + (from + g) * B), r = load(d + (from + g) * B), t = load(e + (from + g) * B);
                            x[g] = add16(x[g], add16(maddubs(low8(p, q), plus), maddubs(low8(r, t), plus))), y[g] = add16(y[g], add16(maddubs(high8(p, q), plus), maddubs(high8(r, t), plus)));
                        }
                    }
#pragma GCC unroll 4
                    for (int g = 0; g < Block; g++) store(S.f[i] + (from + g) * Half, x[g]), store(S.f[i] + W + (from + g) * Half, y[g]);
                }
            }
        }
}
#else
static inline void fresh(const Task& T, u32 which) {
    const Weights& N = T.N;
    State1& S = T.S;
    constexpr int Block = G > 4 ? G / 2 : G; // vectors per factor at a time, as many as there are registers for
    const u32 all = alive(S);
    const u8* const none = N.pair[PairRows];
    const V plus = all8(1);
#pragma GCC unroll 2
    for (int c = 0; c < 2; c++)
        if (const u32 mine = which & 0xFFFFu << 16 * c) {
            alignas(64) i16 at[32];
            placesOf(S, c, at);
            int i;
            FORB(i, mine) {
                const i16* own = N.own[::own(S.kind[i] + 1 + 8 * c, S.sq[i] ^ S.mir[c])];
                const u8* const base = N.pair[0] + i64(T.L.v[i]) * GT;
                const u32 others = all & ~(1u << i);
                const V bias = all16(-128 * ((__builtin_popcount(others) + 1) & ~1));
                for (int from = 0; from < G; from += Block) {
                    V x[Block], y[Block];
#pragma GCC unroll 4
                    for (int g = 0; g < Block; g++) x[g] = add16(load(own + (from + g) * Half), bias), y[g] = add16(load(own + W + (from + g) * Half), bias);
                    for (u32 m = others; m;) {
                        const u8* a = base + i64(at[__builtin_ctz(m)]) * GT;
                        m &= m - 1;
                        const u8* b = base + i64(at[_tzcnt_u32(m) & 31]) * GT;
                        b = m ? b : none, m &= m - 1;
#pragma GCC unroll 4
                        for (int g = 0; g < Block; g++) {
                            const V p = load(a + (from + g) * B), q = load(b + (from + g) * B);
                            addRows(x[g], y[g], p, q, plus);
                        }
                    }
#pragma GCC unroll 4
                    for (int g = 0; g < Block; g++) store(S.f[i] + (from + g) * Half, x[g]), store(S.f[i] + W + (from + g) * Half, y[g]);
                }
            }
        }
}
#endif
alignas(64) static constexpr struct PoolSlots { // the slots that belong to a pool, for either side to move: its pools are the first six
    u32 of[2][16];
    constexpr PoolSlots() : of() { for (int stm = 0; stm < 2; stm++) for (int i = 0; i < 32; i++) of[stm][(i >> 4 ^ stm) * 6 + SlotKind[i & 15]] |= 1u << i; }
} PoolSlot;
// a if bit i of the set is there, else b. Without a branch, which could not be predicted, and without a table in memory
static inline const char* either(u32 set, int i, const char* a, const char* b) {
#ifdef __aarch64__
    __asm__("tst %w1, %w2\n\tcsel %0, %3, %0, ne" : "+r"(b) : "r"(set), "r"(1u << i), "r"(a) : "cc");
#else
    __asm__("bt %2, %1\n\tcmovc %3, %0" : "+r"(b) : "r"(set), "r"(i), "r"(a) : "cc");
#endif
    return b;
}
// The inputs of the output layers
#if ZMM
// Only the groups of two or four (see Together) that are not all zero. Zen 5 reads two things from memory per clock, however small they are, so the loop over
// these groups gets four of them with every read: where their weights are, in bytes, and the groups themselves without the gaps
constexpr int PoolGroups = Pack / Together, GroupBytes = Together * L1; // per pool, and the weights of a group in the first layer
struct Inputs {
    alignas(64) i8 x[12 * Pack]; // all of them, at fixed places: if a place were only known late, everything that is read after it would have to wait
    // set by collect()
    alignas(64) i8 group[12 * Pack + 128];
    alignas(64) u16 weights[12 * PoolGroups + 64];
    int n;
};
alignas(64) static constexpr struct GroupStarts {
    u16 v[32];
    constexpr GroupStarts() : v() { for (int k = 0; k < 32; k++) v[k] = u16(k * GroupBytes); }
} GroupStart;
static_assert(12 * PoolGroups * GroupBytes < 65536);
static inline void collect(Inputs& X) {
    V starts = load(GroupStart.v);
    int n = 0;
    for (int k = 0; k < 12 * Pack; k += Together * 32) {
#ifdef __AVX512VBMI2__
        if (Together == 2) {
            const V v = load(X.x + k);
            const __mmask32 on = _mm512_test_epi16_mask(v, v);
            _mm512_storeu_si512(X.weights + n, _mm512_maskz_compress_epi16(on, starts));
            _mm512_storeu_si512(X.group + 2 * n, _mm512_maskz_compress_epi16(on, v)), n += __builtin_popcount(on);
        } else {
            const V a = load(X.x + k), b = load(X.x + k + 64);
            const u32 onA = _mm512_test_epi32_mask(a, a), onB = _mm512_test_epi32_mask(b, b);
            _mm512_storeu_si512(X.weights + n, _mm512_maskz_compress_epi16(onA | onB << 16, starts));
            _mm512_storeu_si512(X.group + 4 * n, _mm512_maskz_compress_epi32(__mmask16(onA), a)), n += __builtin_popcount(onA);
            _mm512_storeu_si512(X.group + 4 * n, _mm512_maskz_compress_epi32(__mmask16(onB), b)), n += __builtin_popcount(onB);
        }
#else
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++) {
            const V a = load(X.x + k + 64 * h), at = _mm512_cvtepu16_epi32(h ? _mm512_extracti64x4_epi64(starts, 1) : _mm512_castsi512_si256(starts));
            const __mmask16 on = _mm512_test_epi32_mask(a, a);
            _mm256_storeu_si256((__m256i*)(X.weights + n), _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(on, at)));
            _mm512_storeu_si512(X.group + 4 * n, _mm512_maskz_compress_epi32(on, a)), n += __builtin_popcount(on);
        }
#endif
        starts = add16(starts, all16(short(32 * GroupBytes)));
    }
    _mm_storeu_si128((__m128i*)(X.group + Together * n), _mm_setzero_si128()), memset(X.weights + n, 0, 16); // the last read may go beyond the end
    X.n = n;
}
#else
constexpr int PoolGroups = Pack / 4;
struct Inputs {
    alignas(64) i8 x[24 * Pack + 64]; // with room for one more group, or for some of them once more (see "again")
};
#endif
static inline int before32(u32 set, int i) { return __builtin_popcount(set & ((1u << i) - 1)); } // how many of the set come before i
static inline void withFacts(const Weights& N, const State1& S, const Board& Q, const Facts& X, u32 set, i16 (*to)[GT]) { // of the pieces of a set
    int i;
    FORB(i, set) {
        const i16 *one = N.one[X.one[i]], *two = N.two[X.two[i]], *three = N.three[X.three[i] + attacked(X, Q, i)], *A = S.A[i >> 4];
        i16* t = ZMM ? to[before32(X.some, i)] : *to++;
#pragma GCC unroll 16
        for (int k = 0; k < GT; k += Half) store(t + k, add16(add16(load(one + k), load(two + k)), add16(load(three + k), load(A + k))));
    }
}
#if ZMM
static __attribute__((noinline)) void withWideFacts(const Weights& N, const State1& S, const Board& Q, const Facts& X, u32 set, i16 (*to)[GT]) { withFacts(N, S, Q, X, set, to); }
static inline void withFacts8(const Weights& N, const State1& S, const Board& Q, const Facts& X, i16 (*to)[GT]) { // the same for all pieces with facts
    i16* t = *to;
    u32 wide = 0; // pieces with numbers that do not fit into bytes, about 2 of 100
    V side[2][2 * G]; // in registers
#pragma GCC unroll 16
    for (int g = 0; g < 4 * G; g++) side[g / (2 * G)][g % (2 * G)] = load(S.A[g / (2 * G)] + g % (2 * G) * Half);
    int i;
    FORB(i, X.some) {
        const i8 *one = N.one8[X.one[i]], *two = N.two8[X.two[i]], *three = N.three8[X.three[i] + attacked(X, Q, i)];
        const __mmask32 black = __mmask32(-(i >> 4));
        const auto ofSide = [&](int g) __attribute__((always_inline)) { return _mm512_mask_blend_epi16(black, side[0][g], side[1][g]); };
        V least = all8(0);
#pragma GCC unroll 8
        for (int g = 0; g < G; g++) {
            const V a = load(one + g * B), b = load(two + g * B), c = load(three + g * B), both = all8(1), single = all16(1);
            least = min8(least, min8(a, min8(b, c)));
            store(t + g * Half, add16(add16(maddubs(both, low8(a, b)), maddubs(single, low8(c, c))), ofSide(g)));
            store(t + W + g * Half, add16(add16(maddubs(both, high8(a, b)), maddubs(single, high8(c, c))), ofSide(G + g)));
        }
        wide |= u32(anyByte(least, all8(char(Weights::TooWide)))) << i, t += GT;
    }
    if (__builtin_expect(wide != 0, 0)) withWideFacts(N, S, Q, X, wide, to);
}
#endif
// New states and the score's inputs. The pieces of a pool follow each other, so that their sum stays in registers: going through memory costs more
// than anything else in this loop. For the same reason what differs between pieces with and without facts is done before, in a loop of its own
template <int NI, int NO> static inline V everyone(const Task& T, const Board& Q, const Facts& X, int stm, u32 fresh, Inputs& inputs) {
    const Weights& N = T.N;
    State1& S = T.S;
    const Steady C;
    int i;
    FORB(i, fresh) noWay(T.L, i); // their states are ready, and taken from S instead of P
    // What is added to the state of a piece with facts for the product: the sum of its side, and the rows of its facts. One after another, which needs
    // less of the first cache than a place for every slot
    alignas(64) i16 extra[32][GT];
#if ZMM
    withFacts8(N, S, Q, X, extra);
#else
    withFacts(N, S, Q, X, X.some, extra);
#endif
    FORB(i, X.passed) {
        const i16* race = raceOf(N, S, X, stm, i);
        i16* to = extra[before32(X.some, i)];
        for (int k = 0; k < GT; k += Half) store(to + k, add16(load(to + k), load(race + k)));
    }
    const u32 all = alive(S);
    alignas(64) u32 pieces[16]; // by pool
    if (__builtin_expect(S.odd != 0, 0)) {
        for (int k = 0; k < 12; k++) pieces[k] = 0;
        FORB(i, all) pieces[(i >> 4 ^ stm) * 6 + S.kind[i]] |= 1u << i;
    } else
#pragma GCC unroll 2
        for (int v = 0; v < 16; v += Half / 2) store(pieces + v, and_(all32(int(all)), load(PoolSlot.of[stm] + v)));
    const u8* const pair = N.pair[0];
    const Looks& L = T.L;
    V sum = all32(0), sum2 = sum;
    const char* const before = (const char*)T.P.f;
    char* const ready = (char*)S.f;
    const u32 some = X.some;
#if !ZMM
    // Here a table of where the state of a piece is taken from, and what is added to it for the product, is faster: there are only 16 registers
    alignas(64) const char *from[32], *with[32];
#pragma GCC unroll 32
    for (int k = 0; k < 32; k++) from[k] = before + k * GT * 2, with[k] = (const char*)S.A[k >> 4];
    FORB(i, fresh) from[i] = ready + i * GT * 2;
    const i16* e = *extra;
    FORB(i, some) with[i] = (const char*)e, e += GT;
#endif
    // k: the pool, side: the sum of all pieces of its side
#if SIGNED
    const u8* const plus = N.plus[(__builtin_popcount(all) - 1) / 4];
#endif
    const auto pool = [&](i64 k, const char* side, auto pawns) __attribute__((always_inline)) {
        V s[G];
#pragma GCC unroll 8
        for (int g = 0; g < G; g++) s[g] = all16(0);
        int i;
        FORB(i, pieces[k]) {
            const Way w = wayOf<NI, NO>(L, pair, i);
            const i64 slot = i64(i) * GT * 2;
#if ZMM
            const i16 *f = (const i16*)(either(fresh, i, ready, before) + slot), *A = (const i16*)either(some, i, (const char*)extra[before32(some, i)], side);
#else
            const i16 *f = (const i16*)from[i], *A = (const i16*)with[i];
#endif
            i16* t = (i16*)(ready + slot);
#pragma GCC unroll 8
            for (int g = 0; g < G; g++) {
                V x = load(f + g * Half), y = load(f + W + g * Half);
                changed<NI, NO>(x, y, w.in, w.out, w.in2, w.out2, g, C);
                if (NI) store(t + g * Half, x), store(t + W + g * Half, y);
                s[g] = add16(s[g], product(x, load(A + g * Half), add16(y, load(A + W + g * Half)), C));
            }
        }
        // the inputs of the output layers, 0 for a pool without a piece. There can be eight pawns
        const auto rd = [&](int g) __attribute__((always_inline)) { return pawns() ? sar16<3>(adds16(s[g], all16(4))) : sar16<2>(adds16(s[g], all16(2))); };
        V v[Pack / B];
#pragma GCC unroll 4
        for (int g = 0; g < G; g += 2) v[g / 2] = max8(packs(rd(g), g + 1 < G ? rd(g + 1) : all16(0)), all8(-127));
#pragma GCC unroll 4
#if SIGNED
        for (int g = 0; g < G; g += 2) sum = add32(sum, madd(maddubs(load(plus + k * Pack + g / 2 * B), v[g / 2]), all16(1)));
#else
        for (int g = 0; g < G; g += 2) std::swap(sum, sum2), sum = dot(sum, all8(-128), v[g / 2]);
#endif
#if TURN
        static_assert(Pack <= 2 * B);
        if (Pack == B) v[0] = _mm512_permutexvar_epi8(load(N.turn[k]), v[0]);
        else {
            const V a = _mm512_permutex2var_epi8(v[0], load(N.turn[k]), v[Pack / B - 1]), b = _mm512_permutex2var_epi8(v[0], load(N.turn[k] + Pack - B), v[Pack / B - 1]);
            v[0] = a, v[Pack / B - 1] = b;
        }
#endif
#pragma GCC unroll 4
        for (int g = 0; g < Pack / B; g++) store(inputs.x + k * Pack + g * B, v[g]);
    };
#pragma GCC unroll 2
    for (int c = 0; c < 2; c++) {
        const char* const side = (const char*)S.A[c ^ stm];
        pool(6 * c, side, std::true_type());
        for (i64 k = 6 * c + 1; k < 6 * c + 6; k++) pool(k, side, std::false_type());
    }
    return add32(sum, sum2); // numbers with the sum of 128 times all inputs
}
// How a move changes the slots. Returns the slots of the pieces that have moved
static inline u32 moveSlots(const State1& P, State1& S, const NetMove& d) {
    const __m256i q = _mm256_load_si256((const __m256i*)P.sq);
    __m256i n = q;
    u32 moved = 0;
    _mm256_store_si256((__m256i*)S.kind, _mm256_load_si256((const __m256i*)P.kind));
    S.odd = P.odd;
    int pawn = -1;
#pragma GCC unroll 3
    for (int k = 0; k < d.n; k++) {
        if (d.from[k] == NoSquare) { // a pawn has become this piece
            const int c = d.piece[k] >> 3, t = (d.piece[k] & 7) - 1;
            _mm256_store_si256((__m256i*)S.sq, n);
            int to = pawn;
            for (int i = 16 * c + 8; i < 16 * c + 15; i++)
                if (SlotKind[i & 15] == t && S.sq[i] == NoSquare) to = i;
            S.odd = (S.odd & ~(1u << to)) | (SlotKind[to & 15] != t ? 1u << to : 0);
            S.kind[to] = u8(t), S.sq[to] = u8(d.to[k]);
            n = _mm256_load_si256((const __m256i*)S.sq);
            moved |= 1u << to;
            continue;
        }
        const __m256i is = _mm256_cmpeq_epi8(q, _mm256_set1_epi8(char(d.from[k])));
        const u32 bit = u32(_mm256_movemask_epi8(is));
        n = _mm256_blendv_epi8(n, _mm256_set1_epi8(char(d.to[k])), is);
        if (d.to[k] != NoSquare) moved |= bit;
        else if (!k) pawn = __builtin_ctz(bit);
    }
    _mm256_store_si256((__m256i*)S.sq, n);
    return moved;
}
// Everything of a new state but the states of the pieces that stay. Returns the number of rows that come and go for each of these
struct Rows {
    int ni, no;
    u32 fresh;
};
static inline Rows begin(const Weights& N, const State1& P, State1& S, const NetMove& d, Looks& L) {
    u32 fresh = moveSlots(P, S, d);
    S.mir[0] = (S.sq[15] & 7) < 4 ? 7 : 0, S.mir[1] = (S.sq[31] & 7) < 4 ? 7 : 0;
    int ni = 0, no = 0;
    i32 change = 0;
    const Weights::Event *in[2], *out[2];
    const auto& events = N.event[viewsOf(S)];
#pragma GCC unroll 3
    for (int k = 0; k < d.n; k++) {
        const auto& e = events[d.piece[k]];
        const int from = d.from[k], to = d.to[k];
        if (to != NoSquare) in[ni] = &e[to], change += in[ni++]->value;
        if (from != NoSquare) out[no] = &e[from], change -= out[no++]->value;
    }
    const bool same[2] = {P.mir[0] == S.mir[0], P.mir[1] == S.mir[1]};
    for (int c = 0; c < 2; c++) {
        if (__builtin_expect(!same[c], 0)) {
            sideSum(N, S, c), fresh |= alive(S) & 0xFFFFu << 16 * c;
            continue;
        }
        V x[2 * G];
        const int first = in[0]->side[c], left = out[0]->side[c];
        if (__builtin_expect(first >> 6 == left >> 6 && !N.sideWide[first >> 6], 1)) { // a piece that has moved
            const u8 *a = N.side8[first], *b = N.side8[left];
#pragma GCC unroll 8
            for (int g = 0; g < G; g++) {
                const V p = load(a + g * B), q = load(b + g * B), one = all16(short(0xFF01));
                x[g] = load(P.A[c] + g * Half), x[G + g] = load(P.A[c] + W + g * Half);
                addRowLessRow(x[g], x[G + g], p, q, one);
            }
        } else
#pragma GCC unroll 8
            for (int g = 0; g < 2 * G; g++) x[g] = sub16(add16(load(P.A[c] + g * Half), load(N.side[first] + g * Half)), load(N.side[left] + g * Half));
        if (no > 1)
#pragma GCC unroll 8
            for (int g = 0; g < 2 * G; g++) x[g] = sub16(x[g], load(N.side[out[1]->side[c]] + g * Half));
        if (__builtin_expect(ni > 1, 0))
#pragma GCC unroll 8
            for (int g = 0; g < 2 * G; g++) x[g] = add16(x[g], load(N.side[in[1]->side[c]] + g * Half));
#pragma GCC unroll 8
        for (int g = 0; g < 2 * G; g++) store(S.A[c] + g * Half, x[g]);
    }
    S.material = __builtin_expect(same[0] && same[1], 1) ? P.material + change : sumValues(N, S);
    looksOf(S, L);
#if ZMM
    const V look = load(L.v);
    alignas(64) static constexpr struct Halves {
        i16 v[32];
        constexpr Halves() : v() { for (int k = 0; k < 32; k++) v[k] = k / 16; }
    } halves;
    const V half = load(halves.v);
    const auto rowsOf = [&](const Weights::Event* e) __attribute__((always_inline)) { return add16(look, _mm512_permutexvar_epi16(half, _mm512_castsi128_si512(_mm_load_si128((const __m128i*)e)))); };
    bothOffsets(L.way[0], rowsOf(in[0]), rowsOf(out[0]));
    if (__builtin_expect(ni > 1, 0)) bothOffsets(L.way[1], rowsOf(in[1]), rowsOf(out[1]));
    else if (no > 1) offsets((i32*)L.last, rowsOf(out[1]));
#else
    for (int k = 0; k < ni; k++)
        for (int v = 0; v < Vectors; v++) offsets(L.in[k] + v * Half, add16(load(L.v + v * Half), perSide(v, in[k]->place[0], in[k]->place[1])));
    for (int k = 0; k < no; k++)
        for (int v = 0; v < Vectors; v++) offsets(L.out[k] + v * Half, add16(load(L.v + v * Half), perSide(v, out[k]->place[0], out[k]->place[1])));
#endif
    return {ni, no, fresh};
}
static inline void update(const Weights& N, const State1& P, State1& S, const NetMove& d) { // only the states
    Looks L;
    const Rows R = begin(N, P, S, d, L);
    const Task T{N, P, S, L};
    const u32 stay = alive(S) & ~R.fresh;
    if (R.ni > 1) pieces<2, 2>(T, stay);
    else if (R.no > 1) pieces<1, 2>(T, stay);
    else pieces<1, 1>(T, stay);
    fresh(T, R.fresh);
}
static inline void refresh(const Weights& N, State1& S) { // sq and kind are there
    S.mir[0] = (S.sq[15] & 7) < 4 ? 7 : 0, S.mir[1] = (S.sq[31] & 7) < 4 ? 7 : 0;
    sideSum(N, S, 0), sideSum(N, S, 1);
    S.material = sumValues(N, S);
    Looks L;
    looksOf(S, L);
    fresh(Task{N, S, S, L}, alive(S));
}
// ---- output layers
// The groups of four bytes that are not all zero
#if !ZMM && !SIGNED
#ifndef __BMI2__
static constexpr struct Lists { // the places of the bits of 8 bits, one behind the other
    alignas(64) u8 at[256][8];
    constexpr Lists() : at() {
        for (int m = 0; m < 256; m++)
            for (int k = 0, n = 0; k < 8; k++)
                if (m >> k & 1) at[m][n++] = u8(k);
    }
} PlacesOfBits;
#endif
static inline int notZero(const i8* x, int groups, u16* list) { // their numbers
    int n = 0;
    const __m256i zero = _mm256_setzero_si256();
    for (int k = 0; k < groups; k += 8) {
        const u32 on = ~u32(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256((const __m256i*)(x + 4 * k)), zero)))) & 255;
#ifdef __BMI2__
        const u64 bytes = _pext_u64(0x0706050403020100, _pdep_u64(on, 0x0101010101010101) * 255);
        _mm_storeu_si128((__m128i*)(list + n), _mm_add_epi16(_mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)bytes)), _mm_set1_epi16(short(k))));
        n += __builtin_popcount(on);
#else
        _mm_storeu_si128((__m128i*)(list + n), _mm_add_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)PlacesOfBits.at[on])), _mm_set1_epi16(short(k))));
        n += __builtin_popcount(on);
#endif
    }
    return n;
}
#endif
#if SIGNED
static inline int notZero(const i8* x, int groups, u16* list, i32* dense) { // where the weights are, in units of 64 bytes, and the groups without the gaps
    int n = 0;
    const __m256i zero = _mm256_setzero_si256();
    __m128i first = _mm_setzero_si128();
    for (int k = 0; k < groups; k += 8) {
        const __m256i v = _mm256_load_si256((const __m256i*)(x + 4 * k));
        const u32 on = u32(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero)))) ^ 255;
#ifdef __BMI2__
        const u64 each = _pdep_u64(on, 0x0101010101010101);
        const __m128i at = _mm_cvtsi64_si128((long long)_pext_u64(0x0706050403020100, (each << 8) - each));
        _mm_storeu_si128((__m128i*)(list + n), _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(at), 1), first));
        _mm256_storeu_si256((__m256i*)(dense + n), _mm256_permutevar8x32_epi32(v, _mm256_cvtepu8_epi32(at))), n += __builtin_popcount(on);
#else
        for (u32 m = on; m; m &= m - 1) list[n] = u16(2 * (k + __builtin_ctz(m))), memcpy(dense + n++, x + 4 * (k + __builtin_ctz(m)), 4);
#endif
        first = _mm_add_epi16(first, _mm_set1_epi16(16));
    }
    return n;
}
#endif
static inline i32 output(const Weights& N, const State1& S, Inputs& X, const V sum, int stm) {
    const int bucket = (__builtin_popcount(alive(S)) - 1) / 4;
    const auto& O = N.out[bucket];
    const auto* const l1 = N.first(bucket);
    constexpr int R = 4 * L1 / B, Chains = R == 2 ? 4 : 2; // vectors for the first layer; sums that do not wait for each other
    // The inputs of all pools, and which groups of four are not zero. A pool without a piece is zero
    constexpr int Groups = PoolGroups;
#if !ZMM
    i8* const x = X.x;
    alignas(64) u16 list[24 * Groups + 64];
#endif
#if SIGNED
    i32* const all = (i32*)x;
    const u16* const again = N.again[bucket];
    const int agains = N.agains[bucket], groups = (12 * Groups + agains + 7) & ~7;
    memset(all + 12 * Groups + (agains & ~7), 0, 32);
    for (int k = 0; k < agains; k++) all[12 * Groups + k] = all[again[k]];
    alignas(64) i32 dense[24 * Groups + 16];
    const int n = notZero(x, groups, list, dense);
    list[n] = 0, dense[n] = 0;
    V a[1][R];
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) a[0][r] = load(O.l1b + r * B / 4);
    const V one = all16(1);
    const auto add = [&](int k) __attribute__((always_inline)) {
        const V v = repeat(dense + k);
        const u8* const w = (const u8*)l1 + u64(list[k]) * 64;
#pragma GCC unroll 4
        for (int r = 0; r < R; r++) a[0][r] = add32(a[0][r], madd(maddubs(load(w + r * B), v), one));
    };
    for (int k = 0; k < n; k += 2) add(k), add(k + 1);
#else
    V a[Chains][R];
#pragma GCC unroll 8
    for (int t = 0; t < Chains; t++)
#pragma GCC unroll 4
        for (int r = 0; r < R; r++) a[t][r] = t ? all32(0) : load(O.l1b + r * B / 4);
#if ZMM
    static_assert(Chains == 4 && R == 2);
    collect(X);
    for (int k = 0; k < X.n; k += 16 / Together) {
        const V all = fourTimes(X.group + Together * k), v[4] = {_mm512_shuffle_epi32(all, _MM_PERM_AAAA), _mm512_shuffle_epi32(all, _MM_PERM_BBBB), _mm512_shuffle_epi32(all, _MM_PERM_CCCC), _mm512_shuffle_epi32(all, _MM_PERM_DDDD)};
        const u8* w[16 / Together];
#pragma GCC unroll 2
        for (int h = 0; h < 4 / Together; h++) {
            u64 at;
            memcpy(&at, X.weights + k + 4 * h, 8);
            w[4 * h] = (const u8*)l1 + u16(at), w[4 * h + 1] = (const u8*)l1 + u16(at >> 16), w[4 * h + 2] = (const u8*)l1 + u16(at >> 32), w[4 * h + 3] = (const u8*)l1 + (at >> 48);
        }
#pragma GCC unroll 4
        for (int t = 0; t < Chains; t++)
            if constexpr (Together == 2) { // the weights of two and two inputs side by side
                const V p = load(w[2 * t]), q = load(w[2 * t + 1]);
                a[t][0] = dot(a[t][0], _mm512_unpacklo_epi16(p, q), v[t]), a[t][1] = dot(a[t][1], _mm512_unpackhi_epi16(p, q), v[t]);
            } else
                a[t][0] = dot(a[t][0], load(w[t]), v[t]), a[t][1] = dot(a[t][1], load(w[t] + B), v[t]);
    }
#else
    const int n = notZero(x, 12 * Groups, list);
    memset(x + 12 * Pack, 0, 4);
    for (int k = 0; k < Chains; k++) list[n + k] = 12 * Groups;
    for (int k = 0; k < n; k += Chains)
#pragma GCC unroll 32
        for (int t = 0; t < Chains; t++) {
            const int d = list[k + t];
            const V v = repeat(x + 4 * d);
#pragma GCC unroll 4
            for (int r = 0; r < R; r++) a[t][r] = dot(a[t][r], load(l1[d] + r * B), v);
        }
#endif
#endif
    V s[R], direct = all32(0);
    const V over = all32(total(sum));
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) {
        V t = a[0][r];
#if !SIGNED
#pragma GCC unroll 8
        for (int k = 1; k < Chains; k++) t = add32(t, a[k][r]);
#endif
        s[r] = sarv32(sub32(t, over), bytes32(O.s1 + r * B / 4));
        direct = add32(direct, mullo32(s[r], load(O.direct + r * B / 4)));
    }
    alignas(64) u8 y[2 * L1];
    const V most = all16(126);
    V h[R / 2], q[R / 2]; // the values, and their squares / 126
#pragma GCC unroll 2
    for (int r = 0; r < R / 2; r++) {
        const V v = packs32(s[2 * r], s[2 * r + 1]), ab = minu16(abs16(v), most);
        h[r] = min16(max16(v, all16(0)), most), q[r] = mulhiu16(mullo16(ab, ab), all16(4 * 130));
    }
#if !ZMM
    if (R == 2) store(y, packus(h[0], q[0]));
    else store(y, packus(h[0], h[R / 2 - 1])), store(y + 32, packus(q[0], q[R / 2 - 1]));
#endif
    constexpr int C2 = R == 2 ? 4 : 2;
    V b[C2][R];
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) {
        b[0][r] = load(O.l2b + r * B / 4);
#pragma GCC unroll 4
        for (int t = 1; t < C2; t++) b[t][r] = all32(0);
    }
#if SIGNED
    if (__builtin_expect(O.calm, 1)) {
#pragma GCC unroll 8
        for (int d = 0; d < L1 / 2; d += 2) {
            const V v = repeat(y + 4 * d), w = repeat(y + 4 * d + 4);
#pragma GCC unroll 4
            for (int r = 0; r < R; r++) b[d / 2 % C2][r] = add32(b[d / 2 % C2][r], madd(add16(maddubs(v, load(O.l2[d] + r * B)), maddubs(w, load(O.l2[d + 1] + r * B))), all16(1)));
        }
    } else
#endif
#if ZMM
    // Every neuron gets a group of four inputs in every step, but not the same: the inputs turn by one group a step. They stay in a register that way
    static_assert(R == 2 && L1 / 2 == 16);
    const V inputs = packus(h[0], q[0]);
    const auto step = [&](auto d) __attribute__((always_inline)) {
        const V v = _mm512_alignr_epi32(inputs, inputs, decltype(d)::value);
#pragma GCC unroll 4
        for (int r = 0; r < R; r++) b[d % C2][r] = dotSmall(b[d % C2][r], v, load(O.l2[d] + r * B));
    };
    [&]<int... D>(std::integer_sequence<int, D...>) __attribute__((always_inline)) { (step(std::integral_constant<int, D>()), ...); }(std::make_integer_sequence<int, 16>());
#else
#pragma GCC unroll 16
    for (int d = 0; d < L1 / 2; d++) {
        const V v = repeat(y + 4 * d);
#pragma GCC unroll 4
        for (int r = 0; r < R; r++) b[d % C2][r] = dotSmall(b[d % C2][r], v, load(O.l2[d] + r * B));
    }
#endif
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) {
#pragma GCC unroll 4
        for (int t = 1; t < C2; t++) b[0][r] = add32(b[0][r], b[t][r]);
        b[0][r] = sarv32(b[0][r], bytes32(O.s2 + r * B / 4));
    }
    V last = all32(0);
#pragma GCC unroll 2
    for (int r = 0; r < R / 2; r++) last = add32(last, madd(min16(max16(packs32(b[0][2 * r], b[0][2 * r + 1]), all16(0)), most), load(O.l3 + r * Half)));
    return O.l3b + (total(direct) >> 6) + total(last) + (stm ? -S.material : S.material) / 2;
}
static inline V inputsOf(const Weights& N, const State1& S, const Board& Q, int stm, Inputs& x) { // of a state that is up to date
    Facts X;
    factsOf(S, Q, stm, X), numbers(S, stm, X);
    Looks L; // not used
    return everyone<0, 0>(Task{N, S, const_cast<State1&>(S), L}, Q, X, stm, 0, x); // nothing is written
}
static inline i32 score(const Weights& N, const State1& S, const Board& Q, int stm) {
    Inputs x;
    const V sum = inputsOf(N, S, Q, stm, x);
    return output(N, S, x, sum, stm);
}
static inline i32 updateAndScore(const Weights& N, const State1& P, State1& S, const NetMove& d, const Board& Q, int stm) {
    Looks L;
    const Rows R = begin(N, P, S, d, L);
    Facts X;
    factsOf(S, Q, stm, X), numbers(S, stm, X);
    const Task T{N, P, S, L};
    fresh(T, R.fresh);
    Inputs x;
    const V sum = R.ni > 1 ? everyone<2, 2>(T, Q, X, stm, R.fresh, x) : R.no > 1 ? everyone<1, 2>(T, Q, X, stm, R.fresh, x) : everyone<1, 1>(T, Q, X, stm, R.fresh, x);
    return output(N, S, x, sum, stm);
}
// the pieces of a board, in their slots
static inline void place(State1& S, const Board& Q) {
    memset(S.sq, NoSquare, 32);
    S.odd = 0;
    for (int i = 0; i < 32; i++) S.kind[i] = u8(SlotKind[i & 15]);
    for (int c = 0; c < 2; c++)
        for (int t = 5; t >= 0; t--) {
            int s;
            FORB(s, Q.men[c][t]) {
                int to = -1;
                for (int i = 0; i < 16 && to < 0; i++)
                    if (SlotKind[i] == t && S.sq[16 * c + i] == NoSquare) to = i;
                for (int i = 0; i < 15 && to < 0; i++) // more of them than usual
                    if (S.sq[16 * c + i] == NoSquare && (i > 7 ? !Q.men[c][SlotKind[i]] : 7 - i >= __builtin_popcountll(Q.men[c][0]) - 0)) to = i;
                if (to < 0) for (int i = 0; i < 15 && to < 0; i++) if (S.sq[16 * c + i] == NoSquare) to = i;
                if (to < 0) continue; // more than sixteen pieces
                S.sq[16 * c + to] = u8(s), S.kind[16 * c + to] = u8(t);
                if (SlotKind[to] != t) S.odd |= 1u << (16 * c + to);
            }
        }
}
// ---- the best order of the channels
// More than half of the inputs of the first output layer are zero, but it takes four at a time and can only skip four zeros. So channels that are
// often zero together are put into one group. The scores do not depend on the order. The positions are common ones, the moves add some variety
static void betterOrder(Weights& N, const Net& net) {
    static constexpr const char* Positions[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R", "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1",
        "rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R", "r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1", "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1",
        "r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1", "4r1k1/r1q2ppp/ppp2n2/4P3/5Rb1/1N1BQ3/PPP3PP/R5K1", "2rqkb1r/ppp2p2/2npb1p1/1N1Nn2p/2P1PP2/8/PP2B1PP/R1BQK2R",
        "r1bq1r1k/b1p1npp1/p2p3p/1p6/3PP3/1B2NN2/PP3PPP/R2Q1RK1", "3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1", "r1q2rk1/2p1bppp/2Pp4/p6b/Q1PNp3/4B3/PP1R1PPP/2K4R",
        "4k2r/1pb2ppp/1p2p3/1R1p4/3P4/2r1PN2/P4PPP/1R4K1", "3q2k1/pb3p1p/4pbp1/2r5/PpN2N2/1P2P2P/5PP1/Q2R2K1", "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4", "3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8",
        "8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4", "8/pp2r1k1/2p1p3/3pP2p/1P1P1P1P/P5KR/8/8", "8/3p4/p1bk3p/Pp6/1Kp1PpPp/2P2P1P/2P5/5B2", "6k1/6p1/P6p/r1N5/5p2/7P/1b3PP1/4R1K1",
        "1r3k2/4q3/2Pp3b/3Bp3/2Q2p2/1p1P2P1/1P2KP2/3N4", "6k1/4pp1p/3p2p1/P1pPb3/R7/1r2P1PP/3B1P2/6K1", "5rk1/q6p/2p3bR/1pPp1rP1/1P1Pp3/P3B1Q1/1K3P2/R7", "4rrk1/1p1nq3/p7/2p1P1pp/3P2bp/3Q1Bn1/PPPB4/1K2R1NR",
        "r3k2r/3nnpbp/q2pp1p1/p7/Pp1PPPP1/4BNN1/1P5P/R2Q1RK1", "3Qb1k1/1r2ppb1/pN1n2q1/Pp1Pp1Pr/4P2p/4BP2/4B1R1/1R5K", "1r6/1P4bk/3qr1p1/N6p/3pp2P/6R1/3Q1PP1/1R4K1", "r2r1n2/pp2bk2/2p1p2p/3q4/3PN1QP/2P3R1/P4PP1/5RK1"};
#if TURN
    constexpr int Kinds = 12;
#else
    constexpr int Kinds = 1;
#endif
    static std::vector<u64> zeros[Kinds][W]; // per channel: a bit for every pool of a position, 1 if the channel is zero
    int samples[Kinds] = {};
    alignas(64) static thread_local State1 S;
    std::vector<u32> used[3] = {std::vector<u32>(12 * Codes), std::vector<u32>(firstOf(Twos, 12)), std::vector<u32>(firstOf(Threes, 12))}; // rows of the facts
    const auto look = [&](const Board& Q, int stm) {
        Inputs inputs;
        inputsOf(N, S, Q, stm, inputs);
        const i8* const x = inputs.x;
        Facts X;
        factsOf(S, Q, stm, X), numbers(S, stm, X);
        int piece;
        FORB(piece, X.some) used[0][X.one[piece]]++, used[1][X.two[piece]]++, used[2][X.three[piece] + attacked(X, Q, piece)]++;
        for (int k = 0; k < 12; k++) {
            if (!Q.men[k < 6 ? stm : stm ^ 1][k % 6]) continue;
            auto* const zero = zeros[k % Kinds];
            int& n = samples[k % Kinds];
            for (int i = 0; i < W; i++) {
                if (n % 64 == 0) zero[i].push_back(0);
                zero[i].back() |= u64(x[k * Pack + N.place[k][i]] == 0) << n % 64;
            }
            n++;
        }
    };
    u64 seed = 88172645463325252ull;
    const auto random = [&] { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return u32(seed >> 20); };
    for (const char* p : Positions) {
        Board Q{};
        for (int s = 56; *p; p++) {
            if (*p == '/') s -= 16;
            else if (*p < '9') s += *p - '0';
            else {
                const int c = *p >= 'a';
                for (int t = 0; t < 6; t++)
                    if ("PNBRQK"[t] == *p - 32 * c) Q.men[c][t] |= 1ull << s;
                s++;
            }
        }
        // the position, and others with one piece somewhere else
        for (int other = 0; other < (Kinds > 1 ? 16 : 1); other++) {
            Board R = Q;
            if (other) {
                const u32 r = random();
                u64* const men = &R.men[r & 1][(r >> 1) % 6];
                const int to = int(r >> 8) % 48 + 8;
                if (*men) *men &= *men - 1;
                bool full = false;
                for (int c = 0; c < 2; c++) for (int t = 0; t < 6; t++) full |= R.men[c][t] >> to & 1;
                if (full || (!*men && (r >> 1) % 6 == 5)) R = Q;
                else if (*men != Q.men[r & 1][(r >> 1) % 6]) *men |= 1ull << to;
                for (int c = 0; c < 2; c++) if (__builtin_popcountll(R.men[c][5]) != 1) R = Q;
            }
            place(S, R), refresh(N, S);
            for (int stm = 0; stm < 2; stm++) look(R, stm);
        }
    }
    for (int kind = 0; kind < Kinds; kind++) {
        const auto* const zero = zeros[kind];
    const auto count = [&](const std::vector<u64>& a, const std::vector<u64>& b) {
        int n = 0;
        for (size_t i = 0; i < a.size(); i++) n += __builtin_popcountll(a[i] & b[i]);
        return n;
    };
    const auto both = [&](std::vector<u64> a, int k) {
        for (size_t i = 0; i < a.size(); i++) a[i] &= zero[k][i];
        return a;
    };
    // Groups one after another: the channel that is zero most often, and then those that are zero together with it
    constexpr int Four = W / Together;
    int group[Four][Together];
    bool used[W] = {};
    for (auto& g : group) {
        std::vector<u64> sum(zero[0].size(), ~0ull);
        for (int& member : g) {
            int best = -1;
            for (int k = 0; k < W; k++)
                if (const int n = used[k] ? -1 : count(sum, zero[k]); n > best) best = n, member = k;
            used[member] = true, sum = both(sum, member);
        }
    }
    // Then exchange two channels of different groups as long as that helps
    for (bool better = true; better;) {
        better = false;
        const auto others = [&](const int* g, int i) {
            std::vector<u64> x(zero[0].size(), ~0ull);
            for (int j = 0; j < Together; j++)
                if (j != i) x = both(x, g[j]);
            return x;
        };
        for (int a = 0; a < Four; a++)
            for (int i = 0; i < Together; i++) {
                const auto left = others(group[a], i);
                int most = 0, *with = nullptr;
                for (int b = 0; b < Four; b++)
                    for (int j = 0; j < Together && b != a; j++) {
                        const auto right = others(group[b], j);
                        const int now = group[a][i], then = group[b][j], gain = count(left, zero[then]) + count(right, zero[now]) - count(left, zero[now]) - count(right, zero[then]);
                        if (gain > most) most = gain, with = &group[b][j];
                    }
                if (with) std::swap(group[a][i], *with), better = true;
            }
    }
    // Input k of a pool ends up at packed(k), so that is where the members of a group have to be next to each other
    int at[Pack], g = 0;
    for (int k = 0; k < Pack; k++) at[k] = -1;
    for (int k = 0; k < W; k++) at[packed(k)] = k;
    for (int d = 0; d < Pack / Together; d++)
        if (holds(d * Together / 4)) {
#if TURN
            for (int j = 0; j < Together; j++) N.turn[kind][Together * d + j] = u8(packed(N.order[group[g][j]])), N.place[kind][group[g][j]] = Together * d + j;
#else
            for (int j = 0; j < 4; j++) N.order[group[g][j]] = at[4 * d + j];
#endif
            g++;
        }
    }
#if !TURN
    N.start();
#endif
    N.take(net);
#if ZMM
    N.fillBytes(used);
#endif
}
} // namespace slots
