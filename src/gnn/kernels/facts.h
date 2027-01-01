// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
// The rows that tell a piece what happens around it on the board, see trainer/facts.h for what each part (bit of NET_FACTS) means.
// Everything is worked out for all pieces of a side at once, as sets of squares, right before the score. Included by looped.h.
constexpr u64 NotA = 0xFEFEFEFEFEFEFEFE, NotH = 0x7F7F7F7F7F7F7F7F;
static inline u64 beside(u64 x) { return (x << 1 & NotA) | (x >> 1 & NotH); }
static inline u64 byPawns(u64 x, int c) { return c ? (x & NotA) >> 9 | (x & NotH) >> 7 : (x & NotA) << 7 | (x & NotH) << 9; }
static inline u64 byKnights(u64 x) {
    const u64 a = beside(x), l = x << 2 & 0xFCFCFCFCFCFCFCFC, r = x >> 2 & 0x3F3F3F3F3F3F3F3F, b = l | r;
    return a << 16 | a >> 16 | b << 8 | b >> 8;
}
static constexpr struct Kinds { // from the kinds in a set (bits 0 to 5: pawn, knight, bishop, rook, queen, king) to a value: 0 = none, pawn, knight or bishop, rook, queen, king
    u8 least[64], most[64];
    constexpr Kinds() : least(), most() {
        constexpr u8 value[6] = {1, 2, 2, 3, 4, 5};
        for (int m = 1; m < 64; m++)
            for (int k = 0; k < 6; k++)
                if (m >> k & 1) most[m] = value[k], least[m] = least[m] ? least[m] : value[k];
    }
} Kind;
constexpr __mmask8 Diagonal = 0xCC;
// The squares that a slider on s attacks up to the first piece, that one included, along files and ranks and along diagonals
struct Reach {
    u64 straight, diagonal;
};
static inline Reach reach(int s, u64 occ) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi64(1), ray = _mm512_load_si512(Ray.v[s]), a = nearest(s, occ);
    const __m512i low = _mm512_mask_sub_epi64(zero, _mm512_test_epi64_mask(a, a), a, one);
    const __m512i way = _mm512_mask_andnot_epi64(_mm512_and_si512(ray, _mm512_or_si512(a, _mm512_sub_epi64(a, one))), 0xF0, low, ray);
    const __m256i x = _mm256_or_si256(_mm512_castsi512_si256(way), _mm512_extracti64x4_epi64(way, 1)), y = _mm256_or_si256(x, _mm256_unpackhi_epi64(x, x));
    return {u64(_mm256_extract_epi64(y, 0)), u64(_mm256_extract_epi64(y, 2))};
}
struct Around {
    alignas(64) u64 men[2][8]; // per side: its pieces, pawns to king in lanes 0 to 5
    alignas(64) u64 by[2][8];  // what each kind of piece attacks
    alignas(64) u64 to[2][24]; // what every piece attacks: first the pawns, then the knights and so on
    alignas(8) u8 at[2][24], kind[2][24]; // the squares and types of these pieces, only for NET_SPARSE
    u64 all[2], once[2], twice[2]; // all pieces of a side, what one piece or more attack, what two or more do
    int n[2];                      // how many pieces a side has
    Reach far[64];                 // of the sliders and kings, by square
    __m512i slide[2];              // the pieces that move in a direction of nearest()
};
static inline void lookAround(const State& S, Around& L) {
    const __m512i pc = _mm512_loadu_si512(S.pc);
    for (int c = 0; c < 2; c++) {
        L.men[c][6] = L.men[c][7] = L.by[c][6] = L.by[c][7] = 0;
        for (int t = 0; t < 6; t++) L.men[c][t] = _mm512_cmpeq_epi8_mask(pc, _mm512_set1_epi8(char(c * 8 + t + 1)));
        const u64* m = L.men[c];
        L.all[c] = m[0] | m[1] | m[2] | m[3] | m[4] | m[5];
        L.slide[c] = _mm512_mask_set1_epi64(_mm512_set1_epi64(m[3] | m[4]), Diagonal, m[2] | m[4]);
        // pawns attack at most two times
        const u64 l = c ? (m[0] & NotA) >> 9 : (m[0] & NotA) << 7, r = c ? (m[0] & NotH) >> 7 : (m[0] & NotH) << 9;
        u64 *to = L.to[c], once = l | r, twice = l & r;
        u8 *at = L.at[c], *kind = L.kind[c];
        const auto note = [&](int s, int t) { if (NET_SPARSE) *at++ = u8(s), *kind++ = u8(t); };
        L.by[c][0] = once;
        int s;
        FORB(s, m[0]) note(s, 0), *to++ = Step.v[c][s];
        for (int t = 1; t < 6; t++) {
            u64 any = 0;
            const auto put = [&](u64 x) { note(s, t), *to++ = x, any |= x, twice |= once & x, once |= x; };
            if (t == 1) FORB(s, m[1]) put(Step.v[2][s]);
            if (t == 2) FORB(s, m[2]) L.far[s] = reach(s, S.occ), put(L.far[s].diagonal);
            if (t == 3) FORB(s, m[3]) L.far[s] = reach(s, S.occ), put(L.far[s].straight);
            if (t == 4) FORB(s, m[4]) L.far[s] = reach(s, S.occ), put(L.far[s].straight | L.far[s].diagonal);
            if (t == 5) FORB(s, m[5]) L.far[s] = reach(s, S.occ), put(Step.v[3][s]);
            L.by[c][t] = any;
        }
        L.once[c] = once, L.twice[c] = twice, L.n[c] = int(to - L.to[c]);
        for (int i = 0; i < 8; i++) to[i] = 0; // for loops over whole vectors
    }
}
// What the other side wins by taking the piece on s, as a number of its row: nothing, a pawn, up to 2, 4, 8 or more.
// attacker and defender: the cheapest ones, as in Kinds
static inline int lostBy(const State& S, const Around& L, int s, int attacker, int defender) {
    static constexpr int cost[8] = {0, 1, 3, 3, 5, 9, 100, 0}, price[6] = {0, 1, 3, 5, 9, 100};
    int prize = cost[S.pc[s] & 7];
    if (defender && price[attacker] - prize >= price[defender]) return 0; // the other side loses more than it can win back
    const u64 fixed = (Step.v[2][s] & (L.men[0][1] | L.men[1][1])) | (Step.v[3][s] & (L.men[0][5] | L.men[1][5])) | (Step.v[1][s] & L.men[0][0]) | (Step.v[0][s] & L.men[1][0]);
    const __m512i slide = _mm512_or_si512(L.slide[0], L.slide[1]);
    u64 occ = S.occ;
    int gain[33], n = 0, c = S.pc[s] >> 3 ^ 1;
    while (n < 32) {
        const u64 from = (fixed | _mm512_reduce_or_epi64(_mm512_and_si512(nearest(s, occ), slide))) & occ;
        const u32 kinds = _mm512_test_epi64_mask(_mm512_set1_epi64(from), _mm512_load_si512(L.men[c]));
        if (!kinds) break;
        const int t = __builtin_ctz(kinds);
        const u64 x = from & L.men[c][t];
        gain[n] = prize - (n ? gain[n - 1] : 0), n++, prize = cost[t + 1], occ &= ~(x & -x), c ^= 1;
    }
    if (!n) return 0;
    while (--n) gain[n - 1] = std::min(gain[n - 1], -gain[n]);
    return gain[0] <= 0 ? 0 : gain[0] < 2 ? 1 : gain[0] < 3 ? 2 : gain[0] < 5 ? 3 : gain[0] < 9 ? 4 : 5;
}
// The squares from where a piece of each kind attacks two targets or more, and those where one of them is the king of side e
struct Forks {
    u64 two[6], king[6];
};
static inline void findForks(const State& S, const Around& L, int e, Forks& f) {
    const u64 *m = L.men[e], king = m[5], loose = L.all[e] & ~L.once[e];
    u64 one[6] = {}, two[6] = {};
    const auto see = [&](int t, u64 x) { two[t] |= one[t] & x, one[t] |= x; };
    int s;
    // Rooks and queens are targets for less valuable pieces, pieces without a defender for all
    FORB(s, m[3] & ~loose) see(1, Step.v[2][s]), see(2, L.far[s].diagonal);
    FORB(s, m[4] & ~loose) see(1, Step.v[2][s]), see(2, L.far[s].diagonal), see(3, L.far[s].straight);
    const u64 known = m[2] | m[3] | m[4];
    FORB(s, loose & ~king) {
        const Reach x = known >> s & 1 ? L.far[s] : reach(s, S.occ);
        see(1, Step.v[2][s]), see(2, x.diagonal), see(3, x.straight), see(4, x.diagonal | x.straight), see(5, Step.v[3][s]);
    }
    for (int t = 0; t < 6; t++) f.king[t] = 0;
    if (king) {
        const int k = __builtin_ctzll(king);
        const Reach x = L.far[k];
        f.king[1] = one[1] & Step.v[2][k], f.king[2] = one[2] & x.diagonal, f.king[3] = one[3] & x.straight, f.king[4] = one[4] & (x.diagonal | x.straight);
        f.king[5] = loose & king ? one[5] & Step.v[3][k] : 0;
    }
    // pawns: both squares that they attack from there
    const auto both = [&](u64 l, u64 r) { return e ? (l & NotH) >> 7 & (r & NotA) >> 9 : (l & NotH) << 9 & (r & NotA) << 7; };
    const u64 aims = (L.all[e] & ~m[0]) | loose;
    two[0] = both(aims, aims), f.king[0] = both(aims, king) | both(king, aims);
    for (int t = 0; t < 6; t++) f.two[t] = two[t] | f.king[t];
}
// Sums of the products of all pieces, as movedRows makes them, with these rows
static inline void poolWithFacts(const Net& N, const State& S, int stm, i16 (*pool)[6][W]) {
    constexpr int F = GT / 32, H = F / 2;
    constexpr bool Cheapest = NET_FACTS & 3, Count = NET_FACTS & 2, Free = NET_FACTS & 4, Shield = NET_FACTS & 8, Target = NET_FACTS & 16, King = NET_FACTS & 32, Check = NET_FACTS & 64,
                   Pawns = NET_FACTS & 128, Alone = NET_FACTS & 256, Fork = NET_FACTS & 512, Lost = NET_FACTS & 1024, Safe = NET_FACTS & 2048, Soon = NET_FACTS & 4096, Race = NET_FACTS & 8192, Chain = NET_FACTS & 16384;
    static_assert(!(Fork && Safe)); // they share the place in a joint row
    Around L;
    lookAround(S, L);
    for (int c = 0; c < 2; c++) {
        const int e = c ^ 1, k = __builtin_ctzll(L.men[c][5] | 1ull << 63);
        const u64 own = L.all[c], enemy = L.all[e], held = L.once[c], hit = L.once[e], ring = Step.v[3][k], empty = ~S.occ;
        const __m512i attackers = _mm512_load_si512(L.by[e]), defenders = _mm512_load_si512(L.by[c]), enemies = _mm512_load_si512(L.men[e]), friends = _mm512_load_si512(L.men[c]);
        const auto ahead = [&](u64 x) { return c ? x << 8 : x >> 8; }; // the squares from where a pawn moves into x
        u64 pinned = 0, uncovers = 0; // pieces between their own king and an enemy slider; between the enemy king and a slider of their own
        if (Shield)
            for (int d = 0; d < 2; d++) {
                const int q = d ? __builtin_ctzll(L.men[e][5] | 1ull << 63) : k;
                const __m512i first = nearest(q, S.occ), second = nearest(q, S.occ ^ _mm512_reduce_or_epi64(first));
                (d ? uncovers : pinned) = _mm512_mask_reduce_or_epi64(_mm512_test_epi64_mask(second, L.slide[d ? c : e]), first);
            }
        int kingRow = 0, checkRow = 0;
        if (King) {
            int hits = 0; // enemy pieces that attack squares next to the king
            for (int i = 0; i < L.n[e]; i += 8) hits += __builtin_popcount(_mm512_test_epi64_mask(_mm512_load_si512(L.to[e] + i), _mm512_set1_epi64(ring)));
            kingRow = factsBefore(5) + ((c != stm) * 6 + std::min(5, hits)) * 9 + __builtin_popcountll(ring & hit & ~L.twice[c]);
        }
        if (Check) {
            const u64 safe = ~enemy & (~held | (L.twice[e] & ~L.twice[c] & ring)), r = L.far[k].straight & safe, b = L.far[k].diagonal & safe, *by = L.by[e];
            checkRow = factsBefore(6) + (c != stm) * 16 + ((Step.v[2][k] & safe & by[1]) != 0) + ((b & by[2]) != 0) * 2 + ((r & by[3]) != 0) * 4 + (((b | r) & by[4]) != 0) * 8;
        }
        u64 soonPawn = 0, soonKnight = 0; // squares that an enemy pawn, an enemy knight can attack after a move to a safe square
        if (Soon) {
            const u64 mine = L.by[c][0], one = (e ? L.men[e][0] >> 8 : L.men[e][0] << 8) & empty, two = (e ? (one & 0xFFull << 40) >> 8 : (one & 0xFFull << 16) << 8) & empty;
            soonPawn = byPawns((one | two) & ~mine & (~held | hit) & 0x00FFFFFFFFFFFF00, e);
            soonKnight = byKnights(L.by[e][1] & ~enemy & ~mine & (~held | L.twice[e]));
        }
        u64 passed = 0, mates = 0;
        if (Pawns || Race) {
            u64 x = L.men[e][0], y = L.men[c][0];
            x |= beside(x);
            for (int d = 8; d < 64; d *= 2) x |= c ? x << d : x >> d, y |= y << d | y >> d;
            passed = ~ahead(x), mates = beside(y);
        }
        const u64 single = own & hit & held & ~L.twice[c], bare = enemy & ~hit; // attacked pieces with one defender; enemy pieces without one
        Forks forks;
        if (Fork) findForks(S, L, e, forks);
        __m512i A[F];
        loadRow<F>(A, S.A[c]);
        const u64 *next = L.to[c], *by = L.by[e];
        u64 cheap = 0; // what less valuable enemy pieces attack
        for (int t = 0; t < 6; t++) { // the same work for all pieces of a kind
            const int who = t * 2 + (c != stm);
            cheap |= t == 1 ? by[0] : t == 3 ? by[1] | by[2] : t == 4 ? by[3] : t == 5 ? by[4] : 0;
            const u64 bad = own | (t == 5 ? hit : by[0]), two = Fork ? forks.two[t] : 0, royal = Fork ? forks.king[t] : 0, safe = t ? ~own & ~cheap & (~hit | L.twice[c]) : (~hit | held) & 0x00FFFFFFFFFFFF00, calm = ~own & ~cheap & (~hit | L.twice[c]);
            static constexpr u8 higher[6] = {62, 56, 56, 48, 32, 0}; // the kinds of pieces that are worth more
            __m512i sum[H];
            for (int h = 0; h < H; h++) sum[h] = _mm512_setzero_si512();
            int s;
            FORB(s, L.men[c][t]) {
                const auto is = [&](u64 set) { return int(set >> s & 1); };
                const u64 to = *next++;
                const __m512i here = _mm512_set1_epi64(1ull << s), there = _mm512_set1_epi64(to);
                __m512i a[F];
                for (int g = 0; g < F; g++) a[g] = _mm512_load_si512(S.fp[s] + 32 * g);
                const auto add = [&](const i16* row) { for (int g = 0; g < F; g++) a[g] = _mm512_add_epi16(a[g], _mm512_load_si512(row + 32 * g)); };
                const int attacker = Kind.least[_mm512_test_epi64_mask(here, attackers)], defender = Kind.least[_mm512_test_epi64_mask(here, defenders)];
                if (Cheapest) {
                    const int r = (who * 6 + attacker) * 6 + defender;
                    add(N.fact[Count ? r * 4 + is(L.twice[e]) * 2 + is(L.twice[c]) : r]);
                }
                if (Free || Shield) add(N.move[(who * 28 + (Free ? std::min(27, __builtin_popcountll(to & ~bad)) : 0)) * 4 + (Shield ? is(pinned) * 2 + is(uncovers) : 0)]);
                if (Target || Alone) {
                    int r = who * 12, q = 0;
                    if (Target) {
                        const u32 kinds = _mm512_test_epi64_mask(there, enemies);
                        r += Kind.most[kinds] * 2 + ((kinds & higher[t]) != 0 || (to & bare) != 0);
                    }
                    if (Alone) {
                        const u64 x = to & single;
                        q = x ? (Kind.most[_mm512_test_epi64_mask(_mm512_set1_epi64(x), friends)] - 1) * 2 + ((x & (x - 1)) != 0) + 1 : 0;
                    }
                    add(N.aim[r * 11 + q]);
                }
                if (Safe)
                    add(N.risk[(who * 16 + std::min(15, __builtin_popcountll(to & calm))) * 6 + (Lost && t != 5 && attacker ? lostBy(S, L, s, attacker, defender) : 0)]);
                else if (Fork || Lost) {
                    u64 go = to;
                    if (t == 0) {
                        const u64 at = 1ull << s, step = (c ? at >> 8 : at << 8) & empty, far = (c ? (step & 0xFFull << 40) >> 8 : (step & 0xFFull << 16) << 8) & empty;
                        go = (to & enemy) | step | far;
                    }
                    go &= safe;
                    add(N.risk[(who * 3 + (go & royal ? 2 : go & two ? 1 : 0)) * 6 + (Lost && t != 5 && attacker ? lostBy(S, L, s, attacker, defender) : 0)]);
                }
                if (Soon) add(N.fact[factsBefore(12) + who * 4 + is(soonPawn) * 2 + is(soonKnight)]);
                if (Pawns && t == 0) {
                    const u64 front = 1ull << (c ? s - 8 : s + 8);
                    add(N.fact[factsBefore(7) + ((((((c != stm) * 8 + (c ? 7 - (s >> 3) : s >> 3)) * 2 + is(passed)) * 3 + (own & front ? 1 : enemy & front ? 2 : 0)) * 3 + (!(hit & front) ? 0 : held & front ? 1 : 2)) * 2 + is(mates))]);
                }
                if ((Race || Chain) && t == 0) {
                    const u64 way = Ray.v[s][c ? 4 : 0], mine = L.men[c][0], other = L.men[e][0]; // the squares in front of it
                    if (Race && is(passed)) {
                        const auto far = [&](int king) { const int f = c ? s - 8 : s + 8; return std::min(5, std::max(std::abs((king & 7) - (f & 7)), std::abs((king >> 3) - (f >> 3)))); };
                        add(N.fact[factsBefore(13) + (((c != stm) * 6 + far(k)) * 6 + far(__builtin_ctzll(L.men[e][5] | 1ull << 63))) * 3 + (way & S.occ ? 2 : (way & hit) != 0)]);
                    }
                    if (Chain)
                        add(N.fact[factsBefore(14) + ((((((c != stm) * 8 + (c ? 7 - (s >> 3) : s >> 3)) * 3 + __builtin_popcountll(mine & Step.v[e][s])) * 2 + ((mine & beside(1ull << s)) != 0)) * 2 + ((other & way) != 0)) * 2 + ((mine & way) != 0)) * 3
                                   + std::min(2, __builtin_popcountll(other & beside(way)))]);
                }
                if (King && t == 5) add(N.fact[kingRow]);
                if (Check && t == 5) add(N.fact[checkRow]);
                for (int h = 0; h < H; h++) sum[h] = _mm512_add_epi16(sum[h], product(_mm512_add_epi16(a[h], A[h]), _mm512_add_epi16(a[H + h], A[H + h])));
            }
            for (int h = 0; h < H; h++) _mm512_store_si512(pool[c][t] + 32 * h, sum[h]);
        }
    }
}
// For NET_SPARSE: adds the rows to the pieces that have one, in the sums that the update has made. Side c is at pool[c ^ flip].
// First the pieces are found, then one loop goes over them. Usual cases take a row of zeros instead of a jump, which the processor would guess wrong.
static inline void factsOfSome(const Net& N, const State& S, int stm, i16 (*pool)[6][W], int flip = 0) {
    constexpr int F = GT / 32, H = F / 2;
    constexpr bool Count = NET_FACTS & 2, Free = NET_FACTS & 4, Alone = NET_FACTS & 256, Soon = NET_FACTS & 4096, Lost = NET_FACTS & 1024;
    alignas(64) static constexpr i16 zero[GT] = {};
    Around L;
    lookAround(S, L);
    const auto& X = N.fact;
    const auto row = [&](bool on, int r) { const i16* const both[2] = {zero, X[r]}; return both[on || NET_WHOLE]; };
    struct Side {
        alignas(64) u64 aims[8];
        alignas(16) u8 can[16], calms[16], attacker[16], defender[16], lost[16]; // by place in L.to
        u64 pinned, uncovers, soonPawn, soonKnight, single;
    } sides[2];
    const i16* more[2][16][2]; // the rows that only kings and passed pawns have
    for (int g = 0; g < 8; g++) _mm512_storeu_si512(&more[0][0][0] + 8 * g, _mm512_set1_epi64((long long)&zero[0]));
    u32 some = 0, risky = 0; // the pieces of both sides, those of side 1 from bit 16 on
    int i, s;
    for (int c = 0; c < 2; c++) {
        Side& Z = sides[c];
        const int e = c ^ 1, k = __builtin_ctzll(L.men[c][5] | 1ull << 63), k2 = __builtin_ctzll(L.men[e][5] | 1ull << 63), side = c != stm;
        const u64 own = L.all[c], enemy = L.all[e], held = L.once[c], hit = L.once[e], ring = Step.v[3][k], empty = ~S.occ, *by = L.by[e], *men = L.men[e];
        u64 pinned = 0, uncovers = 0;
        for (int d = 0; d < 2; d++) {
            const int q = d ? k2 : k;
            const __m512i first = nearest(q, S.occ), second = nearest(q, S.occ ^ _mm512_reduce_or_epi64(first));
            (d ? uncovers : pinned) = _mm512_mask_reduce_or_epi64(_mm512_test_epi64_mask(second, L.slide[d ? c : e]), first);
        }
        int hits = 0;
        for (int i = 0; i < L.n[e]; i += 8) hits += __builtin_popcount(_mm512_test_epi64_mask(_mm512_load_si512(L.to[e] + i), _mm512_set1_epi64(ring)));
        const int kingRow = factsBefore(5) + (side * 6 + std::min(5, hits)) * 9 + __builtin_popcountll(ring & hit & ~L.twice[c]);
        const u64 open = ~enemy & (~held | (L.twice[e] & ~L.twice[c] & ring)), r4 = L.far[k].straight & open, b4 = L.far[k].diagonal & open;
        const int checkRow = factsBefore(6) + side * 16 + ((Step.v[2][k] & open & by[1]) != 0) + ((b4 & by[2]) != 0) * 2 + ((r4 & by[3]) != 0) * 4 + (((b4 | r4) & by[4]) != 0) * 8;
        u64 soonPawn = 0, soonKnight = 0;
        if (Soon) {
            const u64 mine = L.by[c][0], one = (e ? men[0] >> 8 : men[0] << 8) & empty, two = (e ? (one & 0xFFull << 40) >> 8 : (one & 0xFFull << 16) << 8) & empty;
            soonPawn = byPawns((one | two) & ~mine & (~held | hit) & 0x00FFFFFFFFFFFF00, e);
            soonKnight = byKnights(by[1] & ~enemy & ~mine & (~held | L.twice[e]));
        }
        u64 x = men[0], y = L.men[c][0];
        x |= beside(x);
        for (int d = 8; d < 64; d *= 2) x |= c ? x << d : x >> d, y |= y << d | y >> d;
        const u64 free = ~(c ? x << 8 : x >> 8) & L.men[c][0], mates = beside(y), single = Alone ? own & hit & held & ~L.twice[c] : 0, bare = enemy & ~hit;
        // per kind of piece: what it attacks and is worth more or has no defender; squares that count as its moves; its safe squares
        const u64 big = bare | men[3] | men[4] | men[5], aims[8] = {bare | (enemy & ~men[0]), big, big, bare | men[4] | men[5], bare | men[5], bare};
        const u64 moves = ~own & ~by[0], calm = ~own & (~hit | L.twice[c]);
        const u64 rest[6] = {calm, calm & ~by[0], calm & ~by[0], calm & ~by[0] & ~by[1] & ~by[2], calm & ~by[0] & ~by[1] & ~by[2] & ~by[3], calm & ~by[0] & ~by[1] & ~by[2] & ~by[3] & ~by[4]};
        // For all pieces at once, by their place in L.to: which of them get a row, their moves, their safe squares and what they lose
        const u64 marked = (Count && Lost ? hit : 0) | pinned | uncovers | soonPawn | soonKnight | free;
        const __m512i one64 = _mm512_set1_epi64(1), vAims = _mm512_setr_epi64(aims[0] | single, aims[1] | single, aims[2] | single, aims[3] | single, aims[4] | single, 0, 0, 0),
                      vRest = _mm512_setr_epi64(rest[0], rest[1], rest[2], rest[3], rest[4], rest[5], 0, 0), vMoves = _mm512_setr_epi64(moves, moves, moves, moves, moves, ~own & ~hit, 0, 0), vPrice = _mm512_setr_epi64(0, 1, 3, 5, 9, 100, 0, 0), vCost = _mm512_setr_epi64(1, 3, 3, 5, 9, 100, 0, 0);
        const int count = L.n[c];
        const auto cheapest = [&](const u64* attacked, __m512i bit) { // as Kind.least
            __m512i v = _mm512_setzero_si512();
            static constexpr int value[6] = {1, 2, 2, 3, 4, 5};
            for (int t = 5; t >= 0; t--) v = _mm512_mask_set1_epi64(v, _mm512_test_epi64_mask(bit, _mm512_set1_epi64(attacked[t])), value[t]);
            return v;
        };
        u32 rows = 0, taken = 0;
        for (int g = 0; g < count; g += 8) {
            const __m512i kind = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(L.kind[c] + g))), a = _mm512_load_si512(L.to[c] + g);
            const __m512i bit = _mm512_sllv_epi64(one64, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(L.at[c] + g))));
            const __m512i n = _mm512_popcnt_epi64(_mm512_and_si512(a, _mm512_permutexvar_epi64(kind, vMoves))), m = _mm512_popcnt_epi64(_mm512_and_si512(a, _mm512_permutexvar_epi64(kind, vRest)));
            const __mmask8 inner = _mm512_test_epi64_mask(kind, kind);
            __mmask8 on = _mm512_test_epi64_mask(a, _mm512_permutexvar_epi64(kind, vAims)) | _mm512_test_epi64_mask(bit, _mm512_set1_epi64(marked)) | _mm512_mask_cmple_epi64_mask(inner, m, one64);
            if (Free) on |= _mm512_mask_cmple_epi64_mask(inner, n, _mm512_set1_epi64(3));
            const __m512i attacker = cheapest(L.by[e], bit), defender = cheapest(L.by[c], bit);
            // lostBy is only needed if the other side does not lose more than it can win back
            const __mmask8 bad = _mm512_mask_cmpge_epi64_mask(_mm512_test_epi64_mask(defender, defender), _mm512_sub_epi64(_mm512_permutexvar_epi64(attacker, vPrice), _mm512_permutexvar_epi64(kind, vCost)),
                                                              _mm512_permutexvar_epi64(defender, vPrice));
            rows |= u32(on) << g, taken |= u32(__mmask8(_mm512_test_epi64_mask(attacker, attacker) & ~bad)) << g;
            _mm_storel_epi64((__m128i*)(Z.can + g), _mm512_cvtepi64_epi8(n)), _mm_storel_epi64((__m128i*)(Z.calms + g), _mm512_cvtepi64_epi8(m));
            _mm_storel_epi64((__m128i*)(Z.attacker + g), _mm512_cvtepi64_epi8(attacker)), _mm_storel_epi64((__m128i*)(Z.defender + g), _mm512_cvtepi64_epi8(defender));
        }
        const u32 king = L.men[c][5] ? 1u << (count - 1) : 0; // always changes
        if (Count && !Lost) rows |= taken; // see tellsNothing
        some |= ((rows & ((1u << count) - 1)) | king) << 16 * c, risky |= (taken & ((1u << count) - 1) & ~king) << 16 * c;
        if (king) more[c][count - 1][0] = X[kingRow], more[c][count - 1][1] = X[checkRow];
        const auto pawn = [&](int s, int j) { // of a passed pawn, with NET_WHOLE of every pawn that changes
            const u64 front = 1ull << (c ? s - 8 : s + 8), way = Ray.v[s][c ? 4 : 0];
            const int passed = int(free >> s & 1);
            const auto far = [&](int king) { const int f = c ? s - 8 : s + 8; return std::min(5, std::max(std::abs((king & 7) - (f & 7)), std::abs((king >> 3) - (f >> 3)))); };
            more[c][j][0] = X[factsBefore(7) + ((((side * 8 + (c ? 7 - (s >> 3) : s >> 3)) * 2 + passed) * 3 + (own & front ? 1 : enemy & front ? 2 : 0)) * 3 + (!(hit & front) ? 0 : held & front ? 1 : 2)) * 2 + int(mates >> s & 1)];
            if (passed) more[c][j][1] = X[factsBefore(13) + ((side * 6 + far(k)) * 6 + far(k2)) * 3 + (way & S.occ ? 2 : (way & hit) != 0)];
        };
        const int pawns = __builtin_popcountll(L.men[c][0]);
        if (NET_WHOLE) FORB(i, rows & ((1u << pawns) - 1)) pawn(L.at[c][i], i);
        else FORB(s, free) pawn(s, __builtin_popcountll(L.men[c][0] & ((1ull << s) - 1)));
        memcpy(Z.aims, aims, sizeof aims);
        _mm_store_si128((__m128i*)Z.lost, _mm_setzero_si128());
        Z.pinned = pinned, Z.uncovers = uncovers, Z.soonPawn = soonPawn, Z.soonKnight = soonKnight, Z.single = single;
    }
    if (Lost) FORB(i, risky) {
        Side& Z = sides[i >> 4];
        const int j = i & 15, l = lostBy(S, L, L.at[i >> 4][j], Z.attacker[j], Z.defender[j]);
        Z.lost[j] = u8(l), some |= u32(l != 0) << i;
    }
    FORB(i, some) {
        const int c = i >> 4, j = i & 15, e = c ^ 1, t = L.kind[c][j], sq = L.at[c][j], who = t * 2 + (c != stm);
        const Side& Z = sides[c];
        const u64 to = L.to[c][j], one = to & Z.single;
        const auto is = [&](u64 set) { return int(set >> sq & 1); };
        const int n = Z.can[j], m = Z.calms[j];
        const bool inner = t && t != 5;
        __m512i a[F], b[F];
        for (int g = 0; g < F; g++) b[g] = a[g] = _mm512_add_epi16(_mm512_load_si512(S.A[c] + 32 * g), _mm512_load_si512(S.fp[sq] + 32 * g));
        const auto add = [&](const i16* row) { for (int g = 0; g < F; g++) a[g] = _mm512_add_epi16(a[g], _mm512_load_si512(row + 32 * g)); };
        if (Count) add(row(Lost ? Z.attacker[j] : risky >> i & 1, factsBefore(1) + ((who * 6 + Z.attacker[j]) * 6 + Z.defender[j]) * 4 + is(L.twice[e]) * 2 + is(L.twice[c])));
        if (Free) add(row(inner && n <= 3, factsBefore(2) + who * 28 + std::min(n, 27)));
        add(row(is(Z.pinned | Z.uncovers), factsBefore(3) + who * 4 + is(Z.pinned) * 2 + is(Z.uncovers)));
        add(row((to & Z.aims[t]) != 0, factsBefore(4) + who * 12 + Kind.most[_mm512_test_epi64_mask(_mm512_set1_epi64(to), _mm512_load_si512(L.men[e]))] * 2 + ((to & Z.aims[t]) != 0)));
        if (Alone) add(row(one != 0, factsBefore(8) + who * 11 + std::max(0, Kind.most[_mm512_test_epi64_mask(_mm512_set1_epi64(one), _mm512_load_si512(L.men[c]))] * 2 - 1) + ((one & (one - 1)) != 0)));
        if (Lost) add(row(Z.lost[j], factsBefore(10) + who * 6 + Z.lost[j]));
        add(row(inner && m <= 1, factsBefore(11) + who * 16 + std::min(m, 15)));
        if (Soon) add(row(is(Z.soonPawn | Z.soonKnight), factsBefore(12) + who * 4 + is(Z.soonPawn) * 2 + is(Z.soonKnight)));
        add(more[c][j][0]), add(more[c][j][1]);
        i16* p = pool[c ^ flip][t];
        for (int h = 0; h < H; h++) _mm512_store_si512(p + 32 * h, _mm512_add_epi16(_mm512_load_si512(p + 32 * h), _mm512_sub_epi16(product(a[h], a[H + h]), product(b[h], b[H + h]))));
    }
}
