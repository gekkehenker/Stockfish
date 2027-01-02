// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Per-position state of the net, kept inside Stockfish's StateInfo. Included by the engine and by the kernels.
// NET_KIND is the number in the .net file: 0 edge net, 6 plain NNUE, 7 looped transformer (2 loops, shared map), 9 same with 3
// loops, 2 = 2 loops with separate maps. With mirrored views (each side's own king always on files e-h): 22 edge net, 26 NNUE, 28
// looped. The same with links that also depend on the type of the viewing piece: 32 edge net, 38 looped.
// 39 = 38, and the attention also knows the offset between two pieces. 48 = 38 with 256 gate channels instead of 128.
// 58 = 38 with a row for every other piece on the board, by side, type and offset, which only the loops see. 68 = 38 with a third
// loop that has weights of its own. 78 = both. 88 = 38 with LOOPS loops that all have weights of their own. 98 = 38 with king rows:
// every piece knows where it stands relative to both kings. 99 = 98 with the third loop of 68. 108 = 38 with distance rows: every
// piece knows at every eval where all other pieces stand relative to it. 109 = 108 with the third loop of 68.
// 118 = the gates of 108 go straight into the read-out: no attention, so every eval is exact. 128 = 118 without links: a piece only
// knows where the others stand, so nothing has to be found out about attacks.
// 148 = 128, but the second factor of every product goes from -2 to 2 instead of from 0 to 1, and the first output layer also adds
// straight to the score and has 32 neurons instead of 16. 126 = 26 with the same three changes, 136 = 126 with rows for attacks.
// 208 = 148 with states of 8 bits per channel: both factors of a product repeat like waves, so that a sum may run over. See wave.h.
// 218 = 208 with 64 neurons, 228 = 208 with another row for open lines, 238 = with both.
#define NET_WAVE (NET_KIND == 208 || NET_KIND == 218 || NET_KIND == 228 || NET_KIND == 238)
#ifndef NET_WIDE
#define NET_WIDE 128 // channels of kind 208
#endif
#define NET_PAIR (NET_KIND == 58 || NET_KIND == 78)
#define NET_OWN3 (NET_KIND == 68 || NET_KIND == 78 || NET_KIND == 99 || NET_KIND == 109)
#define NET_KINGS (NET_KIND == 98 || NET_KIND == 99)
#define NET_EXACT (NET_KIND == 138)
#define NET_DEEP (NET_KIND == 248) // 148 with a third layer behind the first two of the read-out
#ifndef NET_ROUND2
#define NET_ROUND2 (NET_KIND == 338 || NET_KIND == 348 || NET_KIND == 358) // the three nets below with a second round: every piece gets messages of the pieces it attacks or defends and of those that attack or defend it
#endif
// 308 and 318 with rows that tell a piece what happens around it on the board: the parts of trainer/facts.h, as bits
#define NET_SPARSE (NET_KIND == 518 || NET_KIND == 528) // pairnet3 (528: with 192 channels) with the rows of NET_FACTS, but only for pieces with one that tells something. All others keep the products that the update has made
#ifndef NET_FACTS
#define NET_FACTS (NET_KIND == 368 || NET_KIND == 378 ? 1 : NET_KIND == 388 || NET_KIND == 398 ? 2 : NET_KIND == 408 || NET_KIND == 418 ? 61 : NET_KIND == 428 || NET_KIND == 438 ? 2046 : NET_KIND == 448 || NET_KIND == 458 || NET_KIND == 498 || NET_KIND == 508 ? 32254 : NET_SPARSE ? 10494 : 0)
#endif
#ifndef NET_WHOLE
#define NET_WHOLE NET_SPARSE // a piece with one row that tells something gets all its rows. 0: only the rows that tell something
#endif
#define NET_LATE (NET_ROUND2 || (NET_FACTS && !NET_SPARSE)) // the products that go into the read-out wait for the score, the update only makes the states of the pieces
#define NET_BIG (NET_KIND == 308 || NET_KIND == 318 || NET_KIND == 328 || NET_LATE || NET_SPARSE) // 188 with 64 neurons in the first output layer and 128, 192 or 256 channels
#define NET_LINES (NET_KIND == 188 || (NET_BIG && NET_KIND != 498 && NET_KIND != 508 && !NET_SPARSE)) // 148 with another row for a piece that a bishop, rook or queen attacks or defends along an open line
#ifndef NET_ONE
#define NET_ONE (NET_BIG ? 254 : 127) // 1.0 in the states of the pieces. With 254 the numbers of the pair rows go from -0.5 to 0.5
#endif
#ifndef NET_BITS
#define NET_BITS NET_BIG // extra bits of every product
#endif
#ifndef NET_FINE
#define NET_FINE NET_BIG // 1: the products go into the read-out in steps half as large, up to half the size
#endif
#ifndef NET_ROUND
#define NET_ROUND (NET_SPARSE ? 7 : 0) // bits: round instead of cut off in the first output layer, in the second one, in the squares of the first one
#endif
#define NET_RANGE (NET_KIND == 148 || NET_LINES || NET_BIG || NET_DEEP || NET_KIND == 126 || NET_KIND == 136 ? 2 : 0) // largest second factor, 0 = from 0 to 1
#define NET_DIRECT (NET_KIND == 148 || NET_LINES || NET_BIG || NET_DEEP || NET_KIND == 126 || NET_KIND == 136) // the first output layer also adds straight to the score
#ifndef NET_NEURONS
#define NET_NEURONS (NET_BIG && !NET_SPARSE ? 64 : NET_DIRECT ? 32 : 16) // of the first output layer
#endif
#define NET_SINGLE (NET_KIND == 118 || NET_KIND == 128 || NET_KIND == 148 || NET_LINES || NET_BIG || NET_DEEP || NET_EXACT)
#ifndef NET_LINKS
#define NET_LINKS (NET_KIND == 128 || NET_KIND == 148 || NET_LINES || NET_BIG || NET_DEEP || NET_EXACT || NET_WAVE ? 0 : 2) // 1: only the links of bishops, rooks and queens, for tests
#endif
#define NET_DIST (NET_KIND == 108 || NET_KIND == 109 || NET_SINGLE)
#define NET_OWNALL (NET_KIND == 88)
#define NET_TYPED (NET_KIND == 32 || NET_KIND == 38 || NET_KIND == 39 || NET_KIND == 48 || NET_PAIR || NET_OWN3 || NET_OWNALL || NET_KINGS || NET_DIST)
#define NET_GATE (NET_KIND == 48 || NET_KIND == 328 || NET_KIND == 358 ? 256 : NET_KIND == 318 || NET_KIND == 348 || NET_KIND == 378 || NET_KIND == 398 || NET_KIND == 418 || NET_KIND == 438 || NET_KIND == 458 || NET_KIND == 508 || NET_KIND == 528 ? 192 : 128)
#define NET_GEO (NET_KIND == 39)
#define NET_MIRROR (NET_KIND == 22 || NET_KIND == 28 || NET_KIND == 26 || NET_KIND == 126 || NET_KIND == 136 || NET_TYPED || NET_WAVE)
#define NET_EDGE (NET_KIND == 0 || NET_KIND == 22 || NET_KIND == 32)
#define NET_ATTACKS (NET_KIND == 136) // an NNUE with rows for attacks and defences
#define NET_NNUE (NET_KIND == 6 || NET_KIND == 26 || NET_KIND == 126 || NET_ATTACKS)
#define NET_LOOPED (!NET_EDGE && !NET_NNUE && !NET_SINGLE && !NET_WAVE)
#ifndef NET_SLOTS
#define NET_SLOTS NET_SPARSE // the fast code of slots.h. 0: the older code, as a reference
#endif
#include <cstdint>
#if NET_SLOTS
#include <cstring>
struct alignas(64) NetState {
    alignas(64) int16_t A[2][NET_GATE];  // one sum over all pieces per side that looks
    alignas(64) int16_t f[32][NET_GATE]; // per piece, by slot
    alignas(32) uint8_t sq[32];          // by slot: its square, 64 = no piece
    alignas(32) uint8_t kind[32];        // by slot: 0 pawn to 5 king
    uint32_t odd;                        // slots with a piece of another kind than usual
    int material;                        // white minus black, material and piece-square term
    uint8_t mir[2];                      // per side: 7 if its view is mirrored, else 0
    bool ready;                          // set and cleared by the engine
};
struct NetMove { // what a move changes, as Stockfish's DirtyPiece: first the piece that moves, then the captured one (to = 64) or the
                 // rook that castles, then the piece a pawn turns into (from = 64, and to = 64 for the pawn)
    int n;       // 0 for a null move
    int piece[3], from[3], to[3];
};
struct alignas(64) NetBoard { // the board after the move, as bit sets of squares
    uint64_t men[2][8];       // by side and kind of piece, 0 pawn to 5 king. The last two are 0
};
struct alignas(64) NetStateBefore {
#else
struct alignas(64) NetState {
#endif
#if NET_NNUE
    alignas(64) int16_t acc[2][1024];
#elif NET_WAVE
    alignas(64) int16_t A[2][NET_WIDE]; // one sum over all pieces per side that looks
    alignas(64) int8_t f[64][NET_WIDE]; // per piece, by square, modulo 256
#elif NET_EDGE
    alignas(64) int16_t A[2][128];  // one sum over all pieces per colour
    alignas(64) int16_t y[64][128]; // per piece, by square: own-square vector + link vectors
    const int16_t* yp[64];          // where the row of a piece is: here, or in an ancestor if it has not changed since
#else
    alignas(64) int16_t A[2][NET_GATE + 128];
    alignas(64) int16_t y[NET_SINGLE ? 1 : 64][NET_GATE + 128]; // all channels, without attention; only brought up to date when the loops run
    alignas(64) int16_t f[64][NET_GATE]; // gate channels + carried-over attention result; updated at every evaluated node
    const int16_t *yp[64], *fp[64]; // where the rows of a piece are: here, or in an ancestor if they have not changed since
    int age;                        // plies since the loops ran, 1000 = never
#endif
    // filled in by the engine before every call
    uint64_t occ;
    uint8_t pc[64];
    uint64_t att[64], xr[64]; // attacked or defended pieces; pieces seen through exactly one other piece
    int material;             // white minus black, material and piece-square term
    int mir[2];               // per colour: 7 if its view is mirrored, else 0. Set by the kernels
    int king[2];              // per colour: the square of its king. Set by the kernels, only for nets with king rows
    bool ready, yReady;       // state valid; y valid (looped nets only)
#ifdef NET_DUMP
    uint8_t anchorPc[64], anchorStm; // the position where the attention result in f was computed
#endif
};
