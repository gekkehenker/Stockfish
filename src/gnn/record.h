// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
/*
  Records positions that a search evaluates, as training positions (CXXFLAGS=-DNET_RECORD make ...).

  Environment: NET_RECORD_OUT = file to write, nothing is recorded without it; NET_RECORD_RATE = keep one in so many evaluations
  (default 30); NET_RECORD_SEED = which ones.

  76 bytes per position, the .bin files that the tools of chess-transformer-eval read. The score is that of this net itself, so the
  positions still need better labels before a net can learn from them.
*/

#ifndef GNN_RECORD_H_INCLUDED
#define GNN_RECORD_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "../position.h"

namespace Stockfish::Eval::NNUE {

class Recorder {
    struct Record {
        Piece board[SQUARE_NB];
        u8    stm, castling;
        i16   score;        // for the side to move, 400 per logit
        i16   result, ply;  // 0 and 9999: from a search, not from a game
        u32   number;
    };
    static_assert(sizeof(Record) == 76);
    static constexpr usize Hold = usize(1) << 20;  // records leave in random order, so that neighbours in the file are unrelated

    std::vector<Record> held;
    std::mutex          mutex;
    std::FILE*          file = nullptr;
    u64                 rate = 30, seed = 0, written = 0;
    u32                 count = 0;

    static u64 next(u64& x) {
        x ^= x << 13, x ^= x >> 7;
        return x ^= x << 17;
    }
    static u64 number(const char* name, u64 otherwise) {
        const char* s = std::getenv(name);
        return s && *s ? std::strtoull(s, nullptr, 10) : otherwise;
    }
    u64 random() {
        // Every thread its own sequence
        static std::atomic<u64> threads{0};
        thread_local u64        x = 0;
        if (!x)
        {
            x = (seed * 1024 + ++threads) * 0x9E3779B97F4A7C15ull | 1;
            for (int i = 0; i < 20; ++i)
                next(x);
        }
        return next(x) >> 16;
    }

   public:
    Recorder() {
        if (const char* out = std::getenv("NET_RECORD_OUT"))
        {
            file = std::fopen(out, "wb");
            if (!file)
                std::fprintf(stderr, "cannot write %s\n", out), std::exit(1);
        }
        rate = std::max<u64>(number("NET_RECORD_RATE", rate), 1);
        seed = number("NET_RECORD_SEED", 1);
        if (file)
            held.reserve(Hold);
    }

    void add(const Position& pos, double logits) {
        if (!file || random() % rate)
            return;
        Record r{};
        std::copy_n(pos.piece_array().begin(), usize(SQUARE_NB), r.board);
        r.score    = i16(std::lrint(std::clamp(400 * logits, -32000., 32000.)));
        r.ply      = 9999;
        r.stm      = u8(pos.side_to_move());
        r.castling = u8(pos.can_castle(WHITE_OO) | pos.can_castle(WHITE_OOO) << 1 | pos.can_castle(BLACK_OO) << 2
                        | pos.can_castle(BLACK_OOO) << 3);

        const u64                   place = random() % Hold;
        std::lock_guard<std::mutex> lock(mutex);
        r.number = count++;
        if (held.size() < Hold)
            held.push_back(r);
        else
        {
            write(&held[place], 1);
            held[place] = r;
        }
    }

    ~Recorder() {
        if (!file)
            return;
        for (usize i = held.size(); i > 1; --i)
            std::swap(held[i - 1], held[random() % i]);
        write(held.data(), held.size());
        if (std::fclose(file))
            fail();
        std::fprintf(stderr, "%llu positions recorded\n", (unsigned long long) written);
    }

   private:
    void write(const Record* r, usize n) {
        if (std::fwrite(r, sizeof(Record), n, file) != n)
            fail();
        written += n;
    }
    [[noreturn]] static void fail() {
        std::fprintf(stderr, "writing the recorded positions failed\n");
        std::_Exit(1);
    }
};

}  // namespace Stockfish::Eval::NNUE

#endif
