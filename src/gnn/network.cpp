/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

/*
  The evaluation by a graph net, see network.h.

  Extra checks, for one search thread, printed when the program ends:
    CXXFLAGS=-DNET_CHECK make ...   compares 1 in 997 evaluations with a slow and simple calculation
  And to make training positions: CXXFLAGS=-DNET_RECORD make ..., see record.h
*/

#include "network.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <sstream>
#include <vector>

#define INCBIN_SILENCE_BITCODE_WARNING
#include "../incbin/incbin.h"

#include "../bitboard.h"
#include "../evaluate.h"
#include "../misc.h"
#include "../position.h"
#include "../uci.h"
#include "../ucioption.h"
#include "compact.h"
#include "kernels/net_api.h"
#ifdef NET_RECORD
    #include "record.h"
#endif

// The default net is part of the program, as Stockfish does it
#if !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNet, NET_DEFAULT);
#else
const unsigned char gEmbeddedNetData[1] = {0};
const unsigned int  gEmbeddedNetSize    = 1;
#endif

namespace Stockfish::Eval::NNUE {

namespace fs = std::filesystem;

namespace {

constexpr int Logit = 8064;  // the net's units per logit of the expected score

int NetScale = 300;  // UCI option: Stockfish's units per logit, before the scaling by material in evaluate.cpp

// Do not look further back than this for a state to start from. From scratch costs about as much as four moves in between, but the
// positions in between then have a state for their other moves
#ifndef MAX_WALK
    #define MAX_WALK 250
#endif
constexpr usize MaxWalk = MAX_WALK;

static_assert(sizeof(Piece) == 1);  // the kernels use the same codes for the pieces

#ifdef NET_CHECK
struct Stats {
    u64 evals = 0, same = 0, between = 0, scratch = 0, checked = 0, bad = 0;
    ~Stats() {
        if (evals)
            fprintf(stderr,
                    "net: %llu evals, %.2f%% with a state that was still there, %.2f%% from scratch, %.3f positions in between per eval, "
                    "%llu checked, %llu bad\n",
                    (unsigned long long) evals, 100.0 * same / evals, 100.0 * scratch / evals, double(between) / evals,
                    (unsigned long long) checked, (unsigned long long) bad);
    }
} stats;
    #define STAT(x) (x)
#else
    #define STAT(x) ((void) 0)
#endif

#ifdef NET_RECORD
Recorder recorder;
#endif

// The environment variable NET_FILE replaces the default net, for tests with many nets
std::string default_net() {
    const char* file = std::getenv("NET_FILE");
    return file && *file ? file : std::string(EvalFile::defaultName);
}

NetBoard board_of(const Position& pos) {
    NetBoard b;
    for (int t = 0; t < 6; t++)
        for (Color c : {WHITE, BLACK})
            b.men[c][t] = pos.pieces(c, PieceType(t + 1));
    b.men[WHITE][6] = b.men[WHITE][7] = b.men[BLACK][6] = b.men[BLACK][7] = 0;
    return b;
}

// The kernels want the piece that moves first, then the captured one or the rook that castles, then the piece a pawn turns into
NetMove move_of(const DirtyPiece& d) {
    static_assert(SQ_NONE == 64);
    NetMove m;
    m.n        = 1;
    m.piece[0] = d.pc, m.from[0] = d.from, m.to[0] = d.to;
    const bool promotion = d.to == SQ_NONE;
    if (d.remove_sq != SQ_NONE)
        m.piece[1] = d.remove_pc, m.from[1] = d.remove_sq, m.to[1] = promotion ? SQ_NONE : d.add_sq, m.n = 2;
    if (promotion)
        m.piece[m.n] = d.add_pc, m.from[m.n] = SQ_NONE, m.to[m.n] = d.add_sq, m.n++;
    return m;
}

// Hands a net to the kernels. Returns its number, or 0 if it is not a net of the right kind.
usize take(const char* data, usize bytes) {
    std::vector<char> floats;
    const bool        compact = Compact::is_compact(data, bytes);
    if (compact)
        floats = Compact::expand(data, bytes);  // the kernels turn them into the same integers again

    if (const char* error = compact ? net_load_memory(floats.data(), floats.size())
                                    : net_load_memory(data, bytes))
    {
        sync_cout << "info string " << error << sync_endl;
        return 0;
    }
    return std::hash<std::string_view>{}(std::string_view(data, bytes)) | 1;
}

}  // namespace

void add_options(OptionsMap& options) {
    options.add("NetScale", Option(NetScale, 10, 8064, [](const Option& o) {
                    NetScale = int(o);
                    return std::nullopt;
                }));
}

std::string net_option_default() { return default_net(); }

// ---- the net

void Network::load_internal(EvalFile& evalFile) {
    if (gEmbeddedNetSize > 1
        && (id = take(reinterpret_cast<const char*>(gEmbeddedNetData), gEmbeddedNetSize)))
        evalFile.current = evalFile.defaultName;
}

void Network::load(const fs::path& rootDirectory, fs::path evalfilePath, EvalFile& evalFile) {
    if (evalfilePath.empty())
        evalfilePath = default_net();

    if (evalFile.current != evalfilePath && evalfilePath == evalFile.defaultName)
        load_internal(evalFile);

    for (const auto& directory : {fs::path{}, rootDirectory})
        if (evalFile.current != evalfilePath)
        {
            std::ifstream           stream(directory / evalfilePath, std::ios::binary);
            const std::vector<char> data(std::istreambuf_iterator<char>(stream), {});
            if (!data.empty() && (id = take(data.data(), data.size())))
                evalFile.current = evalfilePath;
        }
}

void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {
    if (evalfilePath.empty())
        evalfilePath = default_net();

    if (evalFile.current != evalfilePath)
    {
        if (f)
            f("ERROR: The net " + evalfilePath.string()
              + " was not loaded.\nERROR: This program needs a net of kind " + std::to_string(NET_KIND)
              + " (" NET_NAME "), the UCI option NetFile gives its path.\nERROR: The engine will be "
                "terminated now.\n");
        exit(EXIT_FAILURE);
    }

    if (f)
        f("Evaluation by the graph net " NET_NAME ", file " + evalfilePath.string());
}

void Network::export_embedded(const std::optional<fs::path>& filename) {
    if (gEmbeddedNetSize <= 1)
    {
        sync_cout << "No embedded network to export" << sync_endl;
        return;
    }
    const auto    actualFilename = filename.value_or(EvalFile::defaultName);
    std::ofstream stream(actualFilename, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(gEmbeddedNetData), std::streamsize(gEmbeddedNetSize));
    stream.close();
    sync_cout << (stream ? "Network saved successfully to " + actualFilename.string()
                         : "Failed to export a net")
              << sync_endl;
}

Value Network::evaluate(const Position& pos, AccumulatorStack& stack, AccumulatorCaches&) const {
    const int v = stack.score(pos);
#ifdef NET_CHECK
    if (++stats.evals % 997 == 0)
    {
        const NetBoard b = board_of(pos);
        stats.checked++;
        stats.bad += net_check(&stack.latest(), &b, pos.side_to_move(), v) != 0;
    }
#endif
#ifdef NET_RECORD
    recorder.add(pos, double(v) / Logit);
#endif
    return Value(i64(v) * NetScale / Logit);
}

// ---- the states along the search line

void AccumulatorStack::reset() noexcept {
    size = 1;
    computedKey.fill(0);  // also those of an earlier search, as the net may have changed
    dirties[0].key = 1;   // no move leads to the root, the key only has to differ from zero
}

// Called before the move is made
Dirties& AccumulatorStack::push(const Position& pos) noexcept {
    assert(size < MaxSize);
    if (size == 1 && !computed(0))  // all others can start from the root then
    {
        const NetBoard b = board_of(pos);
        net_refresh(&states[0], &b);
        computedKey[0] = dirties[0].key;
    }
    return dirties[size++];
}

int AccumulatorStack::score(const Position& pos) noexcept {
    const NetBoard b    = board_of(pos);
    const usize    last = size - 1;
    const int      us   = pos.side_to_move();

    if (computed(last))
    {
        STAT(stats.same++);
        return net_score(&states[last], &b, us);
    }

    usize from = last;
    while (from > 0 && last - from < MaxWalk && !computed(--from)) {}

    const Key key = dirties[last].key;
    if (from == last || !computed(from))
    {
        STAT(stats.scratch++);
        net_refresh(&states[last], &b);
        computedKey[last] = key;
        return net_score(&states[last], &b, us);
    }

    for (; from + 1 < last; ++from)
    {
        STAT(stats.between++);
        const NetMove m = move_of(dirties[from + 1].dirtyPiece);
        net_step(&states[from], &states[from + 1], &m);
        computedKey[from + 1] = dirties[from + 1].key;
    }
    const NetMove m   = move_of(dirties[last].dirtyPiece);
    computedKey[last] = key;
    return net_last(&states[last - 1], &states[last], &m, &b, us);
}

// ---- for the command "eval": what the score loses if a piece is taken away
std::string trace(Position& pos, const Network&, AccumulatorCaches&) {
    const auto state = std::make_unique<NetState>();
    const auto score = [&](Square without) {  // in pawns, for White
        NetBoard b = board_of(pos);
        if (without != SQ_NONE)
            for (auto& side : b.men)
                for (auto& set : side)
                    set &= ~square_bb(without);
        net_refresh(state.get(), &b);
        const int v = int(i64(net_score(state.get(), &b, pos.side_to_move())) * NetScale / Logit);
        return 0.01 * UCIEngine::to_cp(pos.side_to_move() == WHITE ? v : -v, pos);
    };
    const double      all  = score(SQ_NONE);
    const std::string line = "+-------+-------+-------+-------+-------+-------+-------+-------+\n";

    std::stringstream ss;
    ss << std::fixed << std::setprecision(2) << std::showpos;
    ss << "Net " NET_NAME ", and what the score loses without a piece (in pawns, for White):\n" << line;
    for (int r = 7; r >= 0; --r)
    {
        for (int f = 0; f < 8; ++f)
        {
            const Piece pc = pos.piece_on(Square(r * 8 + f));
            ss << "|   " << (pc ? " PNBRQK  pnbrqk"[pc] : ' ') << "   ";
        }
        ss << "|\n";
        for (int f = 0; f < 8; ++f)
        {
            const Square s = Square(r * 8 + f);
            ss << '|';
            if (pos.empty(s) || type_of(pos.piece_on(s)) == KING)
                ss << "       ";
            else
                ss << std::setw(6) << all - score(s) << ' ';
        }
        ss << "|\n" << line;
    }
    return ss.str();
}

}  // namespace Stockfish::Eval::NNUE
