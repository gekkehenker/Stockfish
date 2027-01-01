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
  The evaluation by a graph net (pairnet19, pairnet19w) in the place of Stockfish's NNUE.

  This file takes the place of nnue/network.h, nnue/nnue_accumulator.h and nnue/nnue_misc.h in builds with NET_KIND
  (make NET=pairnet19, the default of this branch). It offers the same classes with the same functions, so the search, the threads
  and the UCI code do not know which net they use, and changes of upstream Stockfish can be merged without conflicts there.

  The arithmetic of the net is in kernels/, see kernels/net_api.h. That folder is a copy of engine/kernels in the repository
  chess-transformer-eval, where the nets are designed and trained.
*/

#ifndef GNN_NETWORK_H_INCLUDED
#define GNN_NETWORK_H_INCLUDED

#include <array>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "../types.h"
#include "kernels/net_state.h"

namespace Stockfish {
class Position;
class OptionsMap;
}

namespace Stockfish::Eval::NNUE {

static_assert(NET_SLOTS);  // kinds of nets with the fast kernels, see kernels/slots.h

struct EvalFile {
    constexpr static std::string_view    defaultName = NET_DEFAULT;
    std::optional<std::filesystem::path> current;
};

class AccumulatorStack;
struct AccumulatorCaches;

// The weights are kept by the kernels, once per process and in memory that all engines on the computer share.
// This object only says which net that is.
class Network {
   public:
    static void           export_embedded(const std::optional<std::filesystem::path>& filename);
    static constexpr bool has_embedded() noexcept { return false; }  // no special way to load it
    static usize          get_layout_hash() { return NET_KIND; }
    usize                 get_content_hash() const { return id; }

    void load(const std::filesystem::path& rootDirectory,
              std::filesystem::path        evalfilePath,
              EvalFile&                    evalFile);
    void load_internal(EvalFile&);

    void verify(const std::function<void(std::string_view)>& f,
                const EvalFile&                              evalFile,
                std::filesystem::path                        evalfilePath) const;

    Value evaluate(const Position& pos, AccumulatorStack&, AccumulatorCaches&) const;

   private:
    usize id = 0;
};

// Stockfish keeps sums here for kings on every square. This net has no use for that
struct AccumulatorCaches {
    AccumulatorCaches(const Network&) {}
    void clear(const Network&) {}
};

// One state per move of the search line
class AccumulatorStack {
   public:
    static constexpr usize MaxSize = MAX_PLY + 1;

    AccumulatorStack() noexcept { reset(); }

    void     reset() noexcept;
    Dirties& push(const Position& pos) noexcept;
    void     pop() noexcept { size--; }

    // The net's score of the position. All positions between the last one with a state and this one get a state too
    int score(const Position& pos) noexcept;

    const NetState& latest() const noexcept { return states[size - 1]; }

   private:
    // The position that a state was last computed for may be the current one without an update: a move that is searched again
    // is often still the last one that was tried at this ply.
    bool computed(usize idx) const { return computedKey[idx] == dirties[idx].key; }

    std::array<NetState, MaxSize> states;
    std::array<Dirties, MaxSize>  dirties;  // the key and the pieces that a move changes
    std::array<Key, MaxSize>      computedKey;
    usize                         size = 1;
};

std::string trace(Position& pos, const Network& network, AccumulatorCaches& caches);

void        add_options(OptionsMap& options);
std::string net_option_default();

}  // namespace Stockfish::Eval::NNUE

template<>
struct std::hash<Stockfish::Eval::NNUE::Network> {
    Stockfish::usize operator()(const Stockfish::Eval::NNUE::Network& network) const noexcept {
        return network.get_content_hash();
    }
};

#endif  // #ifndef GNN_NETWORK_H_INCLUDED
