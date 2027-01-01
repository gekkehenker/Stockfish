// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// The only functions the engine uses. The kernels are compiled separately with Clang (GCC spills registers in the hot loops).
// All scores are integers from the side to move's view, 8064 per logit.
#include <cstddef>
#include "net_state.h"
extern "C" {
void net_load(const char* path); // exits with a message if the file is missing or of another kind
const char* net_load_memory(const void* data, size_t bytes); // the same from the bytes of a file: returns the message, or nullptr if all is well
#if NET_SLOTS
void net_refresh(NetState* cur, const NetBoard*);                   // from the board alone. This and the next two set ready
void net_step(const NetState* prev, NetState* cur, const NetMove*); // cur is one move after prev. For positions that need no score
int net_last(const NetState* prev, NetState* cur, const NetMove*, const NetBoard*, int stm); // the same, and its score
int net_score(const NetState*, const NetBoard*, int stm);           // of a state that is ready
#ifdef NET_CHECK
int net_check(const NetState*, const NetBoard*, int stm, int score); // number of mistakes in a state and its score, by a slow and simple calculation
#endif
}
#else
int net_check(const NetState*);  // number of mismatches against a scalar recomputation, 0 = exact

// Incremental state. "plies" = number of moves between prev and cur. For looped nets this updates f only.
void net_refresh(NetState* cur);
void net_update(const NetState* prev, NetState* cur, int plies);
// Mirrored nets: a side sees another board once its king crosses the middle, so the ancestor is of no use. The engine then
// updates from the last state it kept for the same view.
int net_view(NetState* cur);                                 // 0-3, which sides see the board mirrored. Needs cur->pc
int net_distance(const NetState* a, const NetState* b);      // number of squares that differ
void net_keep(const NetState* cur, NetState* kept);          // copy that does not depend on any ancestor
void net_own(NetState* cur);                                 // after an update from a kept state: copy the rows shared with it
int net_score(const NetState*, int stm); // looped nets: with the carried-over attention result

// Looped nets only: bring y up to date, then run the loops. keep = 1 stores the attention result in f and sets age to 0.
void net_refresh_y(NetState* cur);
void net_update_y(const NetState* prev, NetState* cur);
int net_full(NetState*, int stm, int keep);
}
#endif
