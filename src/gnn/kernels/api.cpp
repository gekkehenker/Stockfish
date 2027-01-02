// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
// Compile with Clang: -O3 -march=native -std=c++20 -DNET_KIND=<n> [-DLOOPS=<n>] [-DSHARED=0|1]
#include "net_state.h"
#if NET_EDGE
#include "edge.h"
#elif NET_WAVE
#include "wave.h"
#elif NET_NNUE
#include "nnue.h"
#else
#include "looped.h"
#endif
#if NET_SLOTS
#include "slots.h"
#endif
#include "net_api.h"
#include "shared.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#if NET_SLOTS
using Loaded = slots::Weights; // what the kernels use
#else
using Loaded = net::Net;
#endif
static const Loaded* N;
#if NET_SLOTS && defined(NET_CHECK)
static const net::Net* Slow;
#endif

// From memory: the bytes of a .net file. Returns what is wrong with them, or nullptr
const char* net_load_memory(const void* data, size_t bytes) {
    static char error[128];
    int32_t kind = -1;
    if (bytes >= 4) memcpy(&kind, data, 4);
    if (kind != NET_KIND) {
        snprintf(error, sizeof error, "this is a net of kind %d, this program was built for kind %d", kind, NET_KIND);
        return error;
    }
    const float *f = (const float*)((const char*)data + 4), *stop = f + (bytes - 4) / 4;
#if NET_SLOTS
    HeadScales = nullptr;
    if (stop - f > net::IN && stop[-1] == 20270101.f) HeadScales = stop - 1 - net::IN, stop -= net::IN + 1; // behind everything else, and then this mark
#endif
    static Loaded* own; // of this process
    if (!own) own = (Loaded*)operator new(sizeof(Loaded), std::align_val_t(4096));
    memset((void*)own, 0, sizeof *own), new (own) Loaded(); // with zeros everywhere, or copies of the same net could differ in unused bytes
    static std::vector<float> zeros; // how much a net of this kind needs is only known after reading one: read a file that is too short with zeros behind it
    if (bytes < 1 << 26) zeros.assign(1 << 24, 0.f), memcpy(zeros.data(), f, bytes - 4), stop = zeros.data() + (stop - f), f = zeros.data();
#if NET_SLOTS
    static net::Net* file; // the net as it is in the file
    if (!file) file = (net::Net*)operator new(sizeof(net::Net), std::align_val_t(4096));
    new (file) net::Net();
    const float* end = file->load(f);
    if (end <= stop) {
        for (int k = 0; k < net::W; k++) own->order[k] = k;
        own->start(), own->take(*file);
        slots::betterOrder(*own, *file);
    }
#ifdef NET_CHECK
    Slow = file;
#else
    operator delete(file, std::align_val_t(4096)), file = nullptr;
#endif
#else
    const float* end = own->load(f);
#endif
    std::vector<float>().swap(zeros);
    if (end > stop) return "the net is too short";
    [](auto* net) {
        if constexpr (requires { net->number; }) net->number = unsigned(shared::hash(net, sizeof *net)) | 1;
    }(own);
    N = (const Loaded*)shared::copy(own, sizeof *own);
    if (N != own) operator delete(own, std::align_val_t(4096)), own = nullptr;
    return nullptr;
}
void net_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "net file not found: %s\n", path);
        exit(1);
    }
    std::vector<char> v;
    char buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) v.insert(v.end(), buf, buf + n);
    fclose(f);
    if (const char* error = net_load_memory(v.data(), v.size())) {
        fprintf(stderr, "%s: %s\n", path, error);
        exit(1);
    }
}
#if NET_SLOTS
void net_refresh(NetState* s, const NetBoard* b) { slots::place(*s, *b), slots::refresh(*N, *s), s->ready = true; }
void net_step(const NetState* p, NetState* s, const NetMove* m) { slots::update(*N, *p, *s, *m), s->ready = true; }
int net_last(const NetState* p, NetState* s, const NetMove* m, const NetBoard* b, int stm) {
    s->ready = true;
    return slots::updateAndScore(*N, *p, *s, *m, *b, stm);
}
int net_score(const NetState* s, const NetBoard* b, int stm) { return slots::score(*N, *s, *b, stm); }
#ifdef NET_CHECK
int net_check(const NetState* s, const NetBoard* b, int stm, int score) {
    alignas(64) static thread_local net::State o; // the older code, all of it from scratch, and that against a plain calculation
    memset((void*)&o, 0, sizeof o);
    int bad = 0;
    for (int c = 0; c < 2; c++)
        for (int t = 0; t < 6; t++)
            for (uint64_t m = b->men[c][t]; m; m &= m - 1) o.pc[__builtin_ctzll(m)] = uint8_t(c * 8 + t + 1), o.occ |= m & -m;
    for (int c = 0; c < 2; c++) o.mir[c] = (__builtin_ctzll(b->men[c][5]) & 7) < 4 ? 7 : 0;
    net::refreshF(*Slow, o);
    uint64_t seen = 0; // every piece has one slot, and all numbers of its state are right
    for (int i = 0; i < 32; i++)
        if (const int q = s->sq[i]; q < 64) {
            seen |= 1ull << q, bad += o.pc[q] != s->kind[i] + 1 + (i >> 4) * 8;
            for (int k = 0; k < net::GT; k++) bad += o.f[q][k] != s->f[i][N->at(k)] - (k < net::W ? slots::Bias1 : 0);
        }
    bad += seen != o.occ;
    const int full = net::checkFull(*Slow, o) + net::checkReused(*Slow, o), v = net::reusedOut(*Slow, o, stm);
    if (static int said = 0; (bad || full || v != score) && said++ < 5) fprintf(stderr, "net: %d mistakes in a state, %d in the older code, score %d instead of %d\n", bad, full, score, v);
    return bad + full + (v != score);
}
#endif
#else

int net_view(NetState* s) {
    setMirror(*s);
    return (s->mir[0] ? 2 : 0) + (s->mir[1] ? 1 : 0);
}
int net_distance(const NetState* a, const NetState* b) {
    return __builtin_popcountll(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(a->pc), _mm512_loadu_si512(b->pc)));
}
#if NET_WAVE // nothing is shared with an ancestor
void net_own(NetState*) {}
void net_keep(const NetState* s, NetState* k) {
    int q;
    memcpy(k->A, s->A, sizeof k->A);
    FORB(q, s->occ) memcpy(k->f[q], s->f[q], sizeof k->f[q]);
    memcpy((char*)k + offsetof(NetState, occ), (const char*)s + offsetof(NetState, occ), sizeof(NetState) - offsetof(NetState, occ));
}
#elif NET_NNUE // the same
void net_own(NetState*) {}
void net_keep(const NetState* s, NetState* k) { *k = *s; }
#else
template <int G, int D> static void ownRows(uint64_t occ, const i16* const* from, const i16** to, i16 (*rows)[D]) {
    int q;
    FORB(q, occ) {
        if (from[q] != rows[q]) net::copyRow<G>(rows[q], from[q]);
        to[q] = rows[q];
    }
}
void net_own(NetState* s) {
#if NET_SINGLE
    ownRows<net::GT / 32>(s->occ, s->fp, s->fp, s->f);
#elif NET_LOOPED
    if (s->yReady) // y has just been updated, else f
        ownRows<net::D / 32>(s->occ, s->yp, s->yp, s->y);
    else
        ownRows<net::GT / 32>(s->occ, s->fp, s->fp, s->f);
#else
    ownRows<4>(s->occ, s->yp, s->yp, s->y);
#endif
}
void net_keep(const NetState* s, NetState* k) {
    memcpy(k->A, s->A, sizeof k->A);
#if NET_SINGLE
    ownRows<net::GT / 32>(s->occ, s->fp, k->fp, k->f);
#elif NET_LOOPED
    if (s->yReady) ownRows<net::D / 32>(s->occ, s->yp, k->yp, k->y);
    ownRows<net::GT / 32>(s->occ, s->fp, k->fp, k->f);
    k->age = s->age;
#else
    ownRows<4>(s->occ, s->yp, k->yp, k->y);
#endif
    // the inputs and flags behind the rows
    memcpy((char*)k + offsetof(NetState, occ), (const char*)s + offsetof(NetState, occ), sizeof(NetState) - offsetof(NetState, occ));
}
#endif
#if NET_SINGLE
#if !NET_LINKS
// The sums that an update leaves for the next score belong to the state at one address. Forget them when that state is made again, or
// the score of a state that was rebuilt from scratch could be made with the sums of the position before.
static void forgetSums(const NetState* s) {
    if (net::Sums.of == s) net::Sums.of = nullptr;
}
#else
static void forgetSums(const NetState*) {}
#endif
void net_refresh(NetState* s) { forgetSums(s), net::refreshF(*N, *s); }
void net_update(const NetState* p, NetState* s, int) { forgetSums(s), net::updateF(*N, *p, *s, 0); }
int net_score(const NetState* s, int stm) { return net::reusedOut(*N, *s, stm); }
int net_check(const NetState* s) { return net::checkFull(*N, *s) + net::checkReused(*N, *s); }
#elif !NET_LOOPED
void net_refresh(NetState* s) { net::refresh(*N, *s); }
void net_update(const NetState* p, NetState* s, int) { net::update(*N, *p, *s); }
int net_score(const NetState* s, int stm) { return net::output(*N, *s, stm); }
int net_check(const NetState* s) { return net::check(*N, *s); }
#else
void net_refresh(NetState* s) { net::refreshF(*N, *s); }
void net_update(const NetState* p, NetState* s, int plies) { net::updateF(*N, *p, *s, plies); }
int net_score(const NetState* s, int stm) { return net::reusedOut(*N, *s, stm); }
int net_check(const NetState* s) { return net::checkFull(*N, *s) + net::checkReused(*N, *s); }
void net_refresh_y(NetState* s) { net::refreshY(*N, *s); }
void net_update_y(const NetState* p, NetState* s) { net::updateY(*N, *p, *s); }
int net_full(NetState* s, int stm, int keep) {
    const int v = net::fullOut(*N, *s, stm, keep ? s->f : nullptr);
    if (keep) {
        s->age = 0;
        for (int i = 0; i < 64; i++) s->fp[i] = s->f[i];
    }
    return v;
}
#endif
#endif // NET_SLOTS
