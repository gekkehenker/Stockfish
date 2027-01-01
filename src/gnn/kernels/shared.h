// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// One copy of the net in memory for all engines that play with the same one. Sixteen engines in a match otherwise fill the L3 cache of a
// processor with sixteen copies of the same weights. An engine first builds its own copy, so any doubt ends with that one in use.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace shared {
constexpr size_t Head = 4096; // before the data: a flag that says that they are complete
static uint64_t hash(const void* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n, x;
    for (size_t i = 0; i + 8 <= n; i += 8) memcpy(&x, (const char*)p + i, 8), h = (h ^ x) * 0xD6E8FEB86659FD93ull, h ^= h >> 32;
    return h;
}
struct Held { // what this engine uses now
    char* p = nullptr;
    size_t n = 0;
#ifdef _WIN32
    HANDLE file = nullptr;
    void drop() { // Windows removes the memory with the last engine
        if (p) UnmapViewOfFile(p);
        if (file) CloseHandle(file);
#else
    int file = -1;
    char name[64] = "";
    void drop() { // the last engine removes the memory
        if (p) munmap(p, n);
        if (file >= 0 && !flock(file, LOCK_EX | LOCK_NB)) shm_unlink(name);
        if (file >= 0) close(file);
#endif
        *this = Held();
    }
    bool take(const char* called, size_t bytes, bool& first) { // so many bytes under this name, zeros if first
        n = bytes;
#ifdef _WIN32
        file = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, DWORD(uint64_t(n) >> 32), DWORD(n), called);
        first = GetLastError() != ERROR_ALREADY_EXISTS;
        p = file ? (char*)MapViewOfFile(file, FILE_MAP_ALL_ACCESS, 0, 0, n) : nullptr;
#else
        snprintf(name, sizeof name, "/%s", called);
        file = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
        first = file >= 0;
        if (!first) file = shm_open(name, O_RDWR, 0600);
        if (file < 0) return false;
        flock(file, LOCK_SH);
        if (first && posix_fallocate(file, 0, n)) return false;
        for (int i = 0; lseek(file, 0, SEEK_END) < (off_t)n; i++) { // the first engine is still at it
            if (i > 200) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        void* q = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
        p = q == MAP_FAILED ? nullptr : (char*)q;
#endif
        return p;
    }
};
static Held Now;
// The common copy of these n bytes, or own itself. NET_PRIVATE=1 in the environment switches it off.
static const void* copy(const void* own, size_t n) {
    static const bool off = getenv("NET_PRIVATE"), last = !atexit([] { Now.drop(); });
    if (off || !last) return own;
    char name[48];
    snprintf(name, sizeof name, "sfnet-%016llx", (unsigned long long)hash(own, n));
    bool first = false, good;
    Held next;
    if ((good = next.take(name, Head + n, first))) {
        auto* done = reinterpret_cast<std::atomic<uint64_t>*>(next.p);
        if (first)
            memcpy(next.p + Head, own, n), done->store(1, std::memory_order_release);
        else
            for (int i = 0; good && !done->load(std::memory_order_acquire); i++)
                if (i > 200) good = false;
                else std::this_thread::sleep_for(std::chrono::milliseconds(5));
        good = good && !memcmp(next.p + Head, own, n);
    }
    Now.drop(); // the net before this one
    if (!good) return next.drop(), own;
    Now = next;
    return Now.p + Head;
}
} // namespace shared
