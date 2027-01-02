// Copyright (C) 2026-2027 gekkehenker
// This file is free software under the GNU Affero General Public License, version 3 (see src/gnn/LICENSE). It comes without any warranty.
// SPDX-License-Identifier: AGPL-3.0-only
/*
  Compact net files: the numbers of a net as the integers that the kernels calculate with, 8 bits for most of them, 16 or 32 for the
  others, instead of 32-bit floats. The file is about a seventh of the size and gives the same scores.

  A compact file starts with "PNC1" and the kind of the net, both of 4 bytes. Then follows one block after the other, in the order of the
  float file:
    int32 bytes per number: 1, 2 or 4 (signed integers), or 0 for a part of the net that is empty
    int32 n, the count of numbers
    int32 m, the count of scales, and m floats. Each scale is for the next n / m numbers.
      If m is negative: -m floats, each for the next k = n / -m numbers, and k more floats, one for every place among those
    the n integers. The number in the float file is integer / scale, or integer / (scale * scale of the place)
  All of it little-endian. The trainer writes these files (PairNetWriter in model/pairnet.py there).
*/

#ifndef GNN_COMPACT_H_INCLUDED
#define GNN_COMPACT_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace Compact {

constexpr char Magic[4] = {'P', 'N', 'C', '1'};

inline bool is_compact(const char* data, std::size_t bytes) {
    return bytes >= 8 && !std::memcmp(data, Magic, 4);
}

// The float file that a compact file stands for: the kind and the floats. Empty if the file is damaged
inline std::vector<char> expand(const char* data, std::size_t bytes) {
    constexpr std::size_t MaxNumbers = std::size_t(1) << 26;

    const char *      p = data + 4, *const end = data + bytes;
    std::vector<char> out(p, p + 4);
    p += 4;

    while (p < end)
    {
        std::int32_t head[3];
        if (std::size_t(end - p) < sizeof head)
            return {};
        std::memcpy(head, p, sizeof head), p += sizeof head;

        const std::int32_t size = head[0], n = head[1];
        const bool         places = head[2] < 0;  // with scales for the places in a row
        if ((size != 0 && size != 1 && size != 2 && size != 4) || n <= 0 || std::size_t(n) > MaxNumbers
            || out.size() / 4 + std::size_t(n) > MaxNumbers || head[2] < -n || head[2] > n
            || (size ? !head[2] || n % head[2] : head[2] != 0))
            return {};
        const std::int32_t m = places ? -head[2] : head[2], row = m ? n / m : 0;
        const std::size_t  before = (std::size_t(m) + std::size_t(places ? row : 0)) * 4;
        if (std::size_t(end - p) < before + std::size_t(n) * std::size_t(size))
            return {};

        const std::size_t start = out.size();
        out.resize(start + std::size_t(n) * 4);  // zeros
        if (!size)
            continue;

        const char *scales = p, *numbers = p + before;
        for (std::int32_t i = 0; i < n; i++)
        {
            float        scale, place = 1;
            std::int32_t x = 0;
            std::memcpy(&scale, scales + std::size_t(i / row) * 4, 4);
            if (places)
                std::memcpy(&place, scales + (std::size_t(m) + std::size_t(i % row)) * 4, 4);
            if (size == 1)
                x = std::int8_t(numbers[i]);
            else if (size == 2)
            {
                std::int16_t y;
                std::memcpy(&y, numbers + std::size_t(i) * 2, 2), x = y;
            }
            else
                std::memcpy(&x, numbers + std::size_t(i) * 4, 4);
            const float value = float(x) / (scale * place);
            std::memcpy(out.data() + start + std::size_t(i) * 4, &value, 4);
        }
        p = numbers + std::size_t(n) * std::size_t(size);
    }
    return out;
}

}  // namespace Compact

#endif  // #ifndef GNN_COMPACT_H_INCLUDED
