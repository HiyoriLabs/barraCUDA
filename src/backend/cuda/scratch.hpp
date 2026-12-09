#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The scratch of the warps that run the sweep on a device: memory for each
// warp's fortran::Automatic arrays (fortran/automatic.hpp), which it takes
// and gives back as a stack. The CUDA backend gives each warp of a launch an
// arena of the same size before it launches; the arenas sit one after another,
// in the order of the warps' indices in the launch.

#include <cstddef>

namespace barracuda::backend::cuda {

// Where the arenas are, one for each warp, and how far each lane has filled
// its warp's. Each lane keeps its own count of the same bytes, so no lane
// changes what another reads.
struct ScratchArenas {
    std::byte* base = nullptr;
    std::size_t bytes = 0;
    int count = 0;
    std::size_t* tops = nullptr;
};

// How far each lane of a warp has filled its warp's arena: the entries of
// tops each warp needs.
inline constexpr std::size_t kScratchTopsPerWarp = 32;

// The arenas of the next launches, for count warps: count of them, of bytes
// bytes each, from base, a device allocation, with count times
// kScratchTopsPerWarp counts in tops, another. Each starts empty.
ScratchArenas scratch_arenas(std::byte* base, std::size_t bytes, int count, std::size_t* tops);

// Gives arenas to the normal device image's next launches. The diagnostic
// image takes them through its kernel barracuda_set_scratch.
void set_scratch(const ScratchArenas& arenas);

}  // namespace barracuda::backend::cuda
