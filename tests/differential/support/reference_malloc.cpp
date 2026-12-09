// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "reference_malloc.hpp"

#include <atomic>
#include <cstddef>
#include <cstring>

namespace {

std::atomic<int> zeroing{0};

}  // namespace

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void* __real_malloc(std::size_t size);

// malloc of the objects that the test executable links, through
// --wrap=malloc.
void* __wrap_malloc(std::size_t size) {
    void* const p = __real_malloc(size);
    if (p != nullptr && zeroing.load(std::memory_order_relaxed) > 0) {
        std::memset(p, 0, size);
    }
    return p;
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
}

namespace barracuda::differential {

ZeroedAllocations::ZeroedAllocations() {
    zeroing.fetch_add(1, std::memory_order_relaxed);
}

ZeroedAllocations::~ZeroedAllocations() {
    zeroing.fetch_sub(1, std::memory_order_relaxed);
}

}  // namespace barracuda::differential
