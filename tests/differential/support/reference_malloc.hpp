#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Zeroed memory for the reference's ALLOCATE statements. gfortran allocates
// an array with malloc and leaves its elements as malloc returns them, which
// in a test process that has freed memory before is whatever was there. The
// port's arrays start at zero. Some routines of SWAN leave elements of the
// arrays they allocate unset, and some write such elements to files, so a
// test that compares those arrays or files makes the reference's
// allocations zero while a ZeroedAllocations lives. The test executable
// links with --wrap=malloc, so every malloc its objects make, the
// reference's among them, goes through support/reference_malloc.cpp; malloc
// that libgfortran and libstdc++ make for themselves does not.

namespace barracuda::differential {

class ZeroedAllocations {
public:
    ZeroedAllocations();
    ZeroedAllocations(const ZeroedAllocations&) = delete;
    ZeroedAllocations(ZeroedAllocations&&) = delete;
    ZeroedAllocations& operator=(const ZeroedAllocations&) = delete;
    ZeroedAllocations& operator=(ZeroedAllocations&&) = delete;
    ~ZeroedAllocations();
};

}  // namespace barracuda::differential
