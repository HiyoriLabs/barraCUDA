#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets on a device, the host's part, which the CUDA
// backend's hooks (solver/compute_backend.hpp) call around XNL_INIT: before
// it, whether a device can run them; after it, the tables of XNL_INIT's
// grids that the device's point routine reads (xnl_device.hpp,
// model/xnl_view.hpp), or why not. They read files, but write and delete
// none, and leave the module state as they found it.
//
// A device runs them with Q_SETCONFIG's defaults only, so not with a file
// xnl4v5.cfg, and only where SWAN's sweep reads each interaction grid from
// memory or its BQF file without making it again.

#include <cstdint>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/xnl_view.hpp"

namespace barracuda::swan {

// Before XNL_INIT, which will set up IQUAD 51 to 53 with depth, DEP2(2:MCGRD):
// why a device can't run them, or empty. caller says whether a sweep may
// call SWINTFXNL (solver/source.hpp). Refused are a file xnl4v5.cfg; so many
// frequencies, or with IQUAD 53 so deep a point, that XNL_INIT's integers
// overflow; a BQF file that XNL_INIT would read, as its header is the one it
// expects, but that doesn't hold an interaction grid of the settings with
// indices in bounds, which XNL_INIT reads unchecked, or that has a record in
// subrecords, which its reads would join; and, with a caller, IQUAD 53 with
// two depths whose grids share a BQF file but not their depth, S_DEPTH,
// which SWAN's sweep would make again.
std::string xnl_admission(const model::Modules& m, fortran::Io& io, const float* depth, int ndepth,
                          bool caller);

// The tables of a computation, which view() shows the device.
struct XnlTables {
    model::XnlSettings settings;
    int loci = 0;
    int classes = 0;
    int grids = 0;
    int mcgrd = 0;
    std::vector<float> q_sig;
    std::vector<float> q_ad;
    std::vector<float> grid;
    std::vector<model::XnlLocusRecord> records;
    std::vector<std::uint32_t> offsets;
    std::vector<int> class_of_point;
    std::vector<int> grid_of_point;

    [[nodiscard]] model::XnlView view() const;
};

// After XNL_INIT, which returned ierror for these depths: the tables of the
// computation, or why a device can't use them, such as a coefficient of a
// locus that isn't finite, which also names the files XNL_INIT has left.
// Without a caller, nothing.
std::string xnl_tables(model::Modules& m, fortran::Io& io, int ierror, const float* depth,
                       int ndepth, bool caller, XnlTables& tables);

// What a refusal after XNL_INIT, which got these depths, adds to its reason:
// that XNL_INIT has run, and the files it left in the working directory, its
// log, its print file, any error file and the grid files of its depths.
std::string xnl_files_left(const model::Modules& m, fortran::Io& io, const float* depth,
                           int ndepth);

}  // namespace barracuda::swan
