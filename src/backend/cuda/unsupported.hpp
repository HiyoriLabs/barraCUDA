#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the CUDA backend runs: the configurations of the sweep whose code
// compiles for the device (docs/DEVELOPING.md, "The sweep on both backends").

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "backend/cuda/mdia.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::backend::cuda {

// Why the CUDA backend cannot run SWCOMP with the settings in m, such as an
// option whose code only the CPU backend runs, or empty if it can.
std::string unsupported(const model::Modules& m);
// The same, giving dia the coefficients of the multiple DIA's lambdas
// (mdia.hpp), which it builds to check them, where m runs it and the backend
// can.
std::string unsupported(const model::Modules& m, std::vector<DiaCoefficients>& dia);

// Why it cannot run SWCOMP on computation's arrays with the settings in m:
// unsupported(m), or what those arrays hold at SWCOMP's start, which can
// change from one SWCOMP to the next. Empty if it can.
std::string unsupported(const model::Modules& m, const swan::Computation& computation);
// The same, giving dia the multiple DIA's coefficients, as
// unsupported(m, dia) does.
std::string unsupported(const model::Modules& m, const swan::Computation& computation,
                        std::vector<DiaCoefficients>& dia);

// The frequencies of CALC_LFACTOR's grid, extended to 10 Hz, in a run with
// ST6 or BABANIN wind input (IWIND 8) and m's frequencies, or -99 if 100 more
// do not get there.
int lfactor_frequencies(const model::Modules& m);

// Why the diagnostic device image (cuda_backend.hpp) cannot run SWCOMP with
// the settings in m, where unsupported(m) names nothing, or empty if it can.
// It runs only the options that its own cases verify, so an option that the
// normal image comes to run stays refused here until a case verifies it with
// the diagnostic image (diagnostic_unsupported.cpp). On an unstructured grid,
// the mesh diagnostic image runs the computation (vertex_sweep.hpp).
std::string diagnostic_unsupported(const model::Modules& m);

// What the sweep writes with the settings in m, by name, or empty if it
// writes nothing: from TEST level 10, for TRACE, to the ERRPTS file, or
// SIGIMPL's solver output, at every point; or else at test points, or
// SWTRCF's line at each point beside an obstacle of d'Angremond and Van der
// Meer. On an unstructured grid, test points count only where split_writes:
// elsewhere a test point's vertex writes only its own part of SWTSDA, which
// the host fetches before PLTSRC. The CUDA backend refuses such a computation,
// unless the split sweep runs it (split_admits) or the diagnostic image's
// serial mode does (DeviceImage::kSerial): its sweeps' points, or a mesh's
// vertices in the mesh diagnostic image, one at a time in SWAN's order, with
// the host replaying what they write.
std::string sweep_output(const model::Modules& m);

// Whether the CUDA backend's split sweep (cuda_backend.hpp) runs the
// computation in m, whose sweeps write only at test points and beside
// obstacles of d'Angremond and Van der Meer: below TEST level 10, without
// TRACE, the ERRPTS file or SIGIMPL's output, on a regular grid, as the split
// sweep has no path for an unstructured one. There, an audit of every write
// the device reaches (docs/DEVELOPING.md) found that a point writes only
// what it computes itself, or reads from upwind neighbours that both orders
// solve before it.
bool split_admits(const model::Modules& m);

// Whether, in the split sweep, the test points write during the sweep: from
// TEST level 5, SPROXY and SWLTA do, and SWTRCF's lines of a freeboard or a
// dam's transmission come at any level, near obstacles.
bool split_writes(const model::Modules& m);

// The grid indices of the points of the sweep call that the split sweep
// runs on their own, as they write during it: the test points, where
// split_writes, and the points whose link to an upwind neighbour crosses an
// obstacle of d'Angremond and Van der Meer, where SWTRCF writes its line.
// SWOMPU forms the links from CROSS as here. A point that turns out dry
// writes nothing, which costs only time.
std::vector<std::array<int, 2>> split_writers(const model::Modules& m, const swan::Computation& c,
                                              const swan::SweepCall& call);

// Why the CUDA backend cannot run the quasi-coherent model, or empty if it
// can: as SWMAIN is about to set it up with SWQCINIT (after false), or as
// SWCOMP is about to allocate its arrays and set up the plans of its
// transforms (after true).
std::string unsupported_quasi_coherent(const model::Modules& m, bool after);

// Why the CUDA backend cannot run the quasi-coherent model's scattering at
// the wet points of a computation whose depths DEP2 are dep2, which
// unsupported(m, computation) admits, or empty if it can: a sample of a
// point's coherent zone whose position on an input grid is not a number,
// which SVALQI would convert to an index; or, by depth (IQCM 1), a coherent
// zone that SWQCDFT transforms with a sample no deeper than 0. SWQCDFT,
// SWQCSCAT and the Wigner distribution make NaNs of those, whose bits a
// device doesn't reproduce.
std::string unsupported_coherent_zones(const model::Modules& m, std::span<const float> dep2);

// Why the CUDA backend cannot run the exact quadruplets (IQUAD 51 to 53) of
// a computation that unsupported(m) admits, whose depths DEP2 are dep2, or
// empty if it can: QUAD 51 or 52 with DEPMIN above deep water's 2000 m, where
// a sweep may call SWINTFXNL (swan::xnl_possible_caller).
std::string unsupported_exact_quadruplets(const model::Modules& m, std::span<const float> dep2);

// A device buffer's bytes now and after the backend's next allocations.
struct Allocation {
    const char* name = "";
    std::size_t now = 0;
    std::size_t next = 0;
};

// Why the device's free memory can't hold the backend's next allocations,
// beyond what it holds now (each buffer frees what it holds before it
// allocates more), naming those that grow and their bytes; or empty if it
// can.
std::string memory_shortfall(std::span<const Allocation> allocations, std::size_t free);

// Why free bytes of device memory can't hold the exact quadruplets' tables
// beyond what their buffers hold now, growth (memory_shortfall), followed by
// the files XNL_INIT left with depth[0..ndepth), which the prepare hook names
// when it refuses them; or empty if it can.
std::string xnl_tables_shortfall(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth, std::span<const Allocation> growth, std::size_t free);

}  // namespace barracuda::backend::cuda
