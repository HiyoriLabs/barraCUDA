#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the kernels of an unstructured grid's sweeps take (vertex_sweep.hpp):
// the host's side and the mesh images' side of their launches. Only the mesh
// images hold the kernels (vertex_kernels.cu, CMakeLists.txt), which the
// backend finds by these names, and launches with arguments of these types.

#include <array>
#include <cstddef>
#include <cstdint>

#include "backend/cuda/dia_sets.hpp"
#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/mesh.hpp"
#include "model/sweep.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::backend::cuda::vertex_kernels {

// The length of SWCOMP's WWINT, the indices of the quadruplets'
// interactions, and of WWAWG and WWSWG, their weights. RANGE4 writes a
// cell's range of directions into WWINT for SWSNL2, and MDIA's loop each
// lambda's into all three, so each block has copies of its own.
constexpr std::size_t kWwint = 24;
constexpr std::size_t kWwg = 8;

// A block of a level's launch is one warp, which runs one vertex.
constexpr unsigned int kLanes = 32;

// A word that no vertex writes: a quiet NaN as a float, and no index or count
// as an integer.
constexpr std::uint32_t kPoison = 0x7FA5A5A5U;

// Where SwanCompUnstruc's work arrays lie in a block's slot, with the sizes
// and bounds VertexWork gives them, and where its scalars lie. The terms that
// only ADDDIS reads have elements only in the mesh diagnostic image's slots,
// as only that image records them (model::kRecordAdddis).
struct SlotLayout {
    std::size_t bytes = 0;
    std::size_t scalars = 0;
    std::size_t cad = 0;
    std::size_t cas = 0;
    std::size_t cax = 0;
    std::size_t cay = 0;
    std::size_t cgo = 0;
    std::size_t kwave = 0;
    std::size_t dmw = 0;
    std::size_t idcmax = 0;
    std::size_t idcmin = 0;
    std::size_t iscmax = 0;
    std::size_t iscmin = 0;
    std::size_t anybin = 0;
    std::size_t amat = 0;
    std::size_t rhs = 0;
    std::size_t ac2old = 0;
    std::size_t dkdx = 0;
    std::size_t dkdy = 0;
    std::size_t anywnd = 0;
    std::size_t obredf = 0;
    std::size_t reflso = 0;
    std::size_t alimw = 0;
    std::size_t groww = 0;
    std::size_t anyblk = 0;
    std::size_t fbd = 0;
    std::size_t disc0 = 0;
    std::size_t disc1 = 0;
    std::size_t genc0 = 0;
    std::size_t genc1 = 0;
    std::size_t redc0 = 0;
    std::size_t redc1 = 0;
    std::size_t trac0 = 0;
    std::size_t trac1 = 0;
    std::size_t leakcf = 0;
    std::size_t ue = 0;
    std::size_t sa1 = 0;
    std::size_t sa2 = 0;
    std::size_t sfnl = 0;
    std::size_t da1c = 0;
    std::size_t da1p = 0;
    std::size_t da1m = 0;
    std::size_t da2c = 0;
    std::size_t da2p = 0;
    std::size_t da2m = 0;
    std::size_t dsnl = 0;
    std::size_t qtl1 = 0;
    std::size_t qtl2 = 0;
    std::array<fortran::Bounds, 1> idc_bounds{};
    std::array<fortran::Bounds, 3> amat_bounds{};
    std::array<fortran::Bounds, 2> rhs_bounds{};
    std::array<fortran::Bounds, 3> obredf_bounds{};
    std::array<fortran::Bounds, 2> reflso_bounds{};
    std::array<fortran::Bounds, 2> qtl1_bounds{};
    std::array<fortran::Bounds, 2> qtl2_bounds{};
};

// The variables of the module state that a vertex sets before it reads them,
// and leaves to the next: their 32-bit words in a Sweep, then VS(1:3) and
// TESTFL, and for each block, each one's last writer by its position in
// FLIST, -1 for none, with what it wrote.
struct Tracked {
    const int* words = nullptr;
    int count = 0;
    // TESTFL's byte in a Sweep.
    int testfl = 0;
    int* last = nullptr;
    std::uint32_t* value = nullptr;

    [[nodiscard]] BARRACUDA_HD int stride() const { return count + 4; }
};

// What a launch for one level runs on, all on the device.
struct LevelLaunch {
    model::Sweep* sweeps;
    std::byte* slots;
    SlotLayout layout;
    int* wwint;
    float* wwawg;
    float* wwswg;
    model::MeshView mesh;
    swan::Computation c;
    swan::VertexSweepCall call;
    const int* vertices;
    const int* positions;
    int count;
    Tracked tracked;
    int* inocnt;
    fortran::Io* io;
};

// The kernels, their names in the mesh images and their parameters' types,
// which vertex_kernels.cu checks its kernels have.
using Level = void(LevelLaunch);
using Exit = void(Tracked, int, model::Sweep*, int*);
using Replicate = void(model::Sweep*, const model::Sweep*);
using ReplicateWw = void(int*, float*, float*, const int*, const float*, const float*);
using SetDia = void(DiaTables);
using StartIteration = void(const model::Swcomm3*, swan::Computation, int);
using Tag = void(model::MeshView, float*, int);
inline constexpr const char* kLevel = "barracuda_vertex_level";
inline constexpr const char* kExit = "barracuda_vertex_exit";
inline constexpr const char* kReplicate = "barracuda_vertex_replicate";
inline constexpr const char* kReplicateWw = "barracuda_vertex_replicate_ww";
inline constexpr const char* kSetDia = "barracuda_vertex_set_dia";
inline constexpr const char* kStartIteration = "barracuda_vertex_start_iteration";
inline constexpr const char* kTag = "barracuda_vertex_tag";

}  // namespace barracuda::backend::cuda::vertex_kernels
