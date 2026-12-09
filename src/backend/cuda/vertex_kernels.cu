// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The kernels of an unstructured grid's sweeps (vertex_sweep.hpp), which only
// the mesh images hold (CMakeLists.txt): so that they can't change what the
// normal image's device link inlines into sweep_diagonal (docs/DEVELOPING.md).

#include "backend/cuda/vertex_kernels.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/hd.hpp"
#include "model/mesh.hpp"
#include "numerics/sandl.hpp"
#include "physics/fac4ww.hpp"
#include "solver/swanvertex.hpp"
#include "solver/vertex_iteration.hpp"

namespace barracuda::backend::cuda::vertex_kernels {
namespace {

// The mesh images' sets of the multiple DIA (dia_sets.hpp), which
// barracuda_vertex_set_dia sets at every sweep.
__device__ DiaTables g_dia;

}  // namespace
}  // namespace barracuda::backend::cuda::vertex_kernels

namespace barracuda::swan {

__device__ void load_dia_set(model::Sweep& m, int idia, float& xis, float& snlc1, float& dal1,
                             float& dal2, float& dal3, int* wwint_, float* wwawg_, float* wwswg_) {
    backend::cuda::load_dia_set_from(backend::cuda::vertex_kernels::g_dia, m, idia, xis, snlc1,
                                     dal1, dal2, dal3, wwint_, wwawg_, wwswg_);
}

#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
// SANDL's note of a Courant number over 10, which the diagnostic objects that
// the mesh diagnostic image shares call, and which only the diagnostic
// image's cuda_backend.cu defines: a stop here. No vertex reaches it, as
// SwanCompUnstruc runs no S&L.
__device__ void note_sandl_courant() {
    __trap();
}
#endif

}  // namespace barracuda::swan

namespace barracuda::backend::cuda::vertex_kernels {

namespace {

// The work arrays of the slot at slot, and its scalars, which each lane
// copies.
__device__ swan::VertexWorkView slot_view(std::byte* slot, const SlotLayout& l) {
    swan::VertexWorkView w;
    static_cast<swan::VertexScalars&>(w) =
        *reinterpret_cast<const swan::VertexScalars*>(slot + l.scalars);
    const auto reals = [slot](std::size_t at) { return reinterpret_cast<float*>(slot + at); };
    const auto integers = [slot](std::size_t at) { return reinterpret_cast<int*>(slot + at); };
    const auto logicals = [slot](std::size_t at) { return reinterpret_cast<bool*>(slot + at); };
    w.cad.address = reals(l.cad);
    w.cas.address = reals(l.cas);
    w.cax.address = reals(l.cax);
    w.cay.address = reals(l.cay);
    w.cgo.address = reals(l.cgo);
    w.kwave.address = reals(l.kwave);
    w.dmw.address = reals(l.dmw);
    w.idcmax = fortran::ArrayView<int, 1>(integers(l.idcmax), l.idc_bounds);
    w.idcmin = fortran::ArrayView<int, 1>(integers(l.idcmin), l.idc_bounds);
    w.iscmax.address = integers(l.iscmax);
    w.iscmin.address = integers(l.iscmin);
    w.anybin.address = logicals(l.anybin);
    w.amat = fortran::ArrayView<float, 3>(reals(l.amat), l.amat_bounds);
    w.rhs = fortran::ArrayView<float, 2>(reals(l.rhs), l.rhs_bounds);
    w.ac2old.address = reals(l.ac2old);
    w.dkdx.address = reals(l.dkdx);
    w.dkdy.address = reals(l.dkdy);
    w.anywnd.address = logicals(l.anywnd);
    w.obredf = fortran::ArrayView<float, 3>(reals(l.obredf), l.obredf_bounds);
    w.reflso = fortran::ArrayView<float, 2>(reals(l.reflso), l.reflso_bounds);
    w.alimw.address = reals(l.alimw);
    w.groww.address = logicals(l.groww);
    w.anyblk.address = logicals(l.anyblk);
    w.fbd.address = reals(l.fbd);
    if constexpr (model::kRecordAdddis) {
        w.disc0.address = reals(l.disc0);
        w.disc1.address = reals(l.disc1);
        w.genc0.address = reals(l.genc0);
        w.genc1.address = reals(l.genc1);
        w.redc0.address = reals(l.redc0);
        w.redc1.address = reals(l.redc1);
        w.trac0.address = reals(l.trac0);
        w.trac1.address = reals(l.trac1);
        w.leakcf.address = reals(l.leakcf);
    }
    w.ue.address = reals(l.ue);
    w.sa1.address = reals(l.sa1);
    w.sa2.address = reals(l.sa2);
    w.sfnl.address = reals(l.sfnl);
    w.da1c.address = reals(l.da1c);
    w.da1p.address = reals(l.da1p);
    w.da1m.address = reals(l.da1m);
    w.da2c.address = reals(l.da2c);
    w.da2p.address = reals(l.da2p);
    w.da2m.address = reals(l.da2m);
    w.dsnl.address = reals(l.dsnl);
    w.qtl1 = fortran::ArrayView<float, 2>(reals(l.qtl1), l.qtl1_bounds);
    w.qtl2 = fortran::ArrayView<float, 2>(reals(l.qtl2), l.qtl2_bounds);
    return w;
}

// Word k of a module state, whose words hold floats as well as integers:
// copied as bytes, which may alias any type.
__device__ std::uint32_t load_word(const model::Sweep& s, int k) {
    std::uint32_t word = 0;
    std::memcpy(&word, reinterpret_cast<const unsigned char*>(&s) + k * sizeof word, sizeof word);
    return word;
}

__device__ void store_word(model::Sweep& s, int k, std::uint32_t word) {
    std::memcpy(reinterpret_cast<unsigned char*>(&s) + k * sizeof word, &word, sizeof word);
}

// SwanCompUnstruc's work at vertex ivert, at position in FLIST, on block b:
// with its slot, module state and WWINT, and its record of what the vertex
// sets. The block's lanes run it together (fortran/concurrent.hpp).
__device__ void run_vertex(const LevelLaunch& l, std::size_t b, int ivert, int position) {
    model::Sweep& s = l.sweeps[b];
    std::byte* const slot = l.slots + b * l.layout.bytes;
    const Tracked& t = l.tracked;

    // What the vertex sets of the module state and of the block's stencil
    // (model/mesh.hpp), which its record shows: the poison where it sets
    // nothing.
    fortran::Fixed<int, model::Swcomm3::micmax>& vs = l.mesh.vs[b];
    fortran::do_concurrent(0, t.count - 1, [&](int k) { store_word(s, t.words[k], kPoison); });
    fortran::do_concurrent(1, 3, [&](int ic) { vs(ic) = static_cast<int>(kPoison); });

    swan::VertexWorkView w = slot_view(slot, l.layout);
    swan::Computation c = l.c;
    c.wwint = l.wwint + b * kWwint;
    c.wwawg = l.wwawg + b * kWwg;
    c.wwswg = l.wwswg + b * kWwg;
    int failed = 0;
    swan::swanvertex(s, *l.io, l.call, ivert, c, w, failed);
    fortran::sync_lanes();

    int* const last = t.last + b * static_cast<std::size_t>(t.stride());
    std::uint32_t* const value = t.value + b * static_cast<std::size_t>(t.stride());
    const auto note = [&](int k, std::uint32_t word) {
        if (word != kPoison && position > last[k]) {
            last[k] = position;
            value[k] = word;
        }
    };
    fortran::do_concurrent(0, t.count - 1, [&](int k) { note(k, load_word(s, t.words[k])); });
    if (fortran::lane() == 0) {
        for (int ic = 1; ic <= 3; ++ic) {
            note(t.count + ic - 1, static_cast<std::uint32_t>(vs(ic)));
        }
        if (l.mesh.active[ivert - 1] != 0) {
            note(t.count + 3, reinterpret_cast<const unsigned char*>(&s)[t.testfl]);
        }
        // The scalars, for the next vertex the block runs.
        *reinterpret_cast<swan::VertexScalars*>(slot + l.layout.scalars) = w;
        if (failed != 0) {
            atomicAdd(l.inocnt, failed);
        }
    }
    fortran::sync_lanes();
}

// A vertex of a MeshView, for tag_vertex.
class DeviceVertex {
public:
    BARRACUDA_HD DeviceVertex(const model::MeshView& g, int v) : g_(g), v_(v) {}
    [[nodiscard]] BARRACUDA_HD int noc() const { return g_.noc[v_ - 1]; }
    [[nodiscard]] BARRACUDA_HD bool active() const { return g_.active[v_ - 1] != 0; }
    [[nodiscard]] BARRACUDA_HD int cellid(int jc) const {
        return g_.cellid[model::DeviceMesh::around(v_, jc)];
    }
    [[nodiscard]] BARRACUDA_HD int& updated(int jc) const {
        return g_.updated[model::DeviceMesh::around(v_, jc)];
    }

private:
    const model::MeshView& g_;
    int v_;
};

}  // namespace

// The kernels have names with C linkage, by which the backend finds them in
// the image's library.

// The vertices of one level, a block each.
extern "C" __global__ void barracuda_vertex_level(LevelLaunch l) {
    const auto b = static_cast<std::size_t>(blockIdx.x);
    if (b < static_cast<std::size_t>(l.count)) {
        run_vertex(l, b, l.vertices[b], l.positions[b]);
    }
}

// After a sweep: each tracked variable as its last writer in FLIST's order
// left it, from the blocks' records, in master and vs; as it came where no
// vertex set it.
extern "C" __global__ void barracuda_vertex_exit(Tracked t, int blocks, model::Sweep* master,
                                                 int* vs) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= t.stride()) {
        return;
    }
    int best = -1;
    std::uint32_t word = 0;
    for (int b = 0; b < blocks; ++b) {
        const std::size_t at = static_cast<std::size_t>(b) * t.stride() + k;
        if (t.last[at] > best) {
            best = t.last[at];
            word = t.value[at];
        }
    }
    if (best < 0) {
        return;
    }
    if (k < t.count) {
        store_word(*master, t.words[k], word);
    } else if (k < t.count + 3) {
        vs[k - t.count] = static_cast<int>(word);
    } else {
        reinterpret_cast<unsigned char*>(master)[t.testfl] = static_cast<unsigned char>(word);
    }
}

// Each block's module state starts as the master copy.
extern "C" __global__ void barracuda_vertex_replicate(model::Sweep* slots,
                                                      const model::Sweep* master) {
    static_assert(sizeof(model::Sweep) % sizeof(std::uint64_t) == 0);
    constexpr std::size_t kWords = sizeof(model::Sweep) / sizeof(std::uint64_t);
    const auto* from = reinterpret_cast<const std::uint64_t*>(master);
    auto* to = reinterpret_cast<std::uint64_t*>(slots + blockIdx.x);
    for (std::size_t i = threadIdx.x; i < kWords; i += blockDim.x) {
        to[i] = from[i];
    }
}

// Each block's WWINT, WWAWG and WWSWG start as SwanCompUnstruc's.
extern "C" __global__ void barracuda_vertex_replicate_ww(int* wwint, float* wwawg, float* wwswg,
                                                         const int* wwint0, const float* wwawg0,
                                                         const float* wwswg0) {
    if (threadIdx.x < kWwint) {
        wwint[blockIdx.x * kWwint + threadIdx.x] = wwint0[threadIdx.x];
    }
    if (threadIdx.x < kWwg) {
        wwawg[blockIdx.x * kWwg + threadIdx.x] = wwawg0[threadIdx.x];
        wwswg[blockIdx.x * kWwg + threadIdx.x] = wwswg0[threadIdx.x];
    }
}

extern "C" __global__ void barracuda_vertex_set_dia(DiaTables tables) {
    g_dia = tables;
}

// The start of an iteration at every vertex (solver/vertex_iteration.hpp).
extern "C" __global__ void barracuda_vertex_start_iteration(const model::Swcomm3* c3,
                                                            swan::Computation c, int nverts) {
    const int ivert = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (ivert <= nverts) {
        swan::start_vertex_iteration(*c3, c, nverts, ivert);
    }
}

extern "C" __global__ void barracuda_vertex_tag(model::MeshView g, float* ac2, int spectrum) {
    const int ivert = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (ivert <= g.nverts) {
        swan::tag_vertex(DeviceVertex(g, ivert),
                         ac2 + static_cast<std::ptrdiff_t>(ivert - 1) * spectrum, spectrum);
    }
}

static_assert(std::is_same_v<decltype(barracuda_vertex_level), Level>);
static_assert(std::is_same_v<decltype(barracuda_vertex_exit), Exit>);
static_assert(std::is_same_v<decltype(barracuda_vertex_replicate), Replicate>);
static_assert(std::is_same_v<decltype(barracuda_vertex_replicate_ww), ReplicateWw>);
static_assert(std::is_same_v<decltype(barracuda_vertex_set_dia), SetDia>);
static_assert(std::is_same_v<decltype(barracuda_vertex_start_iteration), StartIteration>);
static_assert(std::is_same_v<decltype(barracuda_vertex_tag), Tag>);

}  // namespace barracuda::backend::cuda::vertex_kernels
