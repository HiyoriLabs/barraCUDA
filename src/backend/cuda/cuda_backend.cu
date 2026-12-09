// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend (cuda_backend.hpp).

#include "backend/cuda/cuda_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend/cuda/buffer.hpp"
#include "backend/cuda/dia_sets.hpp"
#include "backend/cuda/mdia.hpp"
#include "backend/cuda/ring.hpp"
#include "backend/cuda/scratch.hpp"
#include "backend/cuda/sweep_arrays.hpp"
#include "backend/cuda/unsupported.hpp"
#include "backend/cuda/vertex_sweep.hpp"
#include "backend/cuda/wave_cache.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/device_records.hpp"
#include "model/sweep.hpp"
#include "model/xnl_view.hpp"
#include "numerics/difpar.hpp"
#include "numerics/sandl.hpp"
#include "numerics/setupp.hpp"
#include "numerics/swandiffpar.hpp"
#include "physics/fac4ww.hpp"
#include "physics/range4.hpp"
#include "physics/swbipm.hpp"
#include "physics/xnl_tables.hpp"
#include "solver/host_iteration.hpp"
#include "solver/iteration.hpp"
#include "solver/saccur.hpp"
#include "solver/source.hpp"
#include "solver/swompu.hpp"
#include "solver/swstpc.hpp"

namespace barracuda {

namespace {

// Where SANDL notes a Courant number over 10 in the sweep's launches: in the
// normal image a flag, and in the diagnostic image one for each block,
// which barracuda_sweep_diagonal turns into the point's place in SWAN's
// order.
__device__ int* g_courant = nullptr;

// The sets of the multiple DIA (dia_sets.hpp) in the normal image, which the
// backend sets by symbol, or in the diagnostic image, through
// barracuda_set_dia.
__device__ backend::cuda::DiaTables g_dia;

}  // namespace

namespace swan {

__device__ void note_sandl_courant() {
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
    // The serial mode records the warning where SWAN gives it, among the
    // sweep's writes (ring.hpp).
    if (fortran::records::courant()) {
        return;
    }
    g_courant[blockIdx.x] = 1;
#else
    atomicOr(g_courant, 1);
#endif
}

__device__ void load_dia_set(model::Sweep& m, int idia, float& xis, float& snlc1, float& dal1,
                             float& dal2, float& dal3, int* wwint_, float* wwawg_, float* wwswg_) {
    backend::cuda::load_dia_set_from(g_dia, m, idia, xis, snlc1, dal1, dal2, dal3, wwint_, wwawg_,
                                     wwswg_);
}

}  // namespace swan

}  // namespace barracuda

namespace barracuda::backend::cuda {

void sizes_overflow() {
    throw std::runtime_error(
        "the CUDA backend cannot run this computation: its arrays' sizes "
        "overflow. Run with --backend cpu.");
}

namespace {

// Refuses the backend's next allocations if they exceed the device's free
// memory (memory_shortfall). Another process may allocate meanwhile, so an
// allocation can still fail, which Buffer reports.
void check_memory(std::span<const Allocation> allocations) {
    std::size_t free = 0;
    std::size_t total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    if (const std::string why = memory_shortfall(allocations, free); !why.empty()) {
        throw std::runtime_error("the CUDA backend cannot run this computation: it needs " + why +
                                 ". Run with --backend cpu.");
    }
}

// Whether the computation runs S&L, whose old time level a device reads
// from the old depths' cache (wave_cache.hpp), and whose warning of a
// Courant number over 10 the host gives after a sweep.
bool runs_sandl(const model::Modules& m) {
    return m.swcomm4.propsc == 3 && m.swcomm3.nstatc > 0;
}

}  // namespace

// A block of barracuda_sweep_diagonal is one warp, which runs one point.
constexpr int kThreadsPerBlock = 32;

// The element counts of SWOMPU's work arrays at one point, as the CPU backend
// allocates them, and the bytes of the arena of its Automatic arrays.
struct Shape {
    std::size_t spectral_stencil = 0;  // CAX, CAY, CAS, CAD
    std::size_t stencil = 0;  // CGO, KWAVE, DMW, CGO1
    std::size_t swmatr = 0;
    std::size_t lswmat = 0;
    std::size_t spectrum = 0;  // ALIMW, GROWW, REFLSO
    std::size_t msc = 0;  // IDCMIN, IDCMAX
    std::size_t mdc = 0;  // ISCMIN, ISCMAX, ANYWND
    std::size_t quad = 0;  // UE, SA1, SA2, SFNL
    std::size_t dia = 0;  // DA1C to DA2M, DSNL
    std::size_t qtl1 = 0;
    std::size_t qtl2 = 0;
    std::size_t obredf = 0;
    std::size_t fbd = 0;
    std::size_t scratch = 0;
};

// The element counts of the quasi-coherent model's arrays at one point: CFT,
// RFT and SFT over the coherent region, WFT, SIGFT and CGFT with IQCM 1, UXFT
// and UYFT with a current. The sweep finds them through model::qc_work
// (State::sweep_arrays), so the launches, which take a Shape, don't carry
// them.
struct QcShape {
    std::size_t region = 0;
    std::size_t wft = 0;
    std::size_t sigft = 0;
    std::size_t uxft = 0;
};

namespace {

// An Automatic's bytes in the arena, which rounds each to 16 (scratch.cu),
// checked.
std::size_t rounded(std::size_t bytes) {
    return plus(bytes, 15) / 16 * 16;
}

// The quasi-coherent model's arrays, which SWCOMP allocates for its
// scattering alone, with IQCM > 0 (swancom1.ftn:1302).
QcShape qc_shape_of(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    QcShape s;
    if (c3.iqcm > 0) {
        const std::size_t ncoz = count(q.ncoz);
        s.region = times(ncoz, ncoz);
        s.wft = count(q.lenwft);
        s.sigft = c3.iqcm == 1 ? times(s.region, count(c3.msc)) : 0;
        s.uxft = c3.icur == 1 ? s.region : 0;
    }
    return s;
}

Shape shape_of(const model::Modules& m, const std::vector<DiaCoefficients>& dia) {
    const auto& c3 = m.swcomm3;
    const std::size_t mdc = count(c3.mdc);
    const std::size_t msc = count(c3.msc);
    const std::size_t micmax = model::Swcomm3::micmax;
    const std::size_t quad =
        times(count(c3.msc4ma - c3.msc4mi + 1), count(c3.mdc4ma - c3.mdc4mi + 1));
    const std::size_t msc4d = count(m.m_snl3.msc4d);
    Shape s;
    s.spectrum = times(mdc, msc);
    s.spectral_stencil = times(s.spectrum, micmax);
    s.stencil = times(msc, micmax);
    s.swmatr = times(s.spectrum, count(c3.mswmatr));
    s.lswmat = times(s.spectrum, count(c3.mlswmat));
    s.msc = msc;
    s.mdc = mdc;
    s.quad = c3.iquad >= 1 ? quad : 0;
    s.dia = c3.iquad == 1 ? quad : 0;
    if (c3.itriad == 1 || c3.itriad == 11) {
        s.qtl2 = times(msc, 2);
    } else if (c3.itriad == 2 || c3.itriad == 3) {
        s.qtl1 = times(msc4d, 2);
        s.qtl2 = times(msc4d, 4);
    } else if (c3.itriad == 5) {
        s.qtl1 = times(msc4d, 2);
        s.qtl2 = times(msc4d, 2);
    }
    s.obredf = times(s.spectrum, 2);
    s.fbd = c3.ibrag > 1 ? times(mdc, s.spectrum) : 0;
    // The Automatic arrays a point holds at once: at most six spectra and a
    // few arrays over frequency or direction.
    s.scratch =
        plus(times(plus(times(8, s.spectrum), times(16, plus(msc, mdc))), sizeof(float)), 64 * 16);
    // Unless ST6's wind input holds more: SWIND_DBYB two spectra and three
    // arrays over frequency, and on the frequencies CALC_LFACTOR extends to
    // 10 Hz, CALC_LFACTOR a spectrum and four arrays, CALC_TAU_TOTAL a
    // spectrum and two. SWOMPU and SOURCE hold none of their own then.
    const auto floats = [](std::size_t n) { return rounded(times(n, sizeof(float))); };
    if (c3.iwind == 8) {
        const std::size_t nf = count(lfactor_frequencies(m));
        const std::size_t wind = plus(plus(times(2, floats(s.spectrum)), times(3, floats(msc))),
                                      plus(times(2, floats(times(mdc, nf))), times(6, floats(nf))));
        s.scratch = std::max(s.scratch, wind);
    }
    // Or its whitecapping, SWCAP8 four arrays over frequency and CALC_SDS
    // eight, or its swell dissipation, SSWELL_ZIEGER a spectrum and four
    // arrays, more than SSWELL_ARDHUIN's spectrum or SSWELL_ROGERS's array.
    if (c3.iwcap == 8) {
        const std::size_t whitecapping = times(12, floats(msc));
        const std::size_t swell = plus(floats(s.spectrum), times(4, floats(msc)));
        s.scratch = std::max({s.scratch, whitecapping, swell});
    }
    // Or the triads': SWLTA two arrays over frequency and two spectra on
    // MSC + ISP1(2) and MSC + ISP1(3) frequencies, SWFTIM two arrays over
    // frequency and two spectra, SWDNCTA three spectra.
    const auto& s3 = m.m_snl3;
    if (c3.itriad == 1 || c3.itriad == 11) {
        const std::size_t lta =
            plus(times(2, floats(msc)), plus(floats(times(mdc, count(c3.msc + s3.isp1(2)))),
                                             floats(times(mdc, count(c3.msc + s3.isp1(3))))));
        s.scratch = std::max(s.scratch, lta);
    } else if (c3.itriad == 2 || c3.itriad == 3) {
        s.scratch = std::max(s.scratch, plus(times(2, floats(msc)), times(2, floats(s.spectrum))));
    } else if (c3.itriad == 5 && !s3.tcoll) {
        s.scratch = std::max(s.scratch, times(3, floats(s.spectrum)));
    }
    // Or MDIA's: SWSNL4 four arrays over MSC4MI:MSC4MA and MDC4MI:MDC4MA,
    // which FAC4WW sizes for each lambda.
    for (const DiaCoefficients& d : dia) {
        const std::size_t grid =
            times(count(d.msc4ma - d.msc4mi + 1), count(d.mdc4ma - d.mdc4mi + 1));
        s.scratch = std::max(s.scratch, times(4, floats(grid)));
    }
    // Or the exact quadruplets' point routine (physics/xnl_device.hpp), which
    // SOURCE calls holding none: six arrays over the spectrum, one over
    // frequency and one over the lanes of the point's warp.
    if (c3.iquad >= 51 && c3.iquad <= 53) {
        const std::size_t xnl =
            plus(plus(times(6, floats(s.spectrum)), floats(msc)), floats(count(kThreadsPerBlock)));
        s.scratch = std::max(s.scratch, xnl);
    }
    // QCSOURCE, which SWOMPU calls with IQCM > 0 or GEN4 (swancom1.ftn:3589),
    // so with GEN4 and a negative SCAT too, holds W, DWDX and DWDY on top of
    // what SWOMPU holds.
    const auto& q = m.swanqcm;
    const std::size_t wave_numbers = times(times(count(q.mkxc), count(q.mkyc)), sizeof(float));
    if (c3.iqcm > 0 || c3.igen == 4) {
        s.scratch =
            plus(s.scratch, plus(rounded(times(wave_numbers, 5)), times(2, rounded(wave_numbers))));
    }
    // Its scattering, with IQCM > 0 alone: on top of W, DWDX and DWDY the
    // largest of SWQCSCAT's ARR and of SWQCDFT's depths and flags over the
    // coherent region with QC_SPECTRUM's temporary.
    if (c3.iqcm > 0) {
        const std::size_t points = qc_shape_of(m).region;
        const std::size_t region = times(points, sizeof(float));
        s.scratch =
            plus(s.scratch, std::max(rounded(wave_numbers),
                                     plus(times(2, rounded(region)), rounded(times(points, 16)))));
    }
    return s;
}

}  // namespace

// The length of SWCOMP's WWINT, the indices of the quadruplets' interactions,
// and of WWAWG and WWSWG, their weights. RANGE4 writes the point's range of
// directions into WWINT for SWSNL2, and MDIA's loop each lambda's into all
// three, so each warp has its own copies.
constexpr std::size_t kWwint = 24;
constexpr std::size_t kWwg = 8;

// SWOMPU's work arrays for all the warps: warp w's start at w times their
// element counts in the Shape.
struct Work {
    float* cax;
    float* cay;
    float* cas;
    float* cad;
    float* cgo;
    float* cgo1;
    float* kwave;
    float* dmw;
    float* swmatr;
    bool* lswmat;
    float* alimw;
    bool* groww;
    int* idcmin;
    int* idcmax;
    int* iscmin;
    int* iscmax;
    float* ue;
    float* sa1;
    float* sa2;
    float* sfnl;
    float* da1c;
    float* da1p;
    float* da1m;
    float* da2c;
    float* da2p;
    float* da2m;
    float* dsnl;
    float* qtl1;
    float* qtl2;
    bool* anywnd;
    float* obredf;
    float* reflso;
    float* fbd;
    int* wwint;
    float* wwawg;
    float* wwswg;
};

// What a launch for one diagonal runs on, all on the device.
struct Launch {
    model::Sweep* sweeps;
    Work work;
    Shape shape;
    swan::Computation c;
    int iter;
    int swpdir;
    int ksx;
    int ksy;
    float ddx;
    float ddy;
    float dt;
    const swan::SweepPoint* points;
    int count;
    int* inocnt;
    fortran::Io* io;
    // In the diagnostic image, the points' places in SWAN's order, and where
    // the lowest of those over SANDL's Courant limit goes, or null.
    const int* ordinals;
    int* courant_lowest;
};

// The diagnostic image's CAX1 and CAY1 for S&L, one pair of spectral stencils
// for each slot, which the normal image doesn't need (StencilVelocities).
struct OldVelocities {
    float* cax1 = nullptr;
    float* cay1 = nullptr;
};

#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
namespace {
__device__ OldVelocities g_old_velocities;
}  // namespace

// The diagnostic image's state of S&L, which the normal image's is set by
// symbol: CAX1 and CAY1, and where SANDL notes a Courant number over 10.
extern "C" __global__ void barracuda_set_old_velocities(OldVelocities velocities) {
    g_old_velocities = velocities;
}
extern "C" __global__ void barracuda_set_courant(int* courant) {
    g_courant = courant;
}

// The diagnostic image's sets of the multiple DIA, which the normal image's
// are set by symbol.
extern "C" __global__ void barracuda_set_dia(DiaTables tables) {
    g_dia = tables;
}
#endif

// The kernels have names with C linkage, by which the backend finds the
// diagnostic image's (cudaLibraryGetKernel).

// SWOMPU at the points of one diagonal, a warp each: each block is one warp.
// Its lanes run SWOMPU together, sharing out its DO CONCURRENT loops
// (fortran/concurrent.hpp). The diagnostic image's serial mode launches it
// for each point, on one thread, and the split sweep for each point that
// writes.
extern "C" __global__ void barracuda_sweep_diagonal(Launch l) {
    const auto t = static_cast<std::size_t>(blockIdx.x);
    if (t >= static_cast<std::size_t>(l.count)) {
        return;
    }
    const swan::SweepPoint p = l.points[t];
    const Work& w = l.work;
    const Shape& s = l.shape;
    const auto mine = [t](auto* base, std::size_t n) { return base + t * n; };
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
    // CAX1 and CAY1, the old time level's velocities at the stencil for S&L,
    // which the diagnostic image makes as the host does, in its own arrays
    // (barracuda_set_old_velocities), or none.
    const auto old = [&](float* base) {
        return base != nullptr ? mine(base, s.spectral_stencil) : nullptr;
    };
#endif
    swan::Computation c = l.c;
    int inocnt = 0;
    swan::swompu(
        l.sweeps[t], *l.io, l.swpdir, l.ksx, l.ksy, p.ix, p.iy, l.ddx, l.ddy, l.dt, c.snlc1, c.dal1,
        c.dal2, c.dal3, c.xis, c.swtsda, inocnt, c.ac2, c.compda, c.spcdir, c.spcsig, c.xytst,
        l.iter, mine(w.cgo, s.stencil), mine(w.cax, s.spectral_stencil),
        mine(w.cay, s.spectral_stencil), mine(w.cas, s.spectral_stencil),
        mine(w.cad, s.spectral_stencil), mine(w.swmatr, s.swmatr), mine(w.lswmat, s.lswmat),
        mine(w.kwave, s.stencil), mine(w.dmw, s.stencil), mine(w.alimw, s.spectrum),
        mine(w.groww, s.spectrum), mine(w.ue, s.quad), mine(w.sa1, s.quad), mine(w.sa2, s.quad),
        mine(w.da1c, s.dia), mine(w.da1p, s.dia), mine(w.da1m, s.dia), mine(w.da2c, s.dia),
        mine(w.da2p, s.dia), mine(w.da2m, s.dia), mine(w.sfnl, s.quad), mine(w.dsnl, s.dia),
        c.memnl4, mine(w.qtl1, s.qtl1), mine(w.qtl2, s.qtl2), mine(w.idcmin, s.msc),
        mine(w.idcmax, s.msc), mine(w.wwint, kWwint), mine(w.wwawg, kWwg), mine(w.wwswg, kWwg),
        mine(w.iscmin, s.mdc), mine(w.iscmax, s.mdc), mine(w.anywnd, s.mdc), c.ac1, c.it, c.xcgrid,
        c.ycgrid, c.kgrpnt, c.cross, mine(w.obredf, s.obredf), mine(w.reflso, s.spectrum),
        mine(w.fbd, s.fbd), c.membrg,
        // The quasi-coherent model's arrays, SIGFT to WSAVD, MEMQCM and MEMQCB,
        // which QCSOURCE takes from model::qc_work (State::sweep_arrays) at
        // the warp's slot t, so that SWOMPU keeps no pointer to them live
        // across SOURCE.
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, c.islmin, c.nflim, c.nrscal, c.memsina, c.memsinb,
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
        old(g_old_velocities.cax1), old(g_old_velocities.cay1));
#else
        nullptr, nullptr BARRACUDA_ON_DEVICE(, mine(w.cgo1, s.stencil)));
#endif
    if (inocnt != 0 && fortran::lane() == 0) {
        atomicAdd(l.inocnt, inocnt);
    }
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
    // SANDL's note of a Courant number over 10 at the point
    // (note_sandl_courant), which the host warns of in SWAN's order.
    if (l.courant_lowest != nullptr && fortran::lane() == 0 && g_courant[t] != 0) {
        g_courant[t] = 0;
        atomicMin(l.courant_lowest, l.ordinals[t]);
    }
#endif
}

// The threads of a block of the kernels that run a step at every grid point.
constexpr int kPointThreads = 128;

// Each warp's copy of the module state starts as the master copy.
extern "C" __global__ void barracuda_replicate(model::Sweep* slots, const model::Sweep* master) {
    static_assert(sizeof(model::Sweep) % sizeof(std::uint64_t) == 0);
    constexpr std::size_t kWords = sizeof(model::Sweep) / sizeof(std::uint64_t);
    const auto* from = reinterpret_cast<const std::uint64_t*>(master);
    auto* to = reinterpret_cast<std::uint64_t*>(slots + blockIdx.x);
    for (std::size_t i = threadIdx.x; i < kWords; i += blockDim.x) {
        to[i] = from[i];
    }
}

// Each warp's copies of WWINT, WWAWG and WWSWG start as SWCOMP's.
extern "C" __global__ void barracuda_replicate_ww(Work w, const int* wwint, const float* wwawg,
                                                  const float* wwswg) {
    const auto slot = static_cast<std::size_t>(blockIdx.x);
    for (std::size_t i = threadIdx.x; i < kWwint; i += blockDim.x) {
        w.wwint[slot * kWwint + i] = wwint[i];
    }
    for (std::size_t i = threadIdx.x; i < kWwg; i += blockDim.x) {
        w.wwawg[slot * kWwg + i] = wwawg[i];
        w.wwswg[slot * kWwg + i] = wwswg[i];
    }
}

// SWCOMP's start of an iteration, a thread for each grid point.
extern "C" __global__ void barracuda_start_iteration_points(const model::Swcomm3* c3, int itest,
                                                            swan::Computation c) {
    const int ip = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (ip <= c3->mcgrd) {
        swan::start_iteration(*c3, itest, c, ip);
    }
}

// What the kernels of the stopping criteria run on, all on the device but io,
// which no supported run writes.
struct Criterion {
    model::Sweep* m;
    fortran::Io* io;
    swan::Convergence c;
    const float* dep2;
    float* delhs;
    float* deltm;
    const float* spcsig;
    const float* ac2;
    const int* kgrpnt;
    const int* xytst;
    swan::CriterionRange r;
    // The wet points and the converged points.
    int* counts;
};

namespace {

// The grid point (ix, iy) of this thread, and its index, if any.
__device__ bool point_of(const Criterion& a, int& ix, int& iy, int& indx) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int nx = a.r.ix2 - a.r.ix1 + 1;
    const int ny = a.r.iy2 - a.r.iy1 + 1;
    if (nx <= 0 || ny <= 0 || k >= nx * ny) {
        return false;
    }
    ix = a.r.ix1 + k / ny;
    iy = a.r.iy1 + k % ny;
    const auto& c3 = a.m->swcomm3;
    indx = fortran::ArrayView<const int, 2>(a.kgrpnt, {c3.mxc, c3.myc})(ix, iy);
    return true;
}

}  // namespace

// SWSTPC's three loops at each point: each step reads and writes its own
// point's values only. The exception points, which share index 1, are
// barracuda_swstpc_dummy's.
extern "C" __global__ void barracuda_swstpc_points(Criterion a) {
    int ix = 0;
    int iy = 0;
    int indx = 0;
    if (!point_of(a, ix, iy, indx) || indx == 1) {
        return;
    }
    const model::Swcomm3& c3 = a.m->swcomm3;
    int wet = swan::swstpc_keep(c3, a.c, a.dep2, indx) ? 1 : 0;
    wet += swan::swstpc_moments(c3, a.c, a.dep2, a.spcsig, a.ac2, indx);
    bool lhead = true;
    const bool converged = swan::swstpc_converged(*a.m, *a.io, a.c, a.dep2, a.delhs, a.deltm,
                                                  a.xytst, ix, iy, indx, lhead);
    if (wet != 0) {
        atomicAdd(&a.counts[0], wet);
    }
    if (converged) {
        atomicAdd(&a.counts[1], 1);
    }
}

// SWSTPC at the exception points, on one thread: each is an occurrence of
// index 1, the dummy grid point, which SWSTPC's loops take in SWAN's order
// (swstpc_occurrences).
extern "C" __global__ void barracuda_swstpc_dummy(Criterion a, int occurrences) {
    const swan::Occurrences counts = swan::swstpc_occurrences(
        *a.m, *a.io, a.c, a.dep2, a.spcsig, a.ac2, a.delhs, a.deltm, a.xytst, 1, occurrences);
    a.counts[0] += counts.wet;
    a.counts[1] += counts.converged;
}

// SACCUR's first two loops at each point. The exception points, which share
// index 1, are barracuda_saccur_dummy's.
extern "C" __global__ void barracuda_saccur_points(Criterion a) {
    int ix = 0;
    int iy = 0;
    int indx = 0;
    if (point_of(a, ix, iy, indx) && indx != 1) {
        const model::Swcomm3& c3 = a.m->swcomm3;
        swan::saccur_keep(c3, a.c, a.dep2, indx);
        swan::saccur_moments(c3, a.c, a.dep2, a.spcsig, a.ac2, indx);
    }
}

// SACCUR's first two loops at the exception points, on one thread.
extern "C" __global__ void barracuda_saccur_dummy(Criterion a, int occurrences) {
    swan::saccur_occurrences_moments(a.m->swcomm3, a.c, a.dep2, a.spcsig, a.ac2, 1, occurrences);
}

// SACCUR's sums over the points, on one thread, in SWAN's order.
extern "C" __global__ void barracuda_saccur_sum(Criterion a, swan::SaccurSums* sums) {
    *sums = swan::saccur_sums(a.m->swcomm3, a.c, a.dep2, a.kgrpnt, a.r);
}

// SACCUR's last loop at each point but the exception points.
extern "C" __global__ void barracuda_saccur_converged_points(Criterion a, swan::SaccurSums means) {
    int ix = 0;
    int iy = 0;
    int indx = 0;
    if (!point_of(a, ix, iy, indx) || indx == 1) {
        return;
    }
    swan::SaccurChanges changes;
    if (swan::saccur_converged(*a.m, *a.io, a.c, a.dep2, a.delhs, a.deltm, a.xytst, ix, iy, indx,
                               means, changes)) {
        atomicAdd(&a.counts[1], 1);
    }
}

// SACCUR's last loop at the exception points, on one thread.
extern "C" __global__ void barracuda_saccur_dummy_converged(Criterion a, swan::SaccurSums means,
                                                            int occurrences) {
    a.counts[1] += swan::saccur_occurrences_converged(*a.m, *a.io, a.c, a.dep2, a.delhs, a.deltm,
                                                      a.xytst, 1, means, occurrences);
}

namespace {

// The exception points in the stopping criteria's range: each is an
// occurrence of index 1 in SWSTPC's and SACCUR's loops, which the dummy
// kernels run for all of them.
int exception_points(const model::Swcomm3& c3, const int* kgrpnt_, const swan::CriterionRange& r) {
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    int n = 0;
    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            n += kgrpnt(ix, iy) == 1 ? 1 : 0;
        }
    }
    return n;
}

// Whether a sweep visits an exception point, whose index is 1, the dummy
// grid point's.
bool visits_exception_point(std::span<const swan::SweepPoint> sweep,
                            const fortran::ArrayView<const int, 2>& kgrpnt) {
    return std::any_of(sweep.begin(), sweep.end(),
                       [&](const swan::SweepPoint& p) { return kgrpnt(p.ix, p.iy) <= 1; });
}

// A sweep's points in the order the device runs them: by diagonal, and in
// each diagonal the quiet points before the writers, the points that write
// in the split sweep (split_writers), each in SWAN's order. With each
// point's place in SWAN's order. SWCOMP gives the same points for a sweep
// direction at every iteration.
struct Order {
    struct Diagonal {
        std::size_t first = 0;
        std::size_t writers = 0;  // the first writer, or last
        std::size_t last = 0;
    };
    std::vector<swan::SweepPoint> given;
    std::vector<std::array<int, 2>> given_writers;
    std::vector<swan::SweepPoint> host_points;
    std::vector<int> host_ordinals;
    Buffer<swan::SweepPoint> points{"a sweep's order of points"};
    Buffer<int> ordinals{"a sweep's places of points in SWAN's order"};
    std::vector<Diagonal> diagonals;
    // The most quiet points of one diagonal, and whether any point writes.
    int longest = 0;
    bool has_writers = false;
    // Whether the sweep visits an exception point, whose index is 1, the
    // dummy grid point's.
    bool exceptions = false;

    void set(std::span<const swan::SweepPoint> sweep,
             const fortran::ArrayView<const int, 2>& kgrpnt,
             std::span<const std::array<int, 2>> writers) {
        if (std::equal(sweep.begin(), sweep.end(), given.begin(), given.end()) &&
            std::equal(writers.begin(), writers.end(), given_writers.begin(),
                       given_writers.end())) {
            return;
        }
        given.assign(sweep.begin(), sweep.end());
        given_writers.assign(writers.begin(), writers.end());
        exceptions = visits_exception_point(sweep, kgrpnt);
        const auto writes = [&](int k) {
            const swan::SweepPoint& p = sweep[static_cast<std::size_t>(k)];
            return std::any_of(writers.begin(), writers.end(), [&](const std::array<int, 2>& w) {
                return w[0] == p.ix && w[1] == p.iy;
            });
        };
        std::vector<int> index(sweep.size());
        std::iota(index.begin(), index.end(), 0);
        std::stable_sort(index.begin(), index.end(), [&](int a, int b) {
            const int da = sweep[static_cast<std::size_t>(a)].diagonal;
            const int db = sweep[static_cast<std::size_t>(b)].diagonal;
            return da != db ? da < db : !writes(a) && writes(b);
        });
        host_points.clear();
        host_ordinals = index;
        for (const int k : index) {
            host_points.push_back(sweep[static_cast<std::size_t>(k)]);
        }
        diagonals.clear();
        longest = 0;
        has_writers = false;
        for (std::size_t first = 0; first < index.size();) {
            Diagonal d{.first = first, .writers = first, .last = first};
            while (d.last < index.size() &&
                   host_points[d.last].diagonal == host_points[first].diagonal) {
                if (!writes(index[d.last])) {
                    d.writers = d.last + 1;
                }
                ++d.last;
            }
            diagonals.push_back(d);
            longest = std::max(longest, static_cast<int>(d.writers - d.first));
            has_writers = has_writers || d.writers < d.last;
            first = d.last;
        }
        const std::array<Allocation, 2> growth{points.allocation(host_points.size()),
                                               ordinals.allocation(host_ordinals.size())};
        check_memory(growth);
        points.upload(host_points.data(), host_points.size());
        ordinals.upload(host_ordinals.data(), host_ordinals.size());
    }

    // The slot that runs the point at place ordinal in SWAN's order: its
    // place in its diagonal's quiet points, or writer_slot for a writer.
    [[nodiscard]] int slot_of(std::size_t ordinal, int writer_slot) const {
        const auto at = static_cast<std::size_t>(
            std::find(host_ordinals.begin(), host_ordinals.end(), static_cast<int>(ordinal)) -
            host_ordinals.begin());
        for (const Diagonal& d : diagonals) {
            if (at < d.last) {
                return at >= d.writers ? writer_slot : static_cast<int>(at - d.first);
            }
        }
        return 0;
    }
};

// The kernels of a device image: the normal image's, which the program
// links, or the diagnostic image's, from its library.
struct Kernels {
    const void* sweep_diagonal = nullptr;
    const void* replicate = nullptr;
    const void* replicate_ww = nullptr;
    const void* start_iteration_points = nullptr;
    const void* swstpc_points = nullptr;
    const void* swstpc_dummy = nullptr;
    const void* saccur_points = nullptr;
    const void* saccur_dummy = nullptr;
    const void* saccur_sum = nullptr;
    const void* saccur_converged_points = nullptr;
    const void* saccur_dummy_converged = nullptr;
    // The diagnostic image's barracuda_set_scratch (scratch.cu). The normal
    // image's scratch is set by its symbol (set_scratch).
    const void* set_scratch = nullptr;
    // The diagnostic image's setters of its state of S&L.
    const void* set_old_velocities = nullptr;
    const void* set_courant = nullptr;
    // The ring that the diagnostic image's serial mode and the split sweep's
    // writers write to (ring.cu).
    const void* set_ring = nullptr;
    // The diagnostic image's barracuda_set_sweep_arrays (sweep_arrays.cu).
    // The normal image's arrays are set by their symbol (set_sweep_arrays).
    const void* set_sweep_arrays = nullptr;
    // The diagnostic image's barracuda_set_dia. The normal image's sets of
    // the multiple DIA are set by their symbol, g_dia.
    const void* set_dia = nullptr;
};

template <typename Kernel>
const void* address(Kernel* kernel) {
    return reinterpret_cast<const void*>(kernel);
}

Kernels normal_kernels() {
    return {.sweep_diagonal = address(barracuda_sweep_diagonal),
            .replicate = address(barracuda_replicate),
            .replicate_ww = address(barracuda_replicate_ww),
            .start_iteration_points = address(barracuda_start_iteration_points),
            .swstpc_points = address(barracuda_swstpc_points),
            .swstpc_dummy = address(barracuda_swstpc_dummy),
            .saccur_points = address(barracuda_saccur_points),
            .saccur_dummy = address(barracuda_saccur_dummy),
            .saccur_sum = address(barracuda_saccur_sum),
            .saccur_converged_points = address(barracuda_saccur_converged_points),
            .saccur_dummy_converged = address(barracuda_saccur_dummy_converged)};
}

}  // namespace

// The diagnostic image's fatbinary, which diagnostic_image.S embeds in the
// programs that run it (CMakeLists.txt), and null in the others.
extern "C" __attribute__((weak)) const unsigned char barracuda_diagnostic_image[];

namespace {

// The diagnostic image, loaded as a library of the CUDA runtime, with device
// state of its own.
class DiagnosticImage {
public:
    DiagnosticImage() {
        if (barracuda_diagnostic_image == nullptr) {
            throw std::runtime_error(
                "the CUDA backend: this program has no diagnostic image "
                "(BARRACUDA_DIAGNOSTIC_IMAGE)");
        }
        check(cudaLibraryLoadData(&library_, barracuda_diagnostic_image, nullptr, nullptr, 0,
                                  nullptr, nullptr, 0),
              "loading the diagnostic image");
        kernels_ = {.sweep_diagonal = kernel("barracuda_sweep_diagonal"),
                    .replicate = kernel("barracuda_replicate"),
                    .replicate_ww = kernel("barracuda_replicate_ww"),
                    .start_iteration_points = kernel("barracuda_start_iteration_points"),
                    .swstpc_points = kernel("barracuda_swstpc_points"),
                    .swstpc_dummy = kernel("barracuda_swstpc_dummy"),
                    .saccur_points = kernel("barracuda_saccur_points"),
                    .saccur_dummy = kernel("barracuda_saccur_dummy"),
                    .saccur_sum = kernel("barracuda_saccur_sum"),
                    .saccur_converged_points = kernel("barracuda_saccur_converged_points"),
                    .saccur_dummy_converged = kernel("barracuda_saccur_dummy_converged"),
                    .set_scratch = kernel("barracuda_set_scratch"),
                    .set_old_velocities = kernel("barracuda_set_old_velocities"),
                    .set_courant = kernel("barracuda_set_courant"),
                    .set_ring = kernel("barracuda_set_ring"),
                    .set_sweep_arrays = kernel("barracuda_set_sweep_arrays"),
                    .set_dia = kernel("barracuda_set_dia")};
    }
    DiagnosticImage(const DiagnosticImage&) = delete;
    DiagnosticImage& operator=(const DiagnosticImage&) = delete;
    DiagnosticImage(DiagnosticImage&&) = delete;
    DiagnosticImage& operator=(DiagnosticImage&&) = delete;
    ~DiagnosticImage() { (void)cudaLibraryUnload(library_); }

    [[nodiscard]] const Kernels& kernels() const { return kernels_; }

private:
    [[nodiscard]] const void* kernel(const char* name) const {
        cudaKernel_t found = nullptr;
        check(cudaLibraryGetKernel(&found, library_, name), name);
        return reinterpret_cast<const void*>(found);
    }

    cudaLibrary_t library_ = nullptr;
    Kernels kernels_;
};

// The bytes of the ring of the serial mode and the split sweep's writers.
constexpr std::size_t kRingBytes = std::size_t{1} << 24;

// No point's place in SWAN's order: the diagnostic image's Courant note,
// cleared.
constexpr int kNoPoint = std::numeric_limits<int>::max();

constexpr const char* kSweepStopped =
    "a sweep stopped on the device: it reached code only the CPU runs, or ran out of scratch";

// Launches the diagnostic image's kernel, which takes argument, on one
// thread.
template <typename Argument>
void launch_once(const void* kernel, Argument argument) {
    std::array<void*, 1> pointers{&argument};
    check(cudaLaunchKernel(kernel, dim3(1), dim3(1), pointers.data(), 0, nullptr), "launch");
}

// Launches kernel, of either image, on blocks of threads with args, as
// signature, the normal image's kernel of the same name, takes them.
template <typename... Params, typename... Args>
void launch(void (*signature)(Params...), const void* kernel, unsigned int blocks,
            unsigned int threads, Args&&... args) {
    (void)signature;
    std::tuple<std::remove_cvref_t<Params>...> values(std::forward<Args>(args)...);
    std::apply(
        [&](auto&... value) {
            std::array<void*, sizeof...(Params)> pointers{static_cast<void*>(&value)...};
            check(
                cudaLaunchKernel(kernel, dim3(blocks), dim3(threads), pointers.data(), 0, nullptr),
                "launch");
        },
        values);
}

}  // namespace

struct CudaBackend::State {
    int device = 0;
    // Which images run the computations; the diagnostic image, once one has
    // needed it; whether this computation runs it, or on a mesh the mesh
    // diagnostic image (vertex_sweep.hpp); and its image's kernels.
    DeviceImage choice = DeviceImage::kFastest;
    std::unique_ptr<DiagnosticImage> image;
    bool diagnostic = false;
    Kernels kernels;
    // Whether this computation runs in the diagnostic image's serial mode; its
    // work set, which it zeroes once; the points of its sweep; and the ring
    // and the records of the sweep's writes, traces and messages.
    bool serial = false;
    // Whether this computation runs the split sweep (split_admits): the
    // points of each diagonal at once, a warp each, as the recording mode
    // does, but each point that writes (split_writers) on its own, on one
    // thread with the ring attached, as in the serial mode. Like the serial
    // mode, it keeps SWCOMP's arrays on the host between its sweeps
    // (on_host).
    bool split = false;
    bool on_host = false;
    bool work_zeroed = false;
    Buffer<swan::SweepPoint> serial_points{"the serial mode's points of a sweep"};
    std::unique_ptr<Ring> ring;
    std::vector<unsigned char> records;
    Shape shape;
    QcShape qc_shape;
    int slots = 0;
    swan::Computation host;
    swan::Computation on_device;
    // The exception points in the stopping criteria's range.
    int exception_points = 0;

    // A copy of the sweep's module state, the work arrays and the scratch,
    // for each warp, and the master copy they start from.
    Buffer<model::Sweep> master{"the module state"};
    Buffer<model::Sweep> sweeps{"the warps' module state"};
    Buffer<model::Swcomm3> swcomm3{"SWCOMM3"};
    Buffer<float> cax{"CAX"}, cay{"CAY"}, cas{"CAS"}, cad{"CAD"}, cgo{"CGO"}, cgo1{"CGO1"};
    Buffer<float> kwave{"KWAVE"}, dmw{"DMW"}, swmatr{"SWMATR"}, alimw{"ALIMW"};
    Buffer<float> ue{"UE"}, sa1{"SA1"}, sa2{"SA2"}, sfnl{"SFNL"}, da1c{"DA1C"}, da1p{"DA1P"};
    Buffer<float> da1m{"DA1M"}, da2c{"DA2C"}, da2p{"DA2P"}, da2m{"DA2M"}, dsnl{"DSNL"};
    Buffer<float> qtl1{"QTL1"}, qtl2{"QTL2"}, obredf{"OBREDF"}, reflso{"REFLSO"}, fbd{"FBD"};
    Buffer<bool> lswmat{"LSWMAT"}, groww{"GROWW"}, anywnd{"ANYWND"};
    Buffer<int> idcmin{"IDCMIN"}, idcmax{"IDCMAX"}, iscmin{"ISCMIN"}, iscmax{"ISCMAX"};
    Buffer<int> warp_wwint{"the warps' WWINT"};
    Buffer<float> warp_wwawg{"the warps' WWAWG"}, warp_wwswg{"the warps' WWSWG"};
    Buffer<float> sigft{"SIGFT"}, cgft{"CGFT"};
    Buffer<std::complex<float>> uxft{"UXFT"}, uyft{"UYFT"};
    Buffer<std::complex<double>> cft{"CFT"};
    Buffer<double> rft{"RFT"}, sft{"SFT"}, wft{"WFT"};
    Buffer<std::byte> scratch{"the warps' scratch"};
    Buffer<std::size_t> scratch_tops{"the counts of the warps' scratch"};

    // SWCOMP's arrays, which stay here from start to fetch. The host steps
    // between the sweeps read the host's AC2, which is current from start
    // until a sweep.
    Buffer<float> ac1{"AC1"}, ac2{"AC2"}, compda{"COMPDA"}, spcdir{"SPCDIR"}, spcsig{"SPCSIG"};
    Buffer<float> xcgrid{"XCGRID"}, ycgrid{"YCGRID"}, swtsda{"SWTSDA"};
    bool ac2_on_host = true;
    // Whether the host's SWTSDA is the computation's: from fetch() to a mesh's
    // next sweep, which takes it back, as PLTSRC's spectra change it between
    // a stationary computation's iterations. A regular grid's test points run
    // on the host (sweep_output).
    bool swtsda_on_host = false;
    Buffer<float> memnl4{"MEMNL4"}, membrg{"MEMBRG"}, memqcm{"MEMQCM"}, memqcb{"MEMQCB"};
    Buffer<float> memsina{"MEMSINA"}, memsinb{"MEMSINB"}, wwawg{"WWAWG"}, wwswg{"WWSWG"};
    Buffer<float> hsacc0{"HSACC0"}, hsacc1{"HSACC1"}, hsacc2{"HSACC2"}, sacc0{"SACC0"};
    Buffer<float> sacc1{"SACC1"}, sacc2{"SACC2"}, hsdifc{"HSDIFC"}, tmdifc{"TMDIFC"};
    Buffer<int> xytst{"XYTST"}, kgrpnt{"KGRPNT"}, cross{"CROSS"}, islmin{"ISLMIN"};
    Buffer<int> nflim{"NFLIM"}, nrscal{"NRSCAL"}, wwint{"WWINT"};
    // The quasi-coherent model's: the plan of its transforms, which CFFT2I
    // made, and the zeros of SIGFT, CGFT, UXFT and UYFT where nothing writes
    // them (model::QcWork).
    Buffer<double> wsave{"WSAVE"};
    Buffer<float> qc_zeros{"the zeros of the quasi-coherent model's transforms"};

    // The module arrays the sweep reads, which no supported run changes
    // during SWCOMP but BPHTMP, which SINTGRL writes for De Wit's biphase,
    // and DIFPAR's, which diffraction_parameters uploads again.
    Buffer<float> sigpow{"SIGPOW"}, af11{"AF11"}, cnl4_1{"CNL4_1"}, cnl4_2{"CNL4_2"};
    Buffer<float> lambda{"LAMBDA"}, bphtmp{"BPHTMP"}, qtri1{"QTRI1"}, qtri2{"QTRI2"};
    Buffer<float> difparam{"DIFPARAM"}, difpardx{"DIFPARDX"}, difpardy{"DIFPARDY"};
    Buffer<float> layh{"LAYH"}, vegdil{"VEGDIL"}, vegdrl{"VEGDRL"}, vegnsl{"VEGNSL"};
    Buffer<float> fb{"FB"}, fbdxy{"FBDXY"};
    Buffer<float> depth{"DEPTH"}, wlevl{"WLEVL"}, uxb{"UXB"}, uyb{"UYB"};
    Buffer<float> kx{"KX"}, ky{"KY"}, xpsc{"XPSC"}, xpd{"XPD"}, ypd{"YPD"}, kxd{"KXD"}, kyd{"KYD"};
    // M_OBSTA's list of obstacles, whose arrays are in obstacle_values.
    Buffer<model::ObstacleView> obstacles{"the obstacles"};
    Buffer<float> obstacle_values{"the obstacles' arrays"};
    // SwanIEM's EBIG, which an obstacle reflects with surf beat's bound waves.
    Buffer<float> ebig{"EBIG"};

    // Where the host keeps BPHTMP, once the computation smooths De Wit's
    // biphase.
    float* host_bphtmp = nullptr;

    // For the multiple DIA, FAC4WW's results for each lambda, their AF11, and
    // whether a point of the sweep ran SOURCE's loop over the lambdas.
    bool mdia = false;
    Buffer<DiaSet> dia_sets{"the multiple DIA's sets"};
    Buffer<float> dia_af11{"the multiple DIA's AF11"};
    Buffer<int> dia_ran{"whether a point ran the multiple DIA"};

    // The exact quadruplets' tables (physics/xnl_tables.hpp), which the
    // prepare hook makes after XNL_INIT, and their view, which the sweep reads
    // through model::xnl. The hook gets no depths: XNL_INIT's come from the
    // admission hook, with whether a sweep may call SWINTFXNL.
    Buffer<float> xnl_q_sig{"Q_SIG"}, xnl_q_ad{"Q_AD"};
    Buffer<float> xnl_grids{"the exact quadruplets' spectral grids"};
    Buffer<model::XnlLocusRecord> xnl_records{"the exact quadruplets' loci"};
    Buffer<std::uint32_t> xnl_offsets{"the offsets of the exact quadruplets' loci"};
    Buffer<int> xnl_class_of_point{"the exact quadruplets' interaction grids of the points"};
    Buffer<int> xnl_grid_of_point{"the exact quadruplets' spectral grids of the points"};
    model::XnlView xnl;
    std::vector<float> xnl_depths;
    bool xnl_caller = false;

    // The wave numbers and group velocities at every grid point, with mud
    // the mud's dissipation rates (wave_cache.hpp), from the first sweep of
    // SWCOMP and of each iteration after set-up changed the depths, and for
    // S&L the old depths' group velocities.
    Buffer<float> kwaveg{"the wave cache's wave numbers"};
    Buffer<float> cgog{"the wave cache's group velocities"};
    Buffer<float> cgo1g{"the wave cache's old group velocities"};
    Buffer<float> dmwg{"the wave cache's dissipation by mud"};
    bool waves_set = false;
    // Whether a point of the sweep met a Courant number over 10 in SANDL: in
    // the normal image a flag, and in the diagnostic one the lowest place in
    // SWAN's order of such a point, or kNoPoint, from each block's flag.
    Buffer<int> courant{"SANDL's Courant number"};
    Buffer<int> courant_blocks{"the warps' notes of SANDL's Courant number"};
    // Whether the diagnostic image runs S&L, and its CAX1 and CAY1 for each
    // warp.
    bool old_velocities = false;
    Buffer<float> cax1{"CAX1"}, cay1{"CAY1"};

    // The order of each sweep direction's points.
    std::array<Order, 4> orders;

    // On an unstructured grid: SwanCompUnstruc's URMSTOP, the sweeps, and
    // COMPDA's size and its columns of the stopping criteria, which the host
    // computes and fetch() leaves as they are.
    bool mesh = false;
    Buffer<float> urmstop{"URMSTOP"};
    std::unique_ptr<VertexSweeps> vertices;
    int points = 0;
    int mcmvar = 0;
    int jdhs = 0;
    int jdtm = 0;
    std::vector<float> compda_fetched;
    // SWOMPU's count of points where SIP did not converge; the stopping
    // criteria's counts and SACCUR's sums.
    Buffer<int> inocnt{"the count of points where SIP did not converge"};
    Buffer<int> counts{"the stopping criteria's counts"};
    Buffer<swan::SaccurSums> sums{"SACCUR's sums"};

    // Each warp's buffers, with their element counts for n warps.
    template <typename Each>
    void each_slot_buffer(std::size_t n, Each&& each) {
        const Shape& s = shape;
        each(sweeps, n);
        each(courant_blocks, n);
        for (Buffer<float>* b : {&cax, &cay, &cas, &cad}) {
            each(*b, times(n, s.spectral_stencil));
        }
        for (Buffer<float>* b : {&cgo, &kwave, &dmw, &cgo1}) {
            each(*b, times(n, s.stencil));
        }
        for (Buffer<float>* b : {&cax1, &cay1}) {
            each(*b, old_velocities ? times(n, s.spectral_stencil) : 0);
        }
        each(swmatr, times(n, s.swmatr));
        each(lswmat, times(n, s.lswmat));
        each(alimw, times(n, s.spectrum));
        each(groww, times(n, s.spectrum));
        each(reflso, times(n, s.spectrum));
        each(idcmin, times(n, s.msc));
        each(idcmax, times(n, s.msc));
        each(iscmin, times(n, s.mdc));
        each(iscmax, times(n, s.mdc));
        each(anywnd, times(n, s.mdc));
        for (Buffer<float>* b : {&ue, &sa1, &sa2, &sfnl}) {
            each(*b, times(n, s.quad));
        }
        for (Buffer<float>* b : {&da1c, &da1p, &da1m, &da2c, &da2p, &da2m, &dsnl}) {
            each(*b, times(n, s.dia));
        }
        each(qtl1, times(n, s.qtl1));
        each(qtl2, times(n, s.qtl2));
        each(obredf, times(n, s.obredf));
        each(fbd, times(n, s.fbd));
        each(warp_wwint, times(n, kWwint));
        each(warp_wwawg, times(n, kWwg));
        each(warp_wwswg, times(n, kWwg));
        const QcShape& q = qc_shape;
        each(sigft, times(n, q.sigft));
        each(cgft, times(n, q.sigft));
        each(uxft, times(n, q.uxft));
        each(uyft, times(n, q.uxft));
        each(cft, times(n, q.region));
        each(rft, times(n, q.region));
        each(sft, times(n, q.region));
        each(wft, times(n, q.wft));
        each(scratch, times(n, s.scratch));
        each(scratch_tops, times(n, kScratchTopsPerWarp));
    }

    // Room for slots warps, if the device has it.
    void reserve(int wanted) {
        if (wanted <= slots) {
            return;
        }
        const auto n = static_cast<std::size_t>(wanted);
        std::vector<Allocation> growth;
        each_slot_buffer(n, [&](const auto& buffer, std::size_t size) {
            growth.push_back(buffer.allocation(size));
        });
        check_memory(growth);
        slots = wanted;
        each_slot_buffer(n, [](auto& buffer, std::size_t size) { buffer.resize(size); });
        // Each block's flag of a Courant number over 10, clear.
        courant_blocks.zero();
        // SPROSD sets only the directions of the sweep, while DSPHER changes
        // every bin of the centre's CAD and SWCAP's whitecapping on an
        // opposing current reads every direction of its CAS, so the others
        // start zero, as the CPU backend's do.
        for (Buffer<float>* b : {&cas, &cad}) {
            b->zero();
        }
        // Zero, as the CPU backend's are, should SANDL read a velocity that
        // SPROXY didn't make.
        for (Buffer<float>* b : {&cax1, &cay1}) {
            b->zero();
        }
        // SOURCE zeroes only the coefficients' slots that the processes add
        // to, so the others must start zero.
        swmatr.zero();
        // SOLMT1 reads the bins that STRSSB marks blocked, which only SIGEXPL
        // with a frequency shift sets. With FIL, or SIGEXPL without a shift,
        // they stay false for the whole computation, as in the CPU backend's
        // array, which a computation allocates zeroed.
        lswmat.zero();
        // SWCOMP zeroes the quadruplets' work arrays at its start, and SWSNL8
        // reads elements of them that it never sets. Every element a point
        // reads it either sets first or no point sets, so each warp's start
        // zero for each computation, and again when the warps grow.
        for (Buffer<float>* b :
             {&ue, &sa1, &sa2, &sfnl, &da1c, &da1p, &da1m, &da2c, &da2p, &da2m, &dsnl}) {
            b->zero();
        }
    }

    // Zeroes the work set, as the CPU backend's starts.
    void zero_work() {
        for (Buffer<float>* b :
             {&cax,   &cay,  &cas,  &cad,  &cgo,  &cgo1,   &kwave,  &dmw,  &swmatr,
              &alimw, &ue,   &sa1,  &sa2,  &sfnl, &da1c,   &da1p,   &da1m, &da2c,
              &da2p,  &da2m, &dsnl, &qtl1, &qtl2, &obredf, &reflso, &fbd}) {
            b->zero();
        }
        for (Buffer<bool>* b : {&lswmat, &groww, &anywnd}) {
            b->zero();
        }
        for (Buffer<int>* b : {&idcmin, &idcmax, &iscmin, &iscmax}) {
            b->zero();
        }
    }

    // SWOMPU clears the dummy grid point's (index 1) action density and wave
    // height at every exception point. A diagonal's blocks run at once, so on
    // a device SWOMPU leaves index 1 alone, and every way of running a sweep
    // clears it here, once, before the points of a sweep that visits an
    // exception point: the state SWAN's first exception point leaves.
    void clear_dummy_point(const model::Swcomm3& c3) {
        check(cudaMemsetAsync(ac2.get(), 0, count(c3.mdc) * count(c3.msc) * sizeof(float)),
              "cudaMemsetAsync");
        check(cudaMemsetAsync(compda.get() + static_cast<std::size_t>(c3.jhs - 1) * count(c3.mcgrd),
                              0, sizeof(float)),
              "cudaMemsetAsync");
    }

    // SWCOMP's arrays that a sweep changes, to the device from the host, which
    // holds them between the serial mode's sweeps, and back.
    void copy_changing_in() {
        const swan::Computation& h = host;
        ac2.copy_in(h.ac2);
        compda.copy_in(h.compda);
        swtsda.copy_in(h.swtsda);
        memnl4.copy_in(h.memnl4);
        membrg.copy_in(h.membrg);
        memqcm.copy_in(h.memqcm);
        memqcb.copy_in(h.memqcb);
        memsina.copy_in(h.memsina);
        memsinb.copy_in(h.memsinb);
        islmin.copy_in(h.islmin);
        nflim.copy_in(h.nflim);
        nrscal.copy_in(h.nrscal);
    }
    void copy_changing_out() const {
        const swan::Computation& h = host;
        ac2.download(h.ac2);
        compda.download(h.compda);
        swtsda.download(h.swtsda);
        memnl4.download(h.memnl4);
        membrg.download(h.membrg);
        memqcm.download(h.memqcm);
        memqcb.download(h.memqcb);
        memsina.download(h.memsina);
        memsinb.download(h.memsinb);
        islmin.download(h.islmin);
        nflim.download(h.nflim);
        nrscal.download(h.nrscal);
    }

    // A sweep in the serial mode: a launch of the sweep's kernel for each
    // point, on one thread, in SWAN's order, whose writes, traces and
    // messages the host drains from the ring while they run and replays
    // after the sweep's module state. The launches go in batches, so that
    // the host never waits to launch while the device waits for room in the
    // ring.
    void sweep_serially(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
                        int& not_converged) {
        copy_changing_in();
        const model::Swcomm3& c3 = m.swcomm3;
        if (visits_exception_point(
                call.points, fortran::ArrayView<const int, 2>(host.kgrpnt, {c3.mxc, c3.myc}))) {
            clear_dummy_point(c3);
        }
        reserve(1);
        if (!work_zeroed) {
            zero_work();
            work_zeroed = true;
        }
        set_master(m);
        launch(barracuda_replicate, kernels.replicate, 1, kPointThreads, sweeps.get(),
               master.get());
        launch(barracuda_replicate_ww, kernels.replicate_ww, 1, kThreadsPerBlock, work(),
               wwint.get(), wwawg.get(), wwswg.get());
        inocnt.zero();
        launch_once(kernels.set_scratch,
                    scratch_arenas(scratch.get(), shape.scratch, 1, scratch_tops.get()));
        launch_once(kernels.set_ring, ring->view());
        launch_once(kernels.set_sweep_arrays, sweep_arrays(m));
        launch_once(kernels.set_old_velocities,
                    OldVelocities{.cax1 = cax1.get(), .cay1 = cay1.get()});
        if (mdia) {
            set_dia_tables();
        }
        const std::array<Allocation, 1> growth{serial_points.allocation(call.points.size())};
        check_memory(growth);
        serial_points.upload(call.points.data(), call.points.size());
        Launch serially{.sweeps = sweeps.get(),
                        .work = work(),
                        .shape = shape,
                        .c = on_device,
                        .iter = call.iter,
                        .swpdir = call.swpdir,
                        .ksx = call.ksx,
                        .ksy = call.ksy,
                        .ddx = call.ddx,
                        .ddy = call.ddy,
                        .dt = static_cast<float>(m.timecomm.dt),
                        .points = nullptr,
                        .count = 1,
                        .inocnt = inocnt.get(),
                        .io = &io,
                        .ordinals = nullptr,
                        .courant_lowest = nullptr};
        records.clear();
        constexpr std::size_t kBatch = 64;
        const std::size_t n = call.points.size();
        for (std::size_t first = 0; first < n; first += kBatch) {
            for (std::size_t i = first; i < std::min(n, first + kBatch); ++i) {
                serially.points = serial_points.get() + i;
                launch(barracuda_sweep_diagonal, kernels.sweep_diagonal, 1, 1, serially);
            }
            // A point that stops the device, as a guard where SWAN is
            // undefined stops it, leaves its message in the ring: PRINT gets
            // what the sweep wrote before the run stops.
            if (!ring->drain_until_done(records)) {
                replay(records, m, io);
                check(cudaDeviceSynchronize(), kSweepStopped);
            }
        }
        check(cudaDeviceSynchronize(), kSweepStopped);
        ring->drain(records);

        int count = 0;
        inocnt.download(&count);
        not_converged += count;
        model::Sweep last;
        check(cudaMemcpy(&last, sweeps.get(), sizeof last, cudaMemcpyDeviceToHost),
              "copy from the device");
        model::store(m, last);
        if (mdia) {
            leave_dia_state(m, io);
        }
        replay(records, m, io);
        copy_changing_out();
    }

    // A sweep in the split mode: the points of each diagonal at once, a warp
    // each, then each of the diagonal's writers on its own, on one thread
    // with the ring attached, as in the serial mode. The quiet points write
    // nothing, so they run without the ring, where a write stops the device.
    // After the sweep's module state, the host replays each writer's records
    // in SWAN's order, with SANDL's warning at the first point over its limit
    // if that is a quiet one.
    void sweep_split(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
                     int& not_converged) {
        copy_changing_in();
        const model::Swcomm3& c3 = m.swcomm3;
        Order& order = orders.at(static_cast<std::size_t>(call.swpdir - 1));
        order.set(call.points, fortran::ArrayView<const int, 2>(host.kgrpnt, {c3.mxc, c3.myc}),
                  split_writers(m, host, call));
        if (order.exceptions) {
            clear_dummy_point(c3);
        }
        if (order.has_writers && !ring) {
            ring = std::make_unique<Ring>(kRingBytes);
        }
        // The writers' copy of the module state, after the quiet points'.
        const int writer_slot = order.longest;
        reserve(writer_slot + 1);
        set_master(m);
        const auto all = static_cast<unsigned int>(slots);
        launch(barracuda_replicate, kernels.replicate, all, kPointThreads, sweeps.get(),
               master.get());
        launch(barracuda_replicate_ww, kernels.replicate_ww, all, kThreadsPerBlock, work(),
               wwint.get(), wwawg.get(), wwswg.get());
        inocnt.zero();
        launch_once(kernels.set_scratch,
                    scratch_arenas(scratch.get(), shape.scratch, slots, scratch_tops.get()));
        launch_once(kernels.set_ring, RingView{});
        launch_once(kernels.set_sweep_arrays, sweep_arrays(m));
        launch_once(kernels.set_old_velocities,
                    OldVelocities{.cax1 = cax1.get(), .cay1 = cay1.get()});
        if (mdia) {
            set_dia_tables();
        }
        const bool sandl = runs_sandl(m);
        if (sandl) {
            courant.upload(&kNoPoint, 1);
            launch_once(kernels.set_courant, courant_blocks.get());
        }
        Launch l{.sweeps = sweeps.get(),
                 .work = work(),
                 .shape = shape,
                 .c = on_device,
                 .iter = call.iter,
                 .swpdir = call.swpdir,
                 .ksx = call.ksx,
                 .ksy = call.ksy,
                 .ddx = call.ddx,
                 .ddy = call.ddy,
                 .dt = static_cast<float>(m.timecomm.dt),
                 .points = nullptr,
                 .count = 0,
                 .inocnt = inocnt.get(),
                 .io = &io,
                 .ordinals = nullptr,
                 .courant_lowest = sandl ? courant.get() : nullptr};
        // Each writer's records, by the writer's place in SWAN's order.
        struct Segment {
            int ordinal;
            std::size_t begin;
            std::size_t end;
        };
        std::vector<Segment> segments;
        records.clear();
        // Replays the records of the writers up to the one at ordinal last in
        // SWAN's order, with the S&L scheme's Courant note in its place: before
        // the first writer after lowest, the first point that broke the limit.
        const auto replay_writers = [&](int lowest, int last) {
            std::sort(segments.begin(), segments.end(),
                      [](const Segment& a, const Segment& b) { return a.ordinal < b.ordinal; });
            const std::span<const unsigned char> all_records(records);
            for (const Segment& segment : segments) {
                if (segment.ordinal > last) {
                    break;
                }
                if (lowest < segment.ordinal) {
                    swan::sandl_courant_warning(m, io);
                    lowest = kNoPoint;
                }
                replay(all_records.subspan(segment.begin, segment.end - segment.begin), m, io);
            }
            if (lowest != kNoPoint) {
                swan::sandl_courant_warning(m, io);
            }
        };
        for (const Order::Diagonal& d : order.diagonals) {
            if (d.writers > d.first) {
                l.sweeps = sweeps.get();
                l.points = order.points.get() + d.first;
                l.ordinals = order.ordinals.get() + d.first;
                l.count = static_cast<int>(d.writers - d.first);
                launch(barracuda_sweep_diagonal, kernels.sweep_diagonal,
                       static_cast<unsigned int>(l.count), kThreadsPerBlock, l);
            }
            for (std::size_t i = d.writers; i < d.last; ++i) {
                launch_once(kernels.set_ring, ring->view());
                l.sweeps = sweeps.get() + writer_slot;
                l.points = order.points.get() + i;
                l.ordinals = order.ordinals.get() + i;
                l.count = 1;
                const std::size_t begin = records.size();
                launch(barracuda_sweep_diagonal, kernels.sweep_diagonal, 1, 1, l);
                const bool done = ring->drain_until_done(records);
                segments.push_back({order.host_ordinals[i], begin, records.size()});
                // A writer that stops the device leaves its message in the
                // ring: PRINT gets what SWAN writes up to it, before the next
                // launch would report the stop without it. Writers after it in
                // SWAN's order that the device ran before it don't count. The
                // S&L scheme's Courant note stays out: its point is in the
                // stopped device's memory.
                if (!done) {
                    replay_writers(kNoPoint, order.host_ordinals[i]);
                    check(cudaDeviceSynchronize(), kSweepStopped);
                }
                launch_once(kernels.set_ring, RingView{});
            }
        }
        check(cudaDeviceSynchronize(), kSweepStopped);

        int count = 0;
        inocnt.download(&count);
        not_converged += count;
        // The module state of the slot that ran SWAN's last point.
        model::Sweep last;
        check(cudaMemcpy(&last, sweeps.get() + order.slot_of(call.points.size() - 1, writer_slot),
                         sizeof last, cudaMemcpyDeviceToHost),
              "copy from the device");
        model::store(m, last);
        if (mdia) {
            leave_dia_state(m, io);
        }
        int lowest = kNoPoint;
        if (sandl) {
            courant.download(&lowest);
        }
        replay_writers(lowest, kNoPoint);
        copy_changing_out();
    }

    // The host's AC2 as the device holds it.
    void ac2_to_host() {
        if (!ac2_on_host) {
            ac2.download(host.ac2);
            ac2_on_host = true;
        }
    }

    [[nodiscard]] Work work() const {
        return {cax.get(),       cay.get(),    cas.get(),    cad.get(),        cgo.get(),
                cgo1.get(),      kwave.get(),  dmw.get(),    swmatr.get(),     lswmat.get(),
                alimw.get(),     groww.get(),  idcmin.get(), idcmax.get(),     iscmin.get(),
                iscmax.get(),    ue.get(),     sa1.get(),    sa2.get(),        sfnl.get(),
                da1c.get(),      da1p.get(),   da1m.get(),   da2c.get(),       da2p.get(),
                da2m.get(),      dsnl.get(),   qtl1.get(),   qtl2.get(),       anywnd.get(),
                obredf.get(),    reflso.get(), fbd.get(),    warp_wwint.get(), warp_wwawg.get(),
                warp_wwswg.get()};
    }

    // MDIA's sets on the device, for SOURCE's loop over the lambdas.
    void set_dia(const std::vector<DiaCoefficients>& dia) {
        std::vector<float> values;
        for (const DiaCoefficients& d : dia) {
            values.insert(values.end(), d.af11.begin(), d.af11.end());
        }
        dia_af11.upload(values.data(), values.size());
        std::vector<DiaSet> sets;
        std::size_t first = 0;
        for (const DiaCoefficients& d : dia) {
            sets.push_back({.xis = d.xis,
                            .snlc1 = d.snlc1,
                            .dal1 = d.dal1,
                            .dal2 = d.dal2,
                            .dal3 = d.dal3,
                            .wwint = d.wwint,
                            .wwawg = d.wwawg,
                            .wwswg = d.wwswg,
                            .msc4mi = d.msc4mi,
                            .msc4ma = d.msc4ma,
                            .mdc4mi = d.mdc4mi,
                            .mdc4ma = d.mdc4ma,
                            .af11 = dia_af11.get() + first});
            first += d.af11.size();
        }
        dia_sets.upload(sets.data(), sets.size());
        dia_ran.resize(1);
    }

    // MDIA's sets for a sweep, with no point yet noted as having run SOURCE's
    // loop over the lambdas: the tables, which a mesh image takes with its
    // sweep (vertex_sweep.hpp), and set in the image that runs a regular
    // grid's sweep.
    DiaTables dia_tables() {
        dia_ran.zero();
        return {.sets = dia_sets.get(), .ran = dia_ran.get()};
    }
    void set_dia_tables() {
        const DiaTables tables = dia_tables();
        if (diagnostic) {
            launch_once(kernels.set_dia, tables);
        } else {
            check(cudaMemcpyToSymbol(g_dia, &tables, sizeof tables), "cudaMemcpyToSymbol");
        }
    }

    // Where a point of the sweep ran MDIA's loop over the lambdas, SWAN
    // leaves the sweep with the last lambda's state: PQUAD(1) LAMBDA(MDIA),
    // and FAC4WW's MSC4MI to MDC4MA and AF11 for it, in the module state, and
    // in SWCOMP's XIS to DAL3 and WWINT to WWSWG, which the next points
    // carry, FAC4WW's results, but for WWINT(13) and WWINT(14), RANGE4's,
    // which for MDIA reads none of the sweep's directions. FAC4WW and RANGE4
    // give them to the host as to SWAN, AF11 allocated again, and the next
    // sweeps start from them: each warp views the device's copy of AF11 and
    // starts its own of the rest from SWCOMP's. Otherwise all these stay as
    // the sweep found them. Every way of running a sweep calls this after
    // the sweep's module state. A mesh's blocks keep their own WW arrays
    // (vertex_sweep.hpp), which each lambda of the loop loads before it reads
    // them.
    void leave_dia_state(model::Modules& m, fortran::Io& io) {
        int ran = 0;
        dia_ran.download(&ran);
        if (ran == 0) {
            return;
        }
        const model::MSnl4& snl4 = m.m_snl4;
        m.swcomm3.pquad(1) = snl4.lambda(snl4.mdia);
        swan::Computation& h = host;
        swan::fac4ww(m, io, h.xis, h.snlc1, h.dal1, h.dal2, h.dal3, h.spcsig, h.wwint, h.wwawg,
                     h.wwswg);
        swan::range4(m, io, h.wwint, 1, m.swcomm3.mdc);
        af11.upload(m.m_snl4.af11.data(), static_cast<std::size_t>(m.m_snl4.af11.size()));
        wwint.upload(h.wwint, kWwint);
        wwawg.upload(h.wwawg, kWwg);
        wwswg.upload(h.wwswg, kWwg);
        swan::Computation& d = on_device;
        d.xis = h.xis;
        d.snlc1 = h.snlc1;
        d.dal1 = h.dal1;
        d.dal2 = h.dal2;
        d.dal3 = h.dal3;
    }

    // The module state of m, with its arrays on the device and the planes for
    // ADDDIS folded, as the master copy.
    void set_master(model::Modules& m) {
        model::Sweep state;
        model::load(state, m);
        state.m_wcap.sigpow = device_view(state.m_wcap.sigpow, sigpow);
        state.m_snl4.af11 = device_view(state.m_snl4.af11, af11);
        state.m_snl4.cnl4_1 = device_view(state.m_snl4.cnl4_1, cnl4_1);
        state.m_snl4.cnl4_2 = device_view(state.m_snl4.cnl4_2, cnl4_2);
        state.m_snl4.lambda = device_view(state.m_snl4.lambda, lambda);
        state.m_snl3.bphtmp = device_view(state.m_snl3.bphtmp, bphtmp);
        state.m_snl3.qtri1 = device_view(state.m_snl3.qtri1, qtri1);
        state.m_snl3.qtri2 = device_view(state.m_snl3.qtri2, qtri2);
        state.m_diffr.difparam = device_view(state.m_diffr.difparam, difparam);
        state.m_diffr.difpardx = device_view(state.m_diffr.difpardx, difpardx);
        state.m_diffr.difpardy = device_view(state.m_diffr.difpardy, difpardy);
        state.host = nullptr;
        master.upload(&state, 1);
    }

    // The module arrays that the sweep's template bodies read
    // (model/sweep_arrays.hpp), for a run with m.
    [[nodiscard]] model::SweepArrays sweep_arrays(model::Modules& m) const {
        const auto& c3 = m.swcomm3;
        model::SweepArrays arrays;
        model::GenarrView& g = arrays.genarr;
        auto& genarr = m.m_genarr;
        g.layh = device_view(genarr.layh.view(), layh);
        g.vegdil = device_view(genarr.vegdil.view(), vegdil);
        g.vegdrl = device_view(genarr.vegdrl.view(), vegdrl);
        g.vegnsl = device_view(genarr.vegnsl.view(), vegnsl);
        g.spcsig = {spcsig.get(), {c3.msc}};
        g.ac2 = {ac2.get(), {c3.mdc, c3.msc, c3.mcgrd}};
        g.depth = device_view(genarr.depth.view(), depth);
        g.wlevl = device_view(genarr.wlevl.view(), wlevl);
        g.uxb = device_view(genarr.uxb.view(), uxb);
        g.uyb = device_view(genarr.uyb.view(), uyb);
        g.xcgrid = {xcgrid.get(), {c3.mxc, c3.myc}};
        g.ycgrid = {ycgrid.get(), {c3.mxc, c3.myc}};
        auto& bragg = m.swanbraggscat;
        model::BraggView& b = arrays.bragg;
        b.fb = device_view(bragg.fb.view(), fb);
        b.fbdxy = device_view(bragg.fbdxy.view(), fbdxy);
        b.mkbx = bragg.mkbx;
        b.mkby = bragg.mkby;
        b.dkbx = bragg.dkbx;
        b.dkby = bragg.dkby;
        arrays.obstacles = obstacles.get();
        arrays.nobstacles = static_cast<int>(m.m_obsta.fobstac.size());
        arrays.ebig = ebig.get();
        model::QcmView& q = arrays.qcm;
        auto& swanqcm = m.swanqcm;
        q.mkxc = swanqcm.mkxc;
        q.mkyc = swanqcm.mkyc;
        q.mxd = swanqcm.mxd;
        q.myd = swanqcm.myd;
        q.ncoz = swanqcm.ncoz;
        q.lensav = swanqcm.lensav;
        q.lensvd = swanqcm.lensvd;
        q.lenwfd = swanqcm.lenwfd;
        q.lenwft = swanqcm.lenwft;
        q.kx = device_view(swanqcm.kx.view(), kx);
        q.ky = device_view(swanqcm.ky.view(), ky);
        q.xpsc = device_view(swanqcm.xpsc.view(), xpsc);
        q.xpd = device_view(swanqcm.xpd.view(), xpd);
        q.ypd = device_view(swanqcm.ypd.view(), ypd);
        q.kxd = device_view(swanqcm.kxd.view(), kxd);
        q.kyd = device_view(swanqcm.kyd.view(), kyd);
        // DISBK0 and DISBK1 stay unset: only QC surf breaking reads them,
        // which the backend refuses (unsupported.hpp).

        // The backend's arrays of the quasi-coherent model: where IQCM or the
        // current leaves SIGFT, CGFT, UXFT and UYFT unwritten, every warp's
        // the same zeros.
        model::QcWork& w = arrays.qc_work;
        float* const zeros = qc_zeros.get();
        auto* const complex_zeros = reinterpret_cast<std::complex<float>*>(zeros);
        w.memqcm = memqcm.get();
        w.wsave = wsave.get();
        w.sigft = qc_shape.sigft > 0 ? sigft.get() : zeros;
        w.cgft = qc_shape.sigft > 0 ? cgft.get() : zeros;
        w.sigft_count = qc_shape.sigft;
        w.uxft = qc_shape.uxft > 0 ? uxft.get() : complex_zeros;
        w.uyft = qc_shape.uxft > 0 ? uyft.get() : complex_zeros;
        w.uxft_count = qc_shape.uxft;
        w.cft = cft.get();
        w.rft = rft.get();
        w.sft = sft.get();
        w.region_count = qc_shape.region;
        w.wft = wft.get();
        w.wft_count = qc_shape.wft;
        arrays.xnl = xnl;
        return arrays;
    }

    // The arrays of M_OBSTA's obstacles, one after another in its list's
    // order, for obstacle_values.
    static std::vector<float> obstacle_values_of(const model::Modules& m) {
        std::vector<float> values;
        const auto pack = [&](const auto& array) {
            values.insert(values.end(), array.data(), array.data() + array.size());
        };
        for (const model::Obstdat& o : m.m_obsta.fobstac) {
            pack(o.trcf1d);
            pack(o.trcf2d);
            pack(o.igfrqd);
            pack(o.xcrp);
            pack(o.ycrp);
        }
        return values;
    }

    // M_OBSTA's list of obstacles on the device, in its order, with their
    // arrays in obstacle_values, which holds obstacle_values_of(m).
    void set_obstacles(const model::Modules& m) {
        const auto& list = m.m_obsta.fobstac;
        float* next = obstacle_values.get();
        const auto view = [&](const auto& array) {
            const auto v = device_view(array, next);
            next += array.size();
            return v;
        };
        std::vector<model::ObstacleView> table;
        for (const model::Obstdat& o : list) {
            table.push_back({.trtype = o.trtype,
                             .trcoef = o.trcoef,
                             .trcf1d = view(o.trcf1d),
                             .trcf2d = view(o.trcf2d),
                             .rftyp1 = o.rftyp1,
                             .rftyp2 = o.rftyp2,
                             .rftyp3 = o.rftyp3,
                             .rfcoef = o.rfcoef,
                             .fbtyp1 = o.fbtyp1,
                             .fbtyp2 = o.fbtyp2,
                             .fbcoef = o.fbcoef,
                             .igtyp = o.igtyp,
                             .igcoef = o.igcoef,
                             .igfrqd = view(o.igfrqd),
                             .ncrpts = o.ncrpts,
                             .xcrp = view(o.xcrp),
                             .ycrp = view(o.ycrp)});
        }
        obstacles.upload(table.data(), table.size());
    }

    // The bytes the exact quadruplets' tables t take on the device, and those
    // their buffers hold now.
    [[nodiscard]] std::array<Allocation, 7> xnl_allocations(const swan::XnlTables& t) const {
        return {xnl_q_sig.allocation(t.q_sig.size()),
                xnl_q_ad.allocation(t.q_ad.size()),
                xnl_grids.allocation(t.grid.size()),
                xnl_records.allocation(t.records.size()),
                xnl_offsets.allocation(t.offsets.size()),
                xnl_class_of_point.allocation(t.class_of_point.size()),
                xnl_grid_of_point.allocation(t.grid_of_point.size())};
    }

    // No tables of the exact quadruplets, for a computation without them.
    void clear_xnl() {
        xnl_q_sig.resize(0);
        xnl_q_ad.resize(0);
        xnl_grids.resize(0);
        xnl_records.resize(0);
        xnl_offsets.resize(0);
        xnl_class_of_point.resize(0);
        xnl_grid_of_point.resize(0);
        xnl = {};
        xnl_depths.clear();
        xnl_caller = false;
    }

    // The exact quadruplets' tables t on the device, and their view there.
    void set_xnl(const swan::XnlTables& t) {
        xnl_q_sig.upload(t.q_sig.data(), t.q_sig.size());
        xnl_q_ad.upload(t.q_ad.data(), t.q_ad.size());
        xnl_grids.upload(t.grid.data(), t.grid.size());
        xnl_records.upload(t.records.data(), t.records.size());
        xnl_offsets.upload(t.offsets.data(), t.offsets.size());
        xnl_class_of_point.upload(t.class_of_point.data(), t.class_of_point.size());
        xnl_grid_of_point.upload(t.grid_of_point.data(), t.grid_of_point.size());
        const model::XnlView host_view = t.view();
        xnl.s = host_view.s;
        xnl.q_sig = device_view(host_view.q_sig, xnl_q_sig);
        xnl.q_ad = device_view(host_view.q_ad, xnl_q_ad);
        xnl.grid = device_view(host_view.grid, xnl_grids);
        xnl.records = device_view(host_view.records, xnl_records);
        xnl.offsets = device_view(host_view.offsets, xnl_offsets);
        xnl.class_of_point = device_view(host_view.class_of_point, xnl_class_of_point);
        xnl.grid_of_point = device_view(host_view.grid_of_point, xnl_grid_of_point);
    }

    // The arguments of the stopping criteria's kernels, for a run with m.
    [[nodiscard]] Criterion criterion(const model::Modules& m, fortran::Io& io) {
        const auto& c3 = m.swcomm3;
        const auto at = [&](Buffer<float>& b, int column) {
            return b.get() + static_cast<std::size_t>(column - 1) * count(c3.mcgrd);
        };
        return {.m = master.get(),
                .io = &io,
                .c = on_device.convergence,
                .dep2 = at(compda, c3.jdp2),
                .delhs = at(compda, c3.jdhs),
                .deltm = at(compda, c3.jdtm),
                .spcsig = spcsig.get(),
                .ac2 = ac2.get(),
                .kgrpnt = kgrpnt.get(),
                .xytst = xytst.get(),
                .r = swan::criterion_range(m, host.i1myc, host.i2myc),
                .counts = counts.get()};
    }

private:
    // The bounds of array, an Array or ArrayView, over data, which holds its
    // values.
    template <template <typename, std::size_t> class Of, typename T, std::size_t Rank>
    static fortran::ArrayView<T, Rank> device_view(const Of<T, Rank>& array,
                                                   std::type_identity_t<T>* data) {
        std::array<fortran::Bounds, Rank> bounds{};
        for (std::size_t d = 0; d < Rank; ++d) {
            bounds[d] = fortran::Bounds(array.lbound(d), array.ubound(d));
        }
        return {data, bounds};
    }
    // view's bounds over buffer.
    template <typename T, std::size_t Rank>
    static fortran::ArrayView<T, Rank> device_view(const fortran::ArrayView<T, Rank>& view,
                                                   const Buffer<std::remove_const_t<T>>& buffer) {
        return device_view(view, buffer.get());
    }
};

namespace {

// An array of SWAN's modules, on the device.
template <typename T, std::size_t Rank>
void upload(Buffer<T>& buffer, const fortran::Array<T, Rank>& array) {
    buffer.upload(array.data(), static_cast<std::size_t>(array.size()));
}

// The elements of an array of SWAN's modules.
template <typename T, std::size_t Rank>
std::size_t elements(const fortran::Array<T, Rank>& array) {
    return static_cast<std::size_t>(array.size());
}

// No host array: a buffer that start() only sizes.
template <typename T>
constexpr const T* kSizeOnly = nullptr;

// Blocks of kPointThreads for n threads.
unsigned int blocks_for(int n) {
    return static_cast<unsigned int>((std::max(n, 0) + kPointThreads - 1) / kPointThreads);
}

}  // namespace

CudaBackend::CudaBackend(int device, DeviceImage image) : state_(std::make_unique<State>()) {
    state_->device = device;
    check(cudaSetDevice(device), "cudaSetDevice");
    // Wait for the device asleep rather than spinning, which would hold a
    // CPU core for the whole of each sweep.
    check(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync), "cudaSetDeviceFlags");
    state_->choice = image;
    if (image == DeviceImage::kDiagnostic) {
        state_->image = std::make_unique<DiagnosticImage>();
    }
}

CudaBackend::~CudaBackend() = default;

void CudaBackend::admit_quasi_coherent(const model::Modules& m, bool after) {
    if (const std::string why = unsupported_quasi_coherent(m, after); !why.empty()) {
        throw std::runtime_error("the CUDA backend cannot run this computation: " + why +
                                 ". Run with --backend cpu.");
    }
}

void CudaBackend::start(const model::Modules& m, const swan::Computation& computation) {
    State& s = *state_;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    // The normal image runs no ADDDIS (model::kRecordAdddis), none of the
    // quasi-coherent model (IQCM not 0, or GEN4), whose QCSOURCE is one of
    // the sweep's heavy routines (BARRACUDA_DEVICE_HEAVY, model/sweep.hpp),
    // and runs a sweep's points at once, which a sweep that writes can't be:
    // the split sweep runs those whose test points and d'Angremond's dams
    // alone write, and only the serial mode, when chosen, the others.
    s.mesh = m.swcomm2.optg == 5;
    s.serial = s.choice == DeviceImage::kSerial;
    s.split = !s.serial && split_admits(m);
    // A mesh's serial mode keeps SWCOMP's arrays on the device, as its other
    // sweeps do (vertex_sweep.hpp).
    s.on_host = (s.serial && !s.mesh) || s.split;
    s.diagnostic = s.serial || s.split || s.choice == DeviceImage::kDiagnostic || c3.ladds ||
                   c3.iqcm != 0 || c3.igen == 4;
    // MDIA's coefficients for each lambda, which SOURCE loads on the device
    // in place of FAC4WW, as unsupported() builds them to check them.
    std::vector<DiaCoefficients> dia;
    std::string why = unsupported(m, computation, dia);
    if (why.empty() && !s.serial && !s.split) {
        why = sweep_output(m);
    }
    if (why.empty() && s.diagnostic) {
        why = diagnostic_unsupported(m);
    }
    // The depths the computation starts from, which SNEXTI may have changed
    // since the last one, and which no run the backend admits changes during
    // it: the quasi-coherent model's coherent zones at them, and the exact
    // quadruplets'.
    const std::span<const float> dep2(
        computation.compda + (static_cast<std::size_t>(c3.jdp2 - 1) * count(c3.mcgrd)),
        count(c3.mcgrd));
    if (why.empty() && c3.iqcm > 0) {
        why = unsupported_coherent_zones(m, dep2);
    }
    if (why.empty()) {
        why = unsupported_exact_quadruplets(m, dep2);
    }
    if (!why.empty()) {
        throw std::runtime_error("the CUDA backend cannot run this computation: " + why +
                                 ". Run with --backend cpu.");
    }
    check(cudaSetDevice(s.device), "cudaSetDevice");
    // A mesh's sweeps run in a mesh image, which launches none of these
    // kernels.
    if (s.diagnostic && !s.mesh && !s.image) {
        s.image = std::make_unique<DiagnosticImage>();
    }
    s.kernels = s.diagnostic && !s.mesh ? s.image->kernels() : normal_kernels();
    s.mdia = c3.iquad == 4;
    s.old_velocities = s.diagnostic && runs_sandl(m);
    s.work_zeroed = false;
    if (s.serial && !s.ring) {
        s.ring = std::make_unique<Ring>(kRingBytes);
    }
    s.shape = shape_of(m, dia);
    s.qc_shape = qc_shape_of(m);
    s.slots = 0;
    s.host = computation;
    // An unstructured grid has no KGRPNT, and SwanCompUnstruc computes its
    // stopping criteria on the host.
    s.exception_points =
        s.mesh ? 0
               : exception_points(c3, computation.kgrpnt,
                                  swan::criterion_range(m, computation.i1myc, computation.i2myc));
    s.host_bphtmp = nullptr;

    const auto& g = m.m_genarr;
    const auto& qcm = m.swanqcm;
    const auto& bragg = m.swanbraggscat;
    const auto& iem = m.swaniem;
    const std::size_t mdc = count(c3.mdc);
    const std::size_t msc = count(c3.msc);
    const std::size_t mcgrd = count(c3.mcgrd);
    const std::size_t spectra = times(times(mdc, msc), mcgrd);
    // An unstructured grid has no KGRPNT, XCGRID or YCGRID, nor the wave
    // cache, as its vertices compute their own wave numbers, and
    // SwanCompUnstruc computes its stopping criteria on the host.
    const std::size_t grid = s.mesh ? 0 : times(count(c3.mxc), count(c3.myc));
    const std::size_t points = s.mesh ? 0 : mcgrd;
    const bool ac1_allocated = (c3.nstatm == 1 && c3.mxitns > 1) || c4.propsc == 3;
    const bool qc = c3.iqcm > 0;
    const swan::Computation& h = computation;
    const swan::Convergence& v = h.convergence;
    const std::vector<float> obstacle_values = State::obstacle_values_of(m);
    std::size_t dia_af11 = 0;
    for (const DiaCoefficients& d : dia) {
        dia_af11 = plus(dia_af11, d.af11.size());
    }

    // A regular grid's links, two a point, or a mesh's, one a face.
    const std::size_t links = s.mesh ? count(m.swangriddata.nfaces) : times(2, mcgrd);
    // Each buffer start() fills, from the host's array of elements, or
    // that it only sizes (kSizeOnly).
    const auto each = [&](auto&& fill) {
        // SWCOMP's arrays, which stay on the device until fetch().
        fill(s.ac1, h.ac1, ac1_allocated ? spectra : 0);
        fill(s.ac2, h.ac2, spectra);
        fill(s.compda, h.compda, times(mcgrd, count(c3.mcmvar)));
        fill(s.spcdir, h.spcdir, times(mdc, 6));
        fill(s.spcsig, h.spcsig, msc);
        // A regular grid's test points are pairs of indices, a mesh's vertices
        // (SWAN's IPP).
        fill(s.xytst, h.xytst, times(s.mesh ? std::size_t{1} : std::size_t{2}, count(c4.nptst)));
        fill(s.kgrpnt, h.kgrpnt, grid);
        fill(s.xcgrid, h.xcgrid, grid);
        fill(s.ycgrid, h.ycgrid, grid);
        fill(s.cross, h.cross, c3.numobs > 0 ? links : 0);
        fill(s.wwint, h.wwint, kWwint);
        fill(s.wwawg, h.wwawg, kWwg);
        fill(s.wwswg, h.wwswg, kWwg);
        fill(s.swtsda, h.swtsda, times(times(mdc, msc), times(count(c4.nptsta), count(c3.mtsvar))));
        fill(s.memnl4, h.memnl4, c3.iquad >= 3 ? spectra : 0);
        fill(s.membrg, h.membrg, c3.ibrag == 3 ? spectra : 0);
        fill(s.memqcm, h.memqcm, qc ? spectra : 0);
        fill(s.memqcb, h.memqcb, c3.isurf > 0 && c3.igen == 4 ? spectra : 0);
        fill(s.memsina, h.memsina, c3.iwind == 8 ? spectra : 0);
        fill(s.memsinb, h.memsinb, c3.iwind == 8 ? spectra : 0);
        fill(s.urmstop, h.urmstop, s.mesh ? mcgrd : 0);
        fill(s.islmin, h.islmin, mcgrd);
        fill(s.nflim, h.nflim, mcgrd);
        fill(s.nrscal, h.nrscal, mcgrd);
        fill(s.hsacc0, v.hsacc0, points);
        fill(s.hsacc1, v.hsacc1, points);
        fill(s.hsacc2, v.hsacc2, points);
        fill(s.sacc0, v.sacc0, points);
        fill(s.sacc1, v.sacc1, points);
        fill(s.sacc2, v.sacc2, points);
        fill(s.hsdifc, v.hsdifc, points);
        fill(s.tmdifc, v.tmdifc, points);
        // The wave cache, which only the normal image reads.
        const std::size_t cache = s.diagnostic ? 0 : times(msc, points);
        fill(s.kwaveg, kSizeOnly<float>, cache);
        fill(s.cgog, kSizeOnly<float>, cache);
        fill(s.cgo1g, kSizeOnly<float>, runs_sandl(m) ? cache : 0);
        fill(s.dmwg, kSizeOnly<float>, c3.imud == 1 ? cache : 0);
        fill(s.wsave, h.wsave, qc ? count(qcm.lensav) : 0);
        fill(s.qc_zeros, kSizeOnly<float>,
             std::max(qc && c3.iqcm != 1 ? times(s.qc_shape.region, msc) : 0,
                      qc && c3.icur != 1 ? times(s.qc_shape.region, 2) : 0));

        // The module arrays the sweep reads.
        fill(s.sigpow, m.m_wcap.sigpow.data(), elements(m.m_wcap.sigpow));
        fill(s.af11, m.m_snl4.af11.data(), elements(m.m_snl4.af11));
        fill(s.cnl4_1, m.m_snl4.cnl4_1.data(), elements(m.m_snl4.cnl4_1));
        fill(s.cnl4_2, m.m_snl4.cnl4_2.data(), elements(m.m_snl4.cnl4_2));
        fill(s.lambda, m.m_snl4.lambda.data(), elements(m.m_snl4.lambda));
        fill(s.bphtmp, m.m_snl3.bphtmp.data(), elements(m.m_snl3.bphtmp));
        fill(s.qtri1, m.m_snl3.qtri1.data(), elements(m.m_snl3.qtri1));
        fill(s.qtri2, m.m_snl3.qtri2.data(), elements(m.m_snl3.qtri2));
        fill(s.difparam, m.m_diffr.difparam.data(), elements(m.m_diffr.difparam));
        fill(s.difpardx, m.m_diffr.difpardx.data(), elements(m.m_diffr.difpardx));
        fill(s.difpardy, m.m_diffr.difpardy.data(), elements(m.m_diffr.difpardy));
        fill(s.layh, g.layh.data(), elements(g.layh));
        fill(s.vegdil, g.vegdil.data(), elements(g.vegdil));
        fill(s.vegdrl, g.vegdrl.data(), elements(g.vegdrl));
        fill(s.vegnsl, g.vegnsl.data(), elements(g.vegnsl));
        // The bottom spectra that SWFB reads for IBRAG 2 and 3, and SWBRAGG1
        // for IBRAG 1.
        fill(s.fb, bragg.fb.data(), c3.ibrag == 2 || c3.ibrag == 3 ? elements(bragg.fb) : 0);
        fill(s.fbdxy, bragg.fbdxy.data(), c3.ibrag == 1 ? elements(bragg.fbdxy) : 0);
        fill(s.obstacle_values, obstacle_values.data(), obstacle_values.size());
        fill(s.obstacles, kSizeOnly<model::ObstacleView>, m.m_obsta.fobstac.size());
        fill(s.ebig, iem.ebig.data(), c3.lsrfb && iem.ntf > 0 ? elements(iem.ebig) : 0);
        // The multiple DIA's, which set_dia fills.
        fill(s.dia_af11, kSizeOnly<float>, dia_af11);
        fill(s.dia_sets, kSizeOnly<DiaSet>, dia.size());
        fill(s.dia_ran, kSizeOnly<int>, 1);
        // The quasi-coherent model's input fields and grids.
        fill(s.depth, g.depth.data(), qc ? elements(g.depth) : 0);
        fill(s.wlevl, g.wlevl.data(), qc ? elements(g.wlevl) : 0);
        fill(s.uxb, g.uxb.data(), qc ? elements(g.uxb) : 0);
        fill(s.uyb, g.uyb.data(), qc ? elements(g.uyb) : 0);
        fill(s.kx, qcm.kx.data(), qc ? elements(qcm.kx) : 0);
        fill(s.ky, qcm.ky.data(), qc ? elements(qcm.ky) : 0);
        fill(s.xpsc, qcm.xpsc.data(), qc ? elements(qcm.xpsc) : 0);
        fill(s.xpd, qcm.xpd.data(), qc ? elements(qcm.xpd) : 0);
        fill(s.ypd, qcm.ypd.data(), qc ? elements(qcm.ypd) : 0);
        fill(s.kxd, qcm.kxd.data(), qc ? elements(qcm.kxd) : 0);
        fill(s.kyd, qcm.kyd.data(), qc ? elements(qcm.kyd) : 0);

        fill(s.master, kSizeOnly<model::Sweep>, 1);
        fill(s.swcomm3, kSizeOnly<model::Swcomm3>, 1);
        fill(s.inocnt, kSizeOnly<int>, 1);
        fill(s.courant, kSizeOnly<int>, 1);
        fill(s.counts, kSizeOnly<int>, 2);
        fill(s.sums, kSizeOnly<swan::SaccurSums>, 1);
    };
    // An earlier computation's tables of the exact quadruplets, which this
    // one doesn't read, give their memory back before the others grow.
    if (c3.iquad < 51 || c3.iquad > 53) {
        s.clear_xnl();
    }
    std::vector<Allocation> growth;
    each([&](const auto& buffer, const auto* /*from*/, std::size_t n) {
        growth.push_back(buffer.allocation(n));
    });
    check_memory(growth);
    each([](auto& buffer, const auto* from, std::size_t n) {
        if (from != nullptr) {
            buffer.upload(from, n);
        } else {
            buffer.resize(n);
        }
    });
    s.swtsda_on_host = false;
    s.qc_zeros.zero();
    s.set_obstacles(m);
    s.set_dia(dia);
    s.waves_set = false;
    s.ac2_on_host = true;
    for (Order& order : s.orders) {
        order.given.clear();
    }

    swan::Computation& d = s.on_device;
    d = computation;
    d.ac1 = s.ac1.get();
    d.ac2 = s.ac2.get();
    d.compda = s.compda.get();
    d.spcdir = s.spcdir.get();
    d.spcsig = s.spcsig.get();
    d.xytst = s.xytst.get();
    d.kgrpnt = s.kgrpnt.get();
    d.xcgrid = s.xcgrid.get();
    d.ycgrid = s.ycgrid.get();
    d.cross = s.cross.get();
    d.wwint = s.wwint.get();
    d.wwawg = s.wwawg.get();
    d.wwswg = s.wwswg.get();
    d.swtsda = s.swtsda.get();
    d.memnl4 = s.memnl4.get();
    d.membrg = s.membrg.get();
    d.memqcm = s.memqcm.get();
    d.memqcb = s.memqcb.get();
    d.islmin = s.islmin.get();
    d.nflim = s.nflim.get();
    d.nrscal = s.nrscal.get();
    d.memsina = s.memsina.get();
    d.memsinb = s.memsinb.get();
    d.convergence = {.hsacc0 = s.hsacc0.get(),
                     .hsacc1 = s.hsacc1.get(),
                     .hsacc2 = s.hsacc2.get(),
                     .sacc0 = s.sacc0.get(),
                     .sacc1 = s.sacc1.get(),
                     .sacc2 = s.sacc2.get(),
                     .hsdifc = s.hsdifc.get(),
                     .tmdifc = s.tmdifc.get()};
    // The quasi-coherent model's work arrays and plans: the sweep takes them
    // from model::qc_work (State::sweep_arrays), and QC surf breaking's,
    // which the backend refuses, from nowhere.
    d.sigft = nullptr;
    d.cgft = nullptr;
    d.uxft = nullptr;
    d.uyft = nullptr;
    d.cft = nullptr;
    d.rft = nullptr;
    d.sft = nullptr;
    d.wft = nullptr;
    d.wsave = nullptr;
    d.cfd = nullptr;
    d.wfd = nullptr;
    d.wsavd = nullptr;

    if (s.mesh) {
        d.urmstop = s.urmstop.get();
        s.points = c3.mcgrd;
        s.mcmvar = c3.mcmvar;
        s.jdhs = c3.jdhs;
        s.jdtm = c3.jdtm;
        if (!s.vertices) {
            s.vertices = std::make_unique<VertexSweeps>();
        }
        s.vertices->start(m, d, s.shape.scratch, s.diagnostic);
    }
}

void CudaBackend::admit_exact_quadruplets(const model::Modules& m, fortran::Io& io,
                                          const float* depth, int ndepth) {
    State& s = *state_;
    const bool caller = swan::xnl_possible_caller(m, depth, ndepth);
    if (const std::string why = swan::xnl_admission(m, io, depth, ndepth, caller); !why.empty()) {
        throw std::runtime_error("the CUDA backend cannot run this computation: " + why +
                                 ". Run with --backend cpu.");
    }
    s.xnl_depths.assign(depth, depth + ndepth);
    s.xnl_caller = caller;
}

void CudaBackend::prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    const float* depth = s.xnl_depths.data();
    const int ndepth = static_cast<int>(s.xnl_depths.size());
    swan::XnlTables tables;
    std::string why = swan::xnl_tables(m, io, ierror, depth, ndepth, s.xnl_caller, tables);
    if (why.empty()) {
        // The memory check, check_memory's but for its refusal, which names
        // the files XNL_INIT left. The point routine's Automatic arrays are in
        // the warps' scratch, which shape_of sizes for them.
        std::size_t free = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
        why = xnl_tables_shortfall(m, io, depth, ndepth, s.xnl_allocations(tables), free);
    }
    if (!why.empty()) {
        throw std::runtime_error("the CUDA backend cannot run this computation: " + why +
                                 ". Run with --backend cpu.");
    }
    // A failed allocation or copy stops the run as Buffer reports it, and
    // names those files too.
    try {
        s.set_xnl(tables);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(error.what() + swan::xnl_files_left(m, io, depth, ndepth));
    }
}

void CudaBackend::start_iteration(const model::Modules& m) {
    State& s = *state_;
    // The serial mode and the split sweep keep SWCOMP's arrays on the host
    // between their sweeps.
    if (s.on_host) {
        swan::start_iteration_on_host(m, s.host);
        return;
    }
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.swcomm3.upload(&m.swcomm3, 1);
    launch(barracuda_start_iteration_points, s.kernels.start_iteration_points,
           blocks_for(m.swcomm3.mcgrd), kPointThreads, s.swcomm3.get(), m.ocpcomm4.itest,
           s.on_device);
}

// DIFPAR on the host, which holds the depths, CROSS and the rest as the
// device does: nothing on the device changes them.
void CudaBackend::diffraction_parameters(model::Modules& m, fortran::Io& io) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.ac2_to_host();
    const auto& c3 = m.swcomm3;
    const swan::Computation& h = s.host;
    const fortran::ArrayView<float, 2> compda(h.compda, {c3.mcgrd, c3.mcmvar});
    if (s.mesh) {
        swan::swandiffpar(m, io, h.ac2, &compda(1, c3.jdp2), h.spcsig);
    } else {
        swan::difpar(m, io, h.ac2, h.spcsig, h.kgrpnt, &compda(1, c3.jdp2), h.cross, h.xcgrid,
                     h.ycgrid, h.xytst);
    }
    // Into the buffers that the master Sweep's views point at: DIFPAR and
    // SwanDiffPar keep the arrays' sizes.
    upload(s.difparam, m.m_diffr.difparam);
    upload(s.difpardx, m.m_diffr.difpardx);
    upload(s.difpardy, m.m_diffr.difpardy);
}

// SETUPP on the host, whose depths, saved depths and set-up are the device's:
// only SETUPP changes them.
void CudaBackend::setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.ac2_to_host();
    const auto& c3 = m.swcomm3;
    const swan::Computation& h = s.host;
    const fortran::ArrayView<float, 2> compda(h.compda, {c3.mcgrd, c3.mcmvar});
    swan::setupp(m, io, h.kgrpnt, mstpda, setpda, h.ac2, &compda(1, c3.jdp2), &compda(1, c3.jdpsav),
                 &compda(1, c3.jsetup), h.xcgrid, h.ycgrid, h.spcsig, h.spcdir);
    // The new depths and set-up, which the stopping criterion and the next
    // sweeps read, and the wave cache, which the next sweep fills from them.
    const std::size_t mcgrd = count(c3.mcgrd);
    for (const int column : {c3.jdp2, c3.jsetup}) {
        s.compda.upload_at(&compda(1, column), static_cast<std::size_t>(column - 1) * mcgrd, mcgrd);
    }
    s.waves_set = false;
}

void CudaBackend::sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
                        int& inocnt) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    if (call.points.empty()) {
        return;
    }
    if (s.serial) {
        s.sweep_serially(m, io, call, inocnt);
        return;
    }
    if (s.split) {
        s.sweep_split(m, io, call, inocnt);
        return;
    }
    const auto& c3 = m.swcomm3;
    Order& order = s.orders.at(static_cast<std::size_t>(call.swpdir - 1));
    order.set(call.points, fortran::ArrayView<const int, 2>(s.host.kgrpnt, {c3.mxc, c3.myc}), {});
    s.reserve(order.longest);

    // Each warp's module state starts as m's.
    s.set_master(m);
    const bool sandl = runs_sandl(m);
    // The diagnostic image makes the wave numbers at the points of each
    // stencil, as the host does.
    if (!s.diagnostic) {
        if (!s.waves_set) {
            const auto depths = [&](int column) {
                return s.compda.get() + static_cast<std::size_t>(column - 1) * count(c3.mcgrd);
            };
            if (sandl) {
                // The old depths' group velocities, from the old layers of mud
                // as SWAN's SWAPAR takes them, with KWAVEG and DMWG as scratch
                // before the new depths' fill them.
                fill_wave_cache(s.master.get(), &io, c3, depths(c3.jdp1),
                                m.swcomm2.varmud ? depths(c3.jmudl1) : nullptr, s.spcsig.get(),
                                s.kwaveg.get(), s.cgo1g.get(), s.dmwg.get());
            }
            fill_wave_cache(s.master.get(), &io, c3, depths(c3.jdp2),
                            m.swcomm2.varmud ? depths(c3.jmudl2) : nullptr, s.spcsig.get(),
                            s.kwaveg.get(), s.cgog.get(), s.dmwg.get());
            s.waves_set = true;
        }
        // At every sweep, as for the scratch: the device holds one cache for
        // the whole process, which another backend's sweeps may have set. The
        // same for the module arrays, which each image holds for itself.
        // Being the process's, they hold this backend's buffers until the
        // sweep ends: one CudaBackend sweeps at a time.
        set_wave_cache(s.kwaveg.get(), s.cgog.get(), s.cgo1g.get(), s.dmwg.get());
        set_sweep_arrays(s.sweep_arrays(m));
    } else {
        launch_once(s.kernels.set_sweep_arrays, s.sweep_arrays(m));
    }
    if (sandl) {
        if (s.diagnostic) {
            s.courant.upload(&kNoPoint, 1);
            launch_once(s.kernels.set_courant, s.courant_blocks.get());
        } else {
            s.courant.zero();
            int* const courant = s.courant.get();
            check(cudaMemcpyToSymbol(g_courant, &courant, sizeof courant), "cudaMemcpyToSymbol");
        }
    }
    if (s.diagnostic) {
        // No ring outside the serial mode and the split sweep's writers: a
        // record stops the device, and SANDL notes its warning in the flags
        // above.
        launch_once(s.kernels.set_ring, RingView{});
        launch_once(s.kernels.set_old_velocities,
                    OldVelocities{.cax1 = s.cax1.get(), .cay1 = s.cay1.get()});
    }
    const auto slots = static_cast<unsigned int>(s.slots);
    launch(barracuda_replicate, s.kernels.replicate, slots, kPointThreads, s.sweeps.get(),
           s.master.get());
    launch(barracuda_replicate_ww, s.kernels.replicate_ww, slots, kThreadsPerBlock, s.work(),
           s.wwint.get(), s.wwawg.get(), s.wwswg.get());
    s.inocnt.zero();
    if (s.mdia) {
        s.set_dia_tables();
    }

    const ScratchArenas arenas =
        scratch_arenas(s.scratch.get(), s.shape.scratch, s.slots, s.scratch_tops.get());
    if (s.diagnostic) {
        launch_once(s.kernels.set_scratch, arenas);
    } else {
        set_scratch(arenas);
    }
    Launch on_diagonal{.sweeps = s.sweeps.get(),
                       .work = s.work(),
                       .shape = s.shape,
                       .c = s.on_device,
                       .iter = call.iter,
                       .swpdir = call.swpdir,
                       .ksx = call.ksx,
                       .ksy = call.ksy,
                       .ddx = call.ddx,
                       .ddy = call.ddy,
                       .dt = static_cast<float>(m.timecomm.dt),
                       .points = nullptr,
                       .count = 0,
                       .inocnt = s.inocnt.get(),
                       .io = &io,
                       .ordinals = nullptr,
                       .courant_lowest = sandl && s.diagnostic ? s.courant.get() : nullptr};
    if (order.exceptions) {
        s.clear_dummy_point(c3);
    }
    s.ac2_on_host = false;
    for (const Order::Diagonal& d : order.diagonals) {
        on_diagonal.points = order.points.get() + d.first;
        on_diagonal.ordinals = order.ordinals.get() + d.first;
        on_diagonal.count = static_cast<int>(d.last - d.first);
        launch(barracuda_sweep_diagonal, s.kernels.sweep_diagonal,
               static_cast<unsigned int>(on_diagonal.count), kThreadsPerBlock, on_diagonal);
    }
    check(cudaDeviceSynchronize(), kSweepStopped);

    int not_converged = 0;
    s.inocnt.download(&not_converged);
    inocnt += not_converged;

    // The module state of the warp that ran the sweep's last point, alone on
    // the last diagonal.
    model::Sweep last;
    check(cudaMemcpy(&last, s.sweeps.get(), sizeof last, cudaMemcpyDeviceToHost),
          "copy from the device");
    model::store(m, last);
    if (s.mdia) {
        s.leave_dia_state(m, io);
    }

    // SANDL's warning, which SWAN gives at the sweep's first point over the
    // limit. Nothing else writes during a sweep the device runs, and SWCOMP
    // writes each sweep's heading before it, so the warning lands in PRINT
    // where SWAN's does.
    if (sandl) {
        int met = 0;
        s.courant.download(&met);
        if (s.diagnostic ? met != kNoPoint : met != 0) {
            swan::sandl_courant_warning(m, io);
        }
    }
}

void CudaBackend::smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    const auto& c3 = m.swcomm3;
    const std::size_t mcgrd = count(c3.mcgrd);
    const auto column = [&](int j) { return static_cast<std::size_t>(j - 1) * mcgrd; };
    float* const biphas = s.host.compda + column(c3.jbiph);
    float* const on_device = s.compda.get() + column(c3.jbiph);
    // SWBIPM on the host, on what the device holds: the biphase's column as
    // the start of the iteration left it, of which SWBIPM sets only the
    // elements at wet points, BPHTMP as the sweeps left it, and, to smooth
    // over a peak wave length (PTRIAD(9) not 0), the spectra at the boundary.
    // The depths stay as SWCOMP gave them.
    check(cudaMemcpy(biphas, on_device, mcgrd * sizeof(float), cudaMemcpyDeviceToHost),
          "copy from the device");
    s.bphtmp.download(m.m_snl3.bphtmp.data());
    s.host_bphtmp = m.m_snl3.bphtmp.data();
    if (c3.ptriad(9) != 0.F) {
        s.ac2.download(s.host.ac2);
    }
    swan::swbipm(m, io, biphas, s.host.compda + column(c3.jdp2), hsibc);
    check(cudaMemcpy(on_device, biphas, mcgrd * sizeof(float), cudaMemcpyHostToDevice),
          "copy to the device");
}

float CudaBackend::stopping_criterion(model::Modules& m, fortran::Io& io,
                                      swan::StoppingCriterion criterion) {
    State& s = *state_;
    // The criteria write at test points, and the serial mode and the split
    // sweep keep SWCOMP's arrays on the host.
    if (s.on_host) {
        return swan::stopping_criterion_on_host(m, io, s.host, criterion);
    }
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.set_master(m);
    s.counts.zero();
    const Criterion a = s.criterion(m, io);
    const unsigned int blocks = blocks_for((a.r.ix2 - a.r.ix1 + 1) * (a.r.iy2 - a.r.iy1 + 1));
    std::array<int, 2> counts{};
    if (criterion == swan::StoppingCriterion::kStopc) {
        launch(barracuda_swstpc_points, s.kernels.swstpc_points, blocks, kPointThreads, a);
        launch(barracuda_swstpc_dummy, s.kernels.swstpc_dummy, 1, 1, a, s.exception_points);
        s.counts.download(counts.data());
        return swan::swstpc_accuracy(m, io, counts[1], counts[0]);
    }
    launch(barracuda_saccur_points, s.kernels.saccur_points, blocks, kPointThreads, a);
    launch(barracuda_saccur_dummy, s.kernels.saccur_dummy, 1, 1, a, s.exception_points);
    launch(barracuda_saccur_sum, s.kernels.saccur_sum, 1, 1, a, s.sums.get());
    swan::SaccurSums sums;
    s.sums.download(&sums);
    const swan::SaccurSums means = swan::saccur_means(m, io, sums);
    launch(barracuda_saccur_converged_points, s.kernels.saccur_converged_points, blocks,
           kPointThreads, a, means);
    launch(barracuda_saccur_dummy_converged, s.kernels.saccur_dummy_converged, 1, 1, a, means,
           s.exception_points);
    s.counts.download(counts.data());
    return swan::saccur_accuracy(m, io, counts[1], means.nindx);
}

void CudaBackend::sweep_vertices(model::Modules& m, fortran::Io& io,
                                 const swan::VertexSweepCall& call, int& inocnt) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    // A mesh image runs the sweep (vertex_sweep.hpp), with the module arrays
    // that the normal image's sweeps read, and its own copies of the device's
    // other state; in the serial mode, one vertex at a time, with the ring.
    s.set_master(m);
    s.ac2_on_host = false;
    if (s.swtsda_on_host) {
        s.swtsda.copy_in(s.host.swtsda);
        s.swtsda_on_host = false;
    }
    const DiaTables dia = s.mdia ? s.dia_tables() : DiaTables{};
    if (s.serial) {
        s.vertices->sweep_serially(m, io, call, inocnt, s.master.get(), s.sweep_arrays(m), dia,
                                   *s.ring);
    } else {
        s.vertices->sweep(m, io, call, inocnt, s.master.get(), s.sweep_arrays(m), dia);
    }
    if (s.mdia) {
        s.leave_dia_state(m, io);
    }
}

void CudaBackend::start_vertex_iteration(const model::Modules& m) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.vertices->start_iteration(m);
}

void CudaBackend::tag_vertices(model::Modules& m) {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    // A dry vertex's spectrum goes to zero.
    s.ac2_on_host = false;
    s.vertices->tag(m);
}

void CudaBackend::fetch_action_density() {
    State& s = *state_;
    check(cudaSetDevice(s.device), "cudaSetDevice");
    s.ac2_to_host();
}

long long CudaBackend::vertex_launches() const {
    return state_->vertices ? state_->vertices->launches() : 0;
}

void CudaBackend::fetch() {
    State& s = *state_;
    if (s.on_host) {
        return;
    }
    check(cudaSetDevice(s.device), "cudaSetDevice");
    const swan::Computation& h = s.host;
    const swan::Convergence& v = h.convergence;
    s.ac2.download(h.ac2);
    s.ac2_on_host = true;
    if (s.mesh) {
        // COMPDA but JDHS and JDTM, which the host's stopping criteria write.
        const std::size_t points = count(s.points);
        s.compda_fetched.resize(s.compda.size());
        s.compda.download(s.compda_fetched.data());
        for (int j = 1; j <= s.mcmvar; ++j) {
            if (j != s.jdhs && j != s.jdtm) {
                const std::size_t first = count(j - 1) * points;
                std::copy_n(s.compda_fetched.data() + first, points, h.compda + first);
            }
        }
        s.urmstop.download(h.urmstop);
    } else {
        s.compda.download(h.compda);
    }
    s.swtsda.download(h.swtsda);
    s.swtsda_on_host = true;
    s.memnl4.download(h.memnl4);
    s.membrg.download(h.membrg);
    s.memqcm.download(h.memqcm);
    s.memqcb.download(h.memqcb);
    s.memsina.download(h.memsina);
    s.memsinb.download(h.memsinb);
    s.islmin.download(h.islmin);
    s.nflim.download(h.nflim);
    s.nrscal.download(h.nrscal);
    s.hsacc0.download(v.hsacc0);
    s.hsacc1.download(v.hsacc1);
    s.hsacc2.download(v.hsacc2);
    s.sacc0.download(v.sacc0);
    s.sacc1.download(v.sacc1);
    s.sacc2.download(v.sacc2);
    s.hsdifc.download(v.hsdifc);
    s.tmdifc.download(v.tmdifc);
    // De Wit's biphase before SWBIPM averages it, which a following SWCOMP
    // of the same COMPUTE, such as the next time step's, starts from.
    if (s.host_bphtmp != nullptr) {
        s.bphtmp.download(s.host_bphtmp);
    }
}

}  // namespace barracuda::backend::cuda
