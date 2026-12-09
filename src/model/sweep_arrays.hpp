#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The module arrays, and their sizes, that model::Sweep doesn't hold, for the
// routines of the sweep whose bodies are templates on the module type
// (docs/DEVELOPING.md, "The sweep on both backends"). A body reads them through
// an accessor, which gives views of them: with the whole module state on the
// host, views of the module's own arrays; with the warp's Sweep on a device,
// views of them on the device, which the CUDA backend gives the sweep
// (backend/cuda/sweep_arrays.hpp). The host gets views too, as DO CONCURRENT's
// bodies are lambdas of host and device code, which can't call an Array's
// subscripts, host code only.

#include <complex>
#include <cstddef>

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/mesh.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/xnl_view.hpp"

namespace barracuda::model {

// The arrays of M_GENARR that the sweep's template bodies read: the
// vegetation's layers, which SVEG reads; SWCOMP's SPCSIG and AC2 (SINTGRL may
// scale AC2 at the point just before SOURCE, so a device views SWCOMP's own
// AC2, not a copy); and the input fields of depth (1), water level (7) and
// current (2 and 3), on their input grids, and the computational grid's
// coordinates, which the quasi-coherent model interpolates and reads around
// the point.
struct GenarrView {
    fortran::ArrayView<float, 1> layh;
    fortran::ArrayView<float, 1> vegdil;
    fortran::ArrayView<float, 1> vegdrl;
    fortran::ArrayView<float, 1> vegnsl;
    fortran::ArrayView<float, 1> spcsig;
    fortran::ArrayView<float, 3> ac2;
    fortran::ArrayView<float, 1> depth;
    fortran::ArrayView<float, 1> wlevl;
    fortran::ArrayView<float, 1> uxb;
    fortran::ArrayView<float, 1> uyb;
    fortran::ArrayView<float, 2> xcgrid;
    fortran::ArrayView<float, 2> ycgrid;
};

// What SWFB and SWBRAGG1 read of SwanBraggScat: the bottom spectra FB on
// MKBX by MKBY wave numbers, DKBX and DKBY apart, and with IBRAG 1 the bottom
// spectra FBDXY at every pair of directions.
struct BraggView {
    fortran::ArrayView<float, 3> fb;
    fortran::ArrayView<float, 4> fbdxy;
    int mkbx = 0;
    int mkby = 0;
    float dkbx = 0.F;
    float dkby = 0.F;
};

// An obstacle of M_OBSTA's list (model::Obstdat), with views of its arrays.
struct ObstacleView {
    int trtype = 0;
    fortran::Fixed<float, 3> trcoef;
    fortran::ArrayView<float, 1> trcf1d;
    fortran::ArrayView<float, 2> trcf2d;
    int rftyp1 = 0;
    int rftyp2 = 0;
    int rftyp3 = 0;
    fortran::Fixed<float, 6> rfcoef;
    int fbtyp1 = 0;
    int fbtyp2 = 0;
    fortran::Fixed<float, 3> fbcoef;
    int igtyp = 0;
    fortran::Fixed<float, 7> igcoef;
    fortran::ArrayView<float, 1> igfrqd;
    int ncrpts = 0;
    fortran::ArrayView<float, 1> xcrp;
    fortran::ArrayView<float, 1> ycrp;
};

// MODULE SwanQCM, which SWQCINIT sets up before a computation: the sizes of
// the quasi-coherent model's grids and work arrays, the wave number grid KX,
// KY of its scattering and its coherent region XPSC, the lag grids of its surf
// breaking, and the bulk dissipation.
struct QcmView {
    int mkxc = 0;
    int mkyc = 0;
    int mxd = 0;
    int myd = 0;
    int ncoz = 0;
    int lensav = 0;
    int lensvd = 0;
    int lenwfd = 0;
    int lenwft = 0;
    fortran::ArrayView<float, 1> kx;
    fortran::ArrayView<float, 1> ky;
    fortran::ArrayView<float, 1> xpsc;
    fortran::ArrayView<float, 1> xpd;
    fortran::ArrayView<float, 1> ypd;
    fortran::ArrayView<float, 1> kxd;
    fortran::ArrayView<float, 1> kyd;
    fortran::ArrayView<float, 1> disbk0;
    fortran::ArrayView<float, 1> disbk1;
};

// The CUDA backend's arrays of the quasi-coherent model, which QCSOURCE takes
// from here on a device rather than through SWOMPU's arguments
// (physics/qcsource.hpp): SWCOMP's MEMQCM and CFFT2I's plan WSAVE, which every
// warp shares, and the work arrays, each warp's at its slot, its block's
// index, times the count, or, with a count of 0, zeros that every warp
// shares.
struct QcWork {
    float* memqcm = nullptr;
    const double* wsave = nullptr;
    float* sigft = nullptr;
    float* cgft = nullptr;
    std::size_t sigft_count = 0;
    std::complex<float>* uxft = nullptr;
    std::complex<float>* uyft = nullptr;
    std::size_t uxft_count = 0;
    std::complex<double>* cft = nullptr;
    double* rft = nullptr;
    double* sft = nullptr;
    std::size_t region_count = 0;
    double* wft = nullptr;
    std::size_t wft_count = 0;
};

// All of them, as a device holds them for a sweep, with M_OBSTA's list of
// obstacles in its order, and the tables of the exact quadruplets that the
// CUDA backend makes after XNL_INIT (physics/xnl_tables.hpp). With surf
// beat's bound waves (NTF, after the first COMPUTE), an obstacle reflects
// SwanIEM's EBIG, the AC2 that SwanIEMinitig kept from before its
// boundaries were cleared. On an unstructured grid, it holds the mesh
// (model/mesh.hpp).
struct SweepArrays {
    GenarrView genarr;
    BraggView bragg;
    const ObstacleView* obstacles = nullptr;
    int nobstacles = 0;
    const float* ebig = nullptr;
    MeshView mesh;
    QcmView qcm;
    QcWork qc_work;
    XnlView xnl;
};

// Where in a list of count obstacles SWTRCF finds obstacle nmpo: SWAN steps
// along the list nmpo - 1 times, stopping at its last.
BARRACUDA_HD inline int obstacle_at(int nmpo, int count) {
    int at = 0;
    for (int jj = 1; jj <= nmpo - 1; ++jj) {
        if (at + 1 >= count) {
            break;
        }
        ++at;
    }
    return at;
}

inline GenarrView genarr(Modules& m) {
    auto& g = m.m_genarr;
    return {.layh = g.layh.view(),
            .vegdil = g.vegdil.view(),
            .vegdrl = g.vegdrl.view(),
            .vegnsl = g.vegnsl.view(),
            .spcsig = g.spcsig.view(),
            .ac2 = g.ac2.view(),
            .depth = g.depth.view(),
            .wlevl = g.wlevl.view(),
            .uxb = g.uxb.view(),
            .uyb = g.uyb.view(),
            .xcgrid = g.xcgrid.view(),
            .ycgrid = g.ycgrid.view()};
}

inline BraggView bragg(Modules& m) {
    auto& b = m.swanbraggscat;
    return {.fb = b.fb.view(),
            .fbdxy = b.fbdxy.view(),
            .mkbx = b.mkbx,
            .mkby = b.mkby,
            .dkbx = b.dkbx,
            .dkby = b.dkby};
}

inline ObstacleView obstacle(Modules& m, int nmpo) {
    auto& list = m.m_obsta.fobstac;
    Obstdat& o = list[static_cast<std::size_t>(obstacle_at(nmpo, static_cast<int>(list.size())))];
    return {.trtype = o.trtype,
            .trcoef = o.trcoef,
            .trcf1d = o.trcf1d.view(),
            .trcf2d = o.trcf2d.view(),
            .rftyp1 = o.rftyp1,
            .rftyp2 = o.rftyp2,
            .rftyp3 = o.rftyp3,
            .rfcoef = o.rfcoef,
            .fbtyp1 = o.fbtyp1,
            .fbtyp2 = o.fbtyp2,
            .fbcoef = o.fbcoef,
            .igtyp = o.igtyp,
            .igcoef = o.igcoef,
            .igfrqd = o.igfrqd.view(),
            .ncrpts = o.ncrpts,
            .xcrp = o.xcrp.view(),
            .ycrp = o.ycrp.view()};
}

inline const float* ebig(Modules& m) {
    return m.swaniem.ebig.data();
}

inline QcmView qcm(Modules& m) {
    auto& q = m.swanqcm;
    return {.mkxc = q.mkxc,
            .mkyc = q.mkyc,
            .mxd = q.mxd,
            .myd = q.myd,
            .ncoz = q.ncoz,
            .lensav = q.lensav,
            .lensvd = q.lensvd,
            .lenwfd = q.lenwfd,
            .lenwft = q.lenwft,
            .kx = q.kx.view(),
            .ky = q.ky.view(),
            .xpsc = q.xpsc.view(),
            .xpd = q.xpd.view(),
            .ypd = q.ypd.view(),
            .kxd = q.kxd.view(),
            .kyd = q.kyd.view(),
            .disbk0 = q.disbk0.view(),
            .disbk1 = q.disbk1.view()};
}

#if defined(__CUDACC__)
__device__ const GenarrView& genarr(const Sweep& m);
__device__ const BraggView& bragg(const Sweep& m);
__device__ const ObstacleView& obstacle(const Sweep& m, int nmpo);
__device__ const float* ebig(const Sweep& m);
__device__ const QcmView& qcm(const Sweep& m);
__device__ const QcWork& qc_work(const Sweep& m);
// The exact quadruplets' tables, which only a device reads: the host runs
// SWAN's own SWINTFXNL on M_XNLDATA.
__device__ const XnlView& xnl(const Sweep& m);
#endif

}  // namespace barracuda::model
