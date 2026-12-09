// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The work arrays and point loop of SWCOMP (swancom1.ftn).

#include "backend/cpu/cpu_backend.hpp"

#include <array>
#include <cstddef>

#include "fortran/array.hpp"
#include "model/sweep.hpp"
#include "numerics/difpar.hpp"
#include "numerics/setupp.hpp"
#include "numerics/swandiffpar.hpp"
#include "physics/swbipm.hpp"
#include "solver/host_iteration.hpp"
#include "solver/swanvertex.hpp"
#include "solver/swompu.hpp"
#include "solver/vertex_iteration.hpp"

namespace barracuda::backend::cpu {

namespace {

using fortran::Array;
using fortran::Bounds;

// A LOGICAL work array, false at the start; std::vector<bool> has no data().
std::unique_ptr<bool[]> logicals(fortran::Index n) {
    return std::make_unique<bool[]>(static_cast<std::size_t>(n));
}

}  // namespace

// SWOMPU's work arrays, which SWCOMP allocates for its computation. They start
// zero, and false; SWAN leaves them undefined until SWOMPU sets them.
struct CpuBackend::WorkArrays {
    Array<float, 3> cax;
    Array<float, 3> cay;
    Array<float, 3> cax1;
    Array<float, 3> cay1;
    Array<float, 3> cas;
    Array<float, 3> cad;
    Array<float, 2> cgo;
    Array<float, 2> kwave;
    Array<float, 2> dmw;
    Array<float, 3> swmatr;
    std::unique_ptr<bool[]> lswmat;
    Array<float, 2> alimw;
    std::unique_ptr<bool[]> groww;
    Array<int, 1> idcmin;
    Array<int, 1> idcmax;
    Array<int, 1> iscmin;
    Array<int, 1> iscmax;
    // The quadruplets'.
    Array<float, 2> ue;
    Array<float, 2> sa1;
    Array<float, 2> sa2;
    Array<float, 2> sfnl;
    Array<float, 2> da1c;
    Array<float, 2> da1p;
    Array<float, 2> da1m;
    Array<float, 2> da2c;
    Array<float, 2> da2p;
    Array<float, 2> da2m;
    Array<float, 2> dsnl;
    // The triads'.
    Array<float, 2> qtl1;
    Array<float, 2> qtl2;
    std::unique_ptr<bool[]> anywnd;
    Array<float, 3> obredf;
    Array<float, 2> reflso;
    Array<float, 3> fbd;

    explicit WorkArrays(const model::Modules& m) {
        const auto& c3 = m.swcomm3;
        const int mdc = c3.mdc;
        const int msc = c3.msc;
        constexpr int micmax = model::Swcomm3::micmax;
        cax.allocate({mdc, msc, micmax});
        cay.allocate({mdc, msc, micmax});
        cax1.allocate({mdc, msc, micmax});
        cay1.allocate({mdc, msc, micmax});
        cas.allocate({mdc, msc, micmax});
        cad.allocate({mdc, msc, micmax});
        cgo.allocate({msc, micmax});
        kwave.allocate({msc, micmax});
        dmw.allocate({msc, micmax});
        swmatr.allocate({mdc, msc, c3.mswmatr});
        lswmat = logicals(fortran::Index{mdc} * msc * c3.mlswmat);
        alimw.allocate({mdc, msc});
        groww = logicals(fortran::Index{mdc} * msc);
        idcmin.allocate({msc});
        idcmax.allocate({msc});
        iscmin.allocate({mdc});
        iscmax.allocate({mdc});

        const std::array<Bounds, 2> quad{Bounds(c3.msc4mi, c3.msc4ma),
                                         Bounds(c3.mdc4mi, c3.mdc4ma)};
        const std::array<Bounds, 2> none2{Bounds(0), Bounds(0)};
        for (Array<float, 2>* a : {&ue, &sa1, &sa2, &sfnl}) {
            a->allocate(c3.iquad >= 1 ? quad : none2);
        }
        for (Array<float, 2>* a : {&da1c, &da1p, &da1m, &da2c, &da2p, &da2m, &dsnl}) {
            a->allocate(c3.iquad == 1 ? quad : none2);
        }

        // SWAN allocates none for other ITRIAD.
        const int msc4d = m.m_snl3.msc4d;
        if (c3.itriad > 0) {
            if (c3.itriad == 1 || c3.itriad == 11) {
                qtl1.allocate({0, 0});
                qtl2.allocate({msc, 2});
            } else if (c3.itriad == 2 || c3.itriad == 3) {
                qtl1.allocate({msc4d, 2});
                qtl2.allocate({msc4d, 4});
            } else if (c3.itriad == 5) {
                qtl1.allocate({msc4d, 2});
                qtl2.allocate({msc4d, 2});
            }
        } else {
            qtl1.allocate({0, 0});
            qtl2.allocate({0, 0});
        }

        anywnd = logicals(mdc);
        obredf.allocate({mdc, msc, 2});
        reflso.allocate({mdc, msc});
        fbd.allocate(c3.ibrag > 1 ? std::array<Bounds, 3>{Bounds(mdc), Bounds(mdc), Bounds(msc)}
                                  : std::array<Bounds, 3>{Bounds(0), Bounds(0), Bounds(0)});
    }
};

CpuBackend::CpuBackend() = default;
CpuBackend::~CpuBackend() = default;

void CpuBackend::admit_quasi_coherent(const model::Modules& /*m*/, bool /*after*/) {}

void CpuBackend::start(const model::Modules& m, const swan::Computation& computation) {
    if (m.swcomm2.optg == 5) {
        work_.reset();
        vertex_work_ = std::make_unique<swan::VertexWork>(m);
    } else {
        vertex_work_.reset();
        work_ = std::make_unique<WorkArrays>(m);
    }
    computation_ = computation;
}

void CpuBackend::admit_exact_quadruplets(const model::Modules& /*m*/, fortran::Io& /*io*/,
                                         const float* /*depth*/, int /*ndepth*/) {}

void CpuBackend::prepare_exact_quadruplets(model::Modules& /*m*/, fortran::Io& /*io*/,
                                           int /*ierror*/) {}

void CpuBackend::start_vertex_iteration(const model::Modules& m) {
    const int nverts = m.swangriddata.nverts;
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        swan::start_vertex_iteration(m.swcomm3, computation_, nverts, ivert);
    }
}

void CpuBackend::tag_vertices(model::Modules& m) {
    const auto& c3 = m.swcomm3;
    const int spectrum = c3.mdc * c3.msc;
    auto& vert = m.swangridobjects.gridobject.vert_grid;
    for (int ivert = 1; ivert <= m.swangriddata.nverts; ++ivert) {
        swan::tag_vertex(swan::HostVertex(vert(ivert)),
                         computation_.ac2 + (static_cast<std::ptrdiff_t>(ivert - 1) * spectrum),
                         spectrum);
    }
}

void CpuBackend::fetch_action_density() {}

void CpuBackend::sweep_vertices(model::Modules& m, fortran::Io& io,
                                const swan::VertexSweepCall& call, int& inocnt) {
    // One module state for the whole sweep, which goes back to m at its end.
    model::SweepScope scope(m);
    for (const int ivert : call.vertices) {
        swan::swanvertex(scope.sweep, io, call, ivert, computation_, *vertex_work_, inocnt);
    }
}

void CpuBackend::sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
                       int& inocnt) {
    WorkArrays& w = *work_;
    // SWOMPU takes the quadruplets' coefficients by reference, and passes
    // them on; only FAC4WW, before the iterations, sets them.
    swan::Computation& c = computation_;
    // One module state for the whole sweep, as SWAN's serial build has, which
    // goes back to m at the end of the sweep.
    model::SweepScope scope(m);
    for (const swan::SweepPoint& point : call.points) {
        // SWOMPU declares DT REAL and never reads it.
        swan::swompu(
            scope.sweep, io, call.swpdir, call.ksx, call.ksy, point.ix, point.iy, call.ddx,
            call.ddy, static_cast<float>(m.timecomm.dt), c.snlc1, c.dal1, c.dal2, c.dal3, c.xis,
            c.swtsda, inocnt, c.ac2, c.compda, c.spcdir, c.spcsig, c.xytst, call.iter, w.cgo.data(),
            w.cax.data(), w.cay.data(), w.cas.data(), w.cad.data(), w.swmatr.data(), w.lswmat.get(),
            w.kwave.data(), w.dmw.data(), w.alimw.data(), w.groww.get(), w.ue.data(), w.sa1.data(),
            w.sa2.data(), w.da1c.data(), w.da1p.data(), w.da1m.data(), w.da2c.data(), w.da2p.data(),
            w.da2m.data(), w.sfnl.data(), w.dsnl.data(), c.memnl4, w.qtl1.data(), w.qtl2.data(),
            w.idcmin.data(), w.idcmax.data(), c.wwint, c.wwawg, c.wwswg, w.iscmin.data(),
            w.iscmax.data(), w.anywnd.get(), c.ac1, c.it, c.xcgrid, c.ycgrid, c.kgrpnt, c.cross,
            w.obredf.data(), w.reflso.data(), w.fbd.data(), c.membrg, c.sigft, c.cgft, c.uxft,
            c.uyft, c.cft, c.rft, c.sft, c.wft, c.wsave, c.cfd, c.wfd, c.wsavd, c.memqcm, c.memqcb,
            c.islmin, c.nflim, c.nrscal, c.memsina, c.memsinb, w.cax1.data(), w.cay1.data());
    }
}

void CpuBackend::start_iteration(const model::Modules& m) {
    swan::start_iteration_on_host(m, computation_);
}

void CpuBackend::smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) {
    const auto& c3 = m.swcomm3;
    const fortran::ArrayView<float, 2> compda(computation_.compda, {c3.mcgrd, c3.mcmvar});
    swan::swbipm(m, io, &compda(1, c3.jbiph), &compda(1, c3.jdp2), hsibc);
}

void CpuBackend::diffraction_parameters(model::Modules& m, fortran::Io& io) {
    const auto& c3 = m.swcomm3;
    const swan::Computation& c = computation_;
    const fortran::ArrayView<float, 2> compda(c.compda, {c3.mcgrd, c3.mcmvar});
    if (m.swcomm2.optg == 5) {
        swan::swandiffpar(m, io, c.ac2, &compda(1, c3.jdp2), c.spcsig);
    } else {
        swan::difpar(m, io, c.ac2, c.spcsig, c.kgrpnt, &compda(1, c3.jdp2), c.cross, c.xcgrid,
                     c.ycgrid, c.xytst);
    }
}

void CpuBackend::setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) {
    const auto& c3 = m.swcomm3;
    const swan::Computation& c = computation_;
    const fortran::ArrayView<float, 2> compda(c.compda, {c3.mcgrd, c3.mcmvar});
    swan::setupp(m, io, c.kgrpnt, mstpda, setpda, c.ac2, &compda(1, c3.jdp2), &compda(1, c3.jdpsav),
                 &compda(1, c3.jsetup), c.xcgrid, c.ycgrid, c.spcsig, c.spcdir);
}

float CpuBackend::stopping_criterion(model::Modules& m, fortran::Io& io,
                                     swan::StoppingCriterion criterion) {
    return swan::stopping_criterion_on_host(m, io, computation_, criterion);
}

// The arrays never leave the host.
void CpuBackend::fetch() {}

}  // namespace barracuda::backend::cpu
