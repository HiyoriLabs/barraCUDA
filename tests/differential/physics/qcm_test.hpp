#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the tests of the quasi-coherent model (SwanQCM.ftn90) share: the
// reference's module procedures; the model's grids as SWQCINIT sets them up:
// the wave number grid KX, KY of the scattering and its coherent region XPSC,
// and the lag grids of QC surf breaking; computational and input grids; and
// action densities.

#include <complex>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/spectral_inputs.hpp"

// gfortran's names for SwanQCM's module procedures, whose arrays are all of
// explicit shape.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" {
void __swanqcm_MOD_swqcinit(const int* bgridp, const float* compda);
void __swanqcm_MOD_swqcdft(float* sigft, float* cgft, const float* dep2, const float* kwave,
                           const float* cgo, std::complex<double>* cft, double* rft, double* sft,
                           double* wft, const double* wsave);
void __swanqcm_MOD_swqcuft(std::complex<float>* uxft, std::complex<float>* uyft, const float* dep2,
                           const float* ux2, const float* uy2, std::complex<double>* cft,
                           double* rft, double* sft, double* wft, const double* wsave);
void __swanqcm_MOD_qcsource(
    float* imatra, float* imatda, const int* iter, const float* ac2, const float* dep2,
    const float* ux2, const float* uy2, const int* swpdir, const int* ix, const int* iy,
    const float* rdx, const float* rdy, const float* kwave, const float* cgo, float* sigft,
    float* cgft, std::complex<float>* uxft, std::complex<float>* uyft, float* memqcm, float* memqcb,
    float* plqcs, float* plwbrk, float* dissc0, float* dissc1, float* genc0, float* genc1,
    float* redc0, float* redc1, const float* spcsig, const float* spcdir, const int* idcmin,
    const int* idcmax, const int* isstop, const float* ecos, const float* esin, const float* etot,
    const float* hm, const float* qb, const float* smebrk, const float* kteta, const float* kmespc,
    std::complex<double>* cft, double* rft, double* sft, double* wft, const double* wsave,
    std::complex<double>* cfd, double* wfd, const double* wsavd);
void __swanqcm_MOD_swqcwig(float* w, float* dwdx, float* dwdy, const float* ac2, const float* dep2,
                           const float* rdx, const float* rdy, const float* spcdir,
                           const float* spcsig);
void __swanqcm_MOD_swangradwig(float* w, float* dwdx, float* dwdy, const float* ac2,
                               const float* dep2, const float* spcdir, const float* spcsig);
void __swanqcm_MOD_swqcscat(float* memqcm, const float* w, const float* dwdx, const float* dwdy,
                            const float* sigft, const float* cgft, const std::complex<float>* uxft,
                            const std::complex<float>* uyft, const float* dep2, const float* kwave,
                            const float* cgo, const float* spcdir, const float* spcsig);
void __swanqcm_MOD_swqcsurf(float* memqcb, const float* ac2, const float* dep2,
                            std::complex<double>* cfd, double* wfd, const double* wsavd,
                            const float* kwave, const float* cgo, const float* spcdir,
                            const float* spcsig);
void __swanqcm_MOD_filqcm(float* imatra, const int* idcmin, const int* idcmax, const int* isstop,
                          const float* memqcm, const float* memqcb, float* plqcs, float* plwbrk,
                          float* redc0, float* dissc0);
void __swanqcm_MOD_tukeywin(double* a, const int* n);
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

namespace barracuda::swan::test {

// The parts of COMPLEX values, for differential::mismatches.
inline std::span<const float> parts(const std::vector<std::complex<float>>& c) {
    return {reinterpret_cast<const float*>(c.data()), 2 * c.size()};
}

// KX(mkxc) from kxmin at steps of dkx, and KY likewise, as SWQCINIT builds
// them.
inline void wave_number_grid(model::Modules& m, int mkxc, int mkyc, float kxmin, float kymin,
                             float dkx, float dky) {
    auto& q = m.swanqcm;
    q.mkxc = mkxc;
    q.mkyc = mkyc;
    q.kx.allocate({mkxc});
    q.ky.allocate({mkyc});
    q.kx(1) = kxmin;
    for (int ikx = 2; ikx <= mkxc; ++ikx) {
        q.kx(ikx) = q.kx(ikx - 1) + dkx;
    }
    q.ky(1) = kymin;
    for (int iky = 2; iky <= mkyc; ++iky) {
        q.ky(iky) = q.ky(iky - 1) + dky;
    }
}

// The coherent region XPSC of ncoz points for the coherent length clen, and
// the lengths of the scattering's FFT work arrays, as SWQCINIT sets them.
inline void coherent_region(model::Modules& m, int ncoz, float clen) {
    auto& q = m.swanqcm;
    q.ncoz = ncoz;
    const float dxps = clen / static_cast<float>(ncoz) / 2.F;
    q.xpsc.allocate({ncoz});
    q.xpsc(1) = -(clen / 4.F);
    for (int j = 2; j <= ncoz; ++j) {
        q.xpsc(j) = q.xpsc(j - 1) + dxps;
    }
    q.lenwft = 2 * ncoz * ncoz;
    const float ln2 = math::log(2.F);
    q.lensav = 2 * (2 * ncoz + static_cast<int>(math::log(static_cast<float>(ncoz)) / ln2) + 4);
}

// The lag grids XPD, YPD and their wave numbers KXD, KYD of QC surf breaking,
// for 2 nx + 1 by 2 ny + 1 points at wave number steps dkx and dky, and the
// lengths of its FFT work arrays, as SWQCINIT sets them.
inline void lag_grids(model::Modules& m, int nx, int ny, float dkx, float dky) {
    auto& q = m.swanqcm;
    const float pi2 = m.swcomm3.pi2;
    q.mxd = 2 * nx;
    q.myd = 2 * ny;
    const float dxd = pi2 / (static_cast<float>(q.mxd) * dkx);
    const float dyd = pi2 / (static_cast<float>(q.myd) * dky);
    q.xpd.allocate({q.mxd + 1});
    q.ypd.allocate({q.myd + 1});
    q.kxd.allocate({q.mxd + 1});
    q.kyd.allocate({q.myd + 1});
    for (int ixd = 1; ixd <= q.mxd + 1; ++ixd) {
        q.xpd(ixd) = static_cast<float>(ixd - 1 - q.mxd / 2) * dxd;
        q.kxd(ixd) = static_cast<float>(ixd - 1 - q.mxd / 2) * dkx;
    }
    for (int iyd = 1; iyd <= q.myd + 1; ++iyd) {
        q.ypd(iyd) = static_cast<float>(iyd - 1 - q.myd / 2) * dyd;
        q.kyd(iyd) = static_cast<float>(iyd - 1 - q.myd / 2) * dky;
    }
    q.mxd = q.mxd + 1;
    q.myd = q.myd + 1;
    q.lenwfd = 2 * q.mxd * q.myd;
    const float ln2 = math::log(2.F);
    q.lensvd = 2 * q.mxd + static_cast<int>(math::log(static_cast<float>(q.mxd)) / ln2) +
               2 * q.myd + static_cast<int>(math::log(static_cast<float>(q.myd)) / ln2) + 8;
}

// A regular computational grid of mxc by myc points at dx by dy steps from
// (xpc, ypc), rotated by alpha, with the points dry where mask is 1 (all wet
// if mask is empty): XCGRID and YCGRID, the grid's parameters, and KGRPGL with
// the wet points numbered from 2, as the global grid of a serial run.
inline void regular_grid(model::Modules& m, int mxc, int myc, float dx, float dy, float xpc,
                         float ypc, float alpha, const std::vector<int>& mask = {}) {
    auto& c3 = m.swcomm3;
    auto& par = m.m_parall;
    m.swcomm2.optg = 1;
    c3.mxc = mxc;
    c3.myc = myc;
    c3.dx = dx;
    c3.dy = dy;
    c3.xpc = xpc;
    c3.ypc = ypc;
    c3.alpc = alpha;
    c3.cospc = math::cos(alpha);
    c3.sinpc = math::sin(alpha);
    par.mxcgl = mxc;
    par.mycgl = myc;
    par.mxf = 1;
    par.myf = 1;
    m.m_genarr.xcgrid.allocate({mxc, myc});
    m.m_genarr.ycgrid.allocate({mxc, myc});
    par.kgrpgl.allocate({mxc, myc});
    int mcgrd = 1;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const float x = static_cast<float>(ix - 1) * dx;
            const float y = static_cast<float>(iy - 1) * dy;
            m.m_genarr.xcgrid(ix, iy) = xpc + (x * c3.cospc) - (y * c3.sinpc);
            m.m_genarr.ycgrid(ix, iy) = ypc + (x * c3.sinpc) + (y * c3.cospc);
            const bool dry =
                !mask.empty() && mask[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)] == 1;
            par.kgrpgl(ix, iy) = dry ? 1 : ++mcgrd;
        }
    }
    c3.mcgrd = mcgrd;
    par.mcgrdgl = mcgrd;
}

// The regular input grid igrid of mxg by myg points at dxg steps from
// (x0, y0), rotated by alpha, with exception value -99.
inline void input_grid(model::Modules& m, int igrid, int mxg, int myg, float dxg, float x0,
                       float y0, float alpha) {
    auto& c2 = m.swcomm2;
    c2.igtype(igrid) = 1;
    c2.mxg(igrid) = mxg;
    c2.myg(igrid) = myg;
    c2.xpg(igrid) = x0;
    c2.ypg(igrid) = y0;
    c2.dxg(igrid) = dxg;
    c2.dyg(igrid) = dxg;
    c2.cospg(igrid) = math::cos(alpha);
    c2.sinpg(igrid) = math::sin(alpha);
    c2.excfld(igrid) = -99.F;
}

// A JONSWAP-like action density at each of points grid points.
inline std::vector<float> spectra(const model::Modules& m, const SpectralGrid& grid, int points,
                                  std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> ac2;
    for (int ip = 1; ip <= points; ++ip) {
        const std::vector<float> spectrum =
            jonswap(m, grid, 0.2F + (2.F * unit(rng)), 0.07F + (0.2F * unit(rng)),
                    m.swcomm3.pi2 * unit(rng), 2.F + (8.F * unit(rng)), rng);
        ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
    }
    return ac2;
}

// An unstructured mesh: a ring of six triangles around vertex 1 at the
// origin, with vertices 2 to 7 at radius r, numbered counterclockwise or
// clockwise, and the cells around vertex 1 in that order; VS(1) is vertex 1,
// with vertex marker marker.
inline void ring_mesh(model::Modules& m, float r, bool counterclockwise, int marker) {
    using model::SwanGridobjects;
    constexpr int cells = 6;
    m.swangriddata.nverts = 1 + cells;
    std::vector<float> x(1 + cells);
    std::vector<float> y(1 + cells);
    for (int j = 1; j <= cells; ++j) {
        const float angle = (counterclockwise ? 1.F : -1.F) * m.swcomm3.pi2 *
                            static_cast<float>(j - 1) / static_cast<float>(cells);
        x[static_cast<std::size_t>(j)] = r * math::cos(angle + 0.3F);
        y[static_cast<std::size_t>(j)] = r * math::sin(angle + 0.3F);
    }
    auto& grid = m.swangridobjects.gridobject;
    grid.cell_grid.allocate({cells});
    for (int jc = 1; jc <= cells; ++jc) {
        model::Celltype& cell = grid.cell_grid(jc);
        const int v2 = 1 + jc;
        const int v3 = 1 + (jc % cells) + 1;
        cell.atti(SwanGridobjects::cellid) = jc;
        cell.atti(SwanGridobjects::cellv1) = 1;
        cell.atti(SwanGridobjects::cellv2) = v2;
        cell.atti(SwanGridobjects::cellv3) = v3;
        cell.attr(SwanGridobjects::cellcx) =
            (x[0] + x[static_cast<std::size_t>(v2 - 1)] + x[static_cast<std::size_t>(v3 - 1)]) /
            3.F;
        cell.attr(SwanGridobjects::cellcy) =
            (y[0] + y[static_cast<std::size_t>(v2 - 1)] + y[static_cast<std::size_t>(v3 - 1)]) /
            3.F;
        cell.nov = 3;
    }
    grid.vert_grid.allocate({1 + cells});
    model::Verttype& centre = grid.vert_grid(1);
    centre.noc = cells;
    centre.atti(SwanGridobjects::vertid) = 1;
    centre.atti(SwanGridobjects::vmarker) = marker;
    for (int jc = 1; jc <= cells; ++jc) {
        centre.cell(jc).atti(SwanGridobjects::cellid) = jc;
        centre.cell(jc).atti(SwanGridobjects::nextcell) = (jc % cells) + 1;
    }
    for (int j = 2; j <= 1 + cells; ++j) {
        grid.vert_grid(j).atti(SwanGridobjects::vertid) = j;
        grid.vert_grid(j).atti(SwanGridobjects::vmarker) = 1;
    }
    m.swangriddata.xcugrd.allocate({1 + cells});
    m.swangriddata.ycugrd.allocate({1 + cells});
    for (int j = 1; j <= 1 + cells; ++j) {
        m.swangriddata.xcugrd(j) = x[static_cast<std::size_t>(j - 1)];
        m.swangriddata.ycugrd(j) = y[static_cast<std::size_t>(j - 1)];
    }
    m.swancompdata.vs(1) = 1;
}

}  // namespace barracuda::swan::test
