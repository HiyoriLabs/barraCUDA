#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A point of QC scattering at which QCSOURCE (SwanQCM.ftn90) computes its
// terms, as SWCOMP's first sweep reaches it: the inner point (5, 4) of an 8 by
// 7 regular grid with neighbours on every side, its stencil's spectra, depths
// and currents, the wave number grid and coherent region as SWQCINIT sets them
// up, the input fields of depth, water level and current that SVALQI
// interpolates over the coherent region, and the plan CFFT2I makes for the
// region's transforms. Both the host's tests and the GPU's take it.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "service/cfft2.hpp"

namespace barracuda::swan::test {

// What varies between the points: SCAT 1 (IQCM 1, by depth) or SCAT 2 (by
// current), with or without a current, GEN3 or GEN4 (without breaking), the
// scheme PROPSL, the full circle or a sector, the sizes of the coherent region
// and of the wave number grid, the grid's extent in each direction as a
// fraction of the highest frequency's wave number, a dry point, and a varying
// water level.
struct QcScattering {
    int iqcm = 1;
    bool current = false;
    int igen = 3;
    int propsl = 2;
    bool sector = false;
    int ncoz = 8;
    int mkxc = 9;
    int mkyc = 11;
    float extent = 1.F;
    bool dry = false;
    bool varwlv = false;
    std::uint32_t seed = 4191;
};

// A JONSWAP-like action density at each of points grid points of a sector,
// as spectra() makes them but with each mean direction within the sector:
// jonswap() scales a spectrum by its energy, and one with none, all its
// directions more than 90 degrees from its mean, would be NaNs.
inline std::vector<float> sector_spectra(const model::Modules& m, const SpectralGrid& grid,
                                         int points, std::mt19937& rng) {
    const auto& c3 = m.swcomm3;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> ac2;
    for (int ip = 1; ip <= points; ++ip) {
        const float hs = 0.2F + (2.F * unit(rng));
        const float fp = 0.07F + (0.2F * unit(rng));
        const float dir = c3.spdir1 + ((c3.spdir2 - c3.spdir1) * unit(rng));
        const float spread = 2.F + (8.F * unit(rng));
        const std::vector<float> spectrum = jonswap(m, grid, hs, fp, dir, spread, rng);
        ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
    }
    return ac2;
}

// QCSOURCE's inputs at the point: the module state, which SWQCINIT's grids are
// part of, and its other arguments.
struct QcPoint {
    std::unique_ptr<model::Modules> m = std::make_unique<model::Modules>();
    SpectralGrid grid;
    Dispersion waves;
    Sweep sweep;
    int iter = 1;
    int swpdir = 1;
    int ix = 5;
    int iy = 4;
    int isstop = 0;
    std::vector<float> dep2;
    std::vector<float> ux2;
    std::vector<float> uy2;
    std::vector<float> ac2;
    std::vector<float> rdx;
    std::vector<float> rdy;
    std::vector<float> ecos;
    std::vector<float> esin;
    std::vector<double> wsave;
    float etot = 0.F;
    float hm = 0.F;
    float qb = 0.F;
    float smebrk = 0.F;
    float kteta = 1.F;
    float kmespc = 0.F;
};

inline QcPoint qc_point(fortran::Io& io, const QcScattering& o) {
    std::mt19937 rng(o.seed);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    QcPoint p;
    model::Modules& m = *p.m;
    p.grid = o.sector ? sector_grid(m, 12, 10, -50.F, 50.F, 0.05F, 0.5F)
                      : spectral_grid(m, 16, 10, 0.05F, 0.5F);
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    auto& g = m.m_genarr;
    auto& par = m.m_parall;
    c3.depmin = 0.05F;
    g.spcsig.allocate({p.grid.msc});
    for (int is = 1; is <= p.grid.msc; ++is) {
        g.spcsig(is) = p.grid.sigma(is);
    }
    c3.igen = o.igen;
    c3.iqcm = o.iqcm;
    c3.icur = o.current ? 1 : 0;
    c4.propsl = o.propsl;
    c2.varwlv = o.varwlv;
    c3.wlev = 0.3F;

    // The grid and the point, whose neighbours are the stencil's KCGRD(2..5).
    regular_grid(m, 8, 7, 25.F, 25.F, 500.F, 300.F, 0.2F * (unit(rng) - 0.5F));
    c3.ixcgrd(1) = p.ix;
    c3.iycgrd(1) = p.iy;
    c3.kcgrd(1) = par.kgrpgl(p.ix, p.iy);
    c3.kcgrd(2) = par.kgrpgl(p.ix - 1, p.iy);
    c3.kcgrd(3) = par.kgrpgl(p.ix, p.iy - 1);
    c3.kcgrd(4) = par.kgrpgl(p.ix, p.iy + 1);
    c3.kcgrd(5) = par.kgrpgl(p.ix + 1, p.iy);
    const int mcgrd = c3.mcgrd;
    const auto points = static_cast<std::size_t>(mcgrd);
    const auto kc = static_cast<std::size_t>(c3.kcgrd(1) - 1);

    p.dep2 = uniform(rng, points, 1.F, 8.F);
    if (o.dry) {
        p.dep2[kc] = 0.02F;
    }
    p.ux2 = uniform(rng, points, -0.5F, 0.5F);
    p.uy2 = uniform(rng, points, -0.5F, 0.5F);
    p.ac2 = o.sector ? sector_spectra(m, p.grid, mcgrd, rng) : spectra(m, p.grid, mcgrd, rng);
    std::vector<float> depths = uniform(rng, model::Swcomm3::micmax, 1.F, 8.F);
    depths[0] = p.dep2[kc] > c3.depmin ? p.dep2[kc] : 1.F;
    p.waves = dispersion(m, io, p.grid, depths);

    // The wave number grid and coherent region, as SWQCINIT sets them up.
    const float kmax = o.extent * p.waves.kwave[static_cast<std::size_t>(p.grid.msc - 1)];
    const float dkx = 2.F * kmax / static_cast<float>(o.mkxc - 1);
    const float dky = 2.F * kmax / static_cast<float>(o.mkyc - 1);
    wave_number_grid(m, o.mkxc, o.mkyc, -kmax, -kmax, dkx, dky);
    coherent_region(m, o.ncoz, c3.pi2 / (dkx > dky ? dkx : dky));
    m.swanqcm.mxd = 1;
    m.swanqcm.myd = 1;

    // The input grids of depth, water level and current around the grid,
    // with an exception value in the depth.
    constexpr int mxg = 14;
    constexpr int myg = 12;
    input_grid(m, 1, mxg, myg, 25.F, 420.F, 220.F, 0.1F);
    input_grid(m, 7, mxg, myg, 25.F, 410.F, 230.F, 0.F);
    input_grid(m, 2, mxg, myg, 25.F, 430.F, 210.F, 0.F);
    input_grid(m, 3, mxg, myg, 25.F, 430.F, 210.F, 0.F);
    const auto field = static_cast<std::size_t>(mxg * myg);
    g.depth.allocate({mxg * myg});
    g.wlevl.allocate({mxg * myg});
    g.uxb.allocate({mxg * myg});
    g.uyb.allocate({mxg * myg});
    for (int i = 1; i <= mxg * myg; ++i) {
        g.depth(i) = 1.F + (0.03F * static_cast<float>((i - 1) % mxg)) + (0.5F * unit(rng));
        g.wlevl(i) = 0.4F * unit(rng);
        g.uxb(i) = 0.8F * (unit(rng) - 0.3F);
        g.uyb(i) = 0.8F * (unit(rng) - 0.5F);
    }
    g.depth(1 + static_cast<int>(field / 2)) = -99.F;
    c3.pnums(18) = 0.8F;
    c2.cosvc = math::cos(0.1F);
    c2.sinvc = math::sin(0.1F);

    // The sweep's range at the point, with a sector that wraps around.
    p.sweep = test::sweep(c3.mdc, c3.msc, rng);
    p.isstop = c3.msc - 1;
    p.rdx = uniform(rng, 2, -0.04F, 0.04F);
    p.rdy = uniform(rng, 2, -0.04F, 0.04F);
    p.ecos.resize(static_cast<std::size_t>(c3.mdc));
    p.esin.resize(static_cast<std::size_t>(c3.mdc));
    for (int id = 1; id <= c3.mdc; ++id) {
        p.ecos[static_cast<std::size_t>(id - 1)] = p.grid.dir(id, 2);
        p.esin[static_cast<std::size_t>(id - 1)] = p.grid.dir(id, 3);
    }
    p.etot = 0.01F + (0.2F * unit(rng));
    p.hm = 0.73F * depths[0];
    p.qb = unit(rng);
    p.smebrk = 0.6F + unit(rng);
    p.kmespc = 0.1F + unit(rng);

    p.wsave.resize(static_cast<std::size_t>(m.swanqcm.lensav));
    int ier = 0;
    cfft2i(io, o.ncoz, o.ncoz, p.wsave.data(), m.swanqcm.lensav, ier);
    return p;
}

}  // namespace barracuda::swan::test
