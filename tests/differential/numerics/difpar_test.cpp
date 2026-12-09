// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DIFPAR against the reference, on regular, spherical and curvilinear
// grids with land, dry points and points exactly at the minimum depth, with
// and without obstacles, for a subdomain with neighbours, and for an error
// level that stops SWAN after an exchange. The test compares the module
// state, which holds the results DIFPARAM, DIFPARDX and DIFPARDY.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/difpar.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void difpar_(float* ac2, const float* spcsig, const int* kgrpnt, const float* dep2,
                        const int* cross, const float* xcgrid, const float* ycgrid,
                        const int* xytst);

namespace barracuda::swan {
namespace {

constexpr float depmin = 0.05F;

struct Scenario {
    const char* name;
    int mxc = 15;
    int myc = 12;
    int mdc = 36;
    int msc = 35;
    int optg = 1;
    float dx = 20.F;
    float dy = 15.F;
    bool spherical = false;
    bool obstacles = false;
    bool subdomain = false;
    float smpar = 0.2F;
    float smnum = 3.F;
    int leverr = 0;
    int maxerr = 0;
    std::uint32_t seed = 1;
    // Points whose spectrum holds a NaN, so that their energy is NaN.
    int nan_every = 0;
};

Scenario make(const char* name) {
    Scenario s{};
    s.name = name;
    return s;
}

// A grid with land in one corner, a bathymetry rising from 20 m to 0.5 m
// with a dry island, a few points exactly at the minimum depth, and wave
// spectra of different energy at each point, some without any and some
// below the energy floor of DIFPAR. Diffraction
// needs meshes of a fraction of the wave length, where the Laplacian of the
// amplitude changes the diffraction parameter by order one.
void check(const Scenario& s) {
    SCOPED_TRACE(s.name);
    std::mt19937 rng(s.seed);
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    const int mxc = s.mxc;
    const int myc = s.myc;
    const int mdc = s.mdc;
    const int msc = s.msc;

    std::vector<int> kgrpnt(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    const auto at = [mxc](int ix, int iy) {
        return static_cast<std::size_t>(ix - 1) + (static_cast<std::size_t>(mxc) * (iy - 1));
    };
    int mcgrd = 1;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const bool land = myc > 1 && ix + iy <= 4;
            kgrpnt.at(at(ix, iy)) = land ? 1 : ++mcgrd;
        }
    }

    std::vector<float> dep2(mcgrd, 0.F);
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const int ind = kgrpnt.at(at(ix, iy));
            if (ind == 1) {
                continue;
            }
            float depth = 20.F * static_cast<float>(mxc - ix) / static_cast<float>(mxc - 1);
            depth = depth * (0.9F + (0.2F * uniform(rng))) + 0.5F;
            const bool island =
                ix >= mxc - 4 && ix <= mxc - 3 && (myc == 1 || (iy >= 2 && iy <= 3));
            if (island) {
                depth = uniform(rng) < 0.5F ? 0.01F : -1.F;
            } else if ((ix + (3 * iy)) % 11 == 0) {
                depth = depmin;
            }
            dep2.at(ind - 1) = depth;
        }
    }

    const float pi = std::numbers::pi_v<float>;
    const float slow = 2.F * pi * 0.05F;
    const float shig = 2.F * pi * 1.F;
    const float frintf = std::log(shig / slow) / static_cast<float>(msc - 1);
    const float sfac = std::exp(frintf);
    std::vector<float> spcsig(msc);
    for (int is = 1; is <= msc; ++is) {
        spcsig.at(is - 1) = slow * std::pow(sfac, static_cast<float>(is - 1));
    }
    const float ddir = 2.F * pi / static_cast<float>(mdc);

    std::vector<float> ac2(static_cast<std::size_t>(mdc) * msc * mcgrd, 0.F);
    for (int ind = 2; ind <= mcgrd; ++ind) {
        if (ind % 13 == 0) {
            continue;
        }
        const float scale = (ind % 17 == 0 ? 1.E-10F : 1.F) * (0.5F + uniform(rng));
        const float peak = 2.F * pi * (0.08F + (0.04F * uniform(rng)));
        const float mean = 2.F * pi * uniform(rng);
        for (int is = 1; is <= msc; ++is) {
            const float sigma = spcsig.at(is - 1);
            const float ratio = peak / sigma;
            const float shape =
                std::pow(ratio, 5.F) * std::exp(-1.25F * ratio * ratio * ratio * ratio);
            for (int id = 1; id <= mdc; ++id) {
                const float theta = ddir * (static_cast<float>(id) - 0.5F);
                const float spread = std::pow(std::cos(0.5F * (theta - mean)), 4.F);
                const std::size_t i = static_cast<std::size_t>(id - 1) +
                                      (static_cast<std::size_t>(mdc) *
                                       ((is - 1) + (static_cast<std::size_t>(msc) * (ind - 1))));
                ac2.at(i) = scale * shape * spread / sigma;
            }
        }
        if (s.nan_every > 0 && ind % s.nan_every == 0) {
            ac2.at(static_cast<std::size_t>(mdc) * msc * (ind - 1)) = differential::kNaN;
        }
    }

    // Grid coordinates: a rotated regular grid, a regular grid in degrees,
    // or a curvilinear grid with two degenerate cells.
    std::vector<float> xcgrid(kgrpnt.size());
    std::vector<float> ycgrid(kgrpnt.size());
    const float alpc = -100.52F * pi / 180.F;
    // In degrees on a spherical grid, about 20 m by 22 m at 52 degrees N.
    const float dx = s.spherical ? 0.0003F : s.dx;
    const float dy = s.spherical ? 0.0002F : s.dy;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const auto x = static_cast<float>(ix - 1) * dx;
            const auto y = static_cast<float>(iy - 1) * dy;
            if (s.optg == 3) {
                xcgrid.at(at(ix, iy)) = x + (0.1F * y) + (0.02F * dx * uniform(rng));
                ycgrid.at(at(ix, iy)) = y + (0.05F * x) + (0.02F * dy * uniform(rng));
            } else if (s.spherical) {
                xcgrid.at(at(ix, iy)) = x;
                ycgrid.at(at(ix, iy)) = y;
            } else {
                xcgrid.at(at(ix, iy)) = (x * std::cos(alpc)) - (y * std::sin(alpc));
                ycgrid.at(at(ix, iy)) = (x * std::sin(alpc)) + (y * std::cos(alpc));
            }
        }
    }
    if (s.optg == 3) {
        ycgrid.at(at(5, 4)) = ycgrid.at(at(5, 6));
        xcgrid.at(at(6, 7)) = xcgrid.at(at(8, 7));
    }

    // Obstacles across the links to the left of a column, and below a row.
    // An obstacle number of 0x80000000 is -0. as a REAL, so DIFPAR counts it
    // as no obstacle.
    std::vector<int> cross(std::size_t{2} * static_cast<std::size_t>(mcgrd), 0);
    const auto link = [&](int j, int ix, int iy) -> int& {
        const auto ind = static_cast<std::size_t>(kgrpnt.at(at(ix, iy)));
        return cross.at(static_cast<std::size_t>(j - 1) + (std::size_t{2} * (ind - 1)));
    };
    if (s.obstacles) {
        for (int iy = 3; iy <= myc - 2; ++iy) {
            link(1, 7, iy) = 1;
        }
        for (int ix = 3; ix <= 6; ++ix) {
            link(2, ix, 9) = 2;
        }
        link(1, 10, 5) = std::numeric_limits<int>::min();
        link(2, 11, 6) = std::numeric_limits<int>::min();
    }

    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mxc = mxc;
    c3.myc = myc;
    c3.mdc = mdc;
    c3.msc = msc;
    c3.mcgrd = mcgrd;
    c3.grav = 9.81F;
    c3.depmin = depmin;
    c3.ddir = ddir;
    c3.frintf = frintf;
    c3.frinth = std::sqrt(sfac);
    c3.pwtail(1) = 4.F;
    c3.pdiffr(1) = s.smpar;
    c3.pdiffr(2) = s.smnum;
    c3.idiffr = 1;
    c3.numobs = s.obstacles ? 2 : 0;
    c3.dx = dx;
    c3.dy = dy;
    c3.cospc = std::cos(alpc);
    c3.sinpc = std::sin(alpc);
    c3.degrad = pi / 180.F;
    m.swcomm2.optg = s.optg;
    m.swcomm2.yoffs = s.spherical ? 52.F : 0.F;
    m.swcomm4.kspher = s.spherical ? 1 : 0;
    m.swcomm4.lendeg = 111194.9F;
    m.ocpcomm4.leverr = s.leverr;
    m.ocpcomm4.maxerr = s.maxerr;
    auto& par = m.m_parall;
    par.lmxf = !s.subdomain;
    par.lmxl = true;
    par.lmyf = true;
    par.lmyl = !s.subdomain;
    par.parll = s.subdomain;
    par.swreal = 7;
    if (s.subdomain) {
        // Neighbours on the left and at the top, which exchange one line of
        // the halo each.
        std::vector<int> iblkad = {2, 11, 0, 0, 12, 0, 0};
        iblkad.at(3) = static_cast<int>(iblkad.size()) + 1;
        iblkad.push_back(myc);
        for (int iy = 1; iy <= myc; ++iy) {
            iblkad.push_back(static_cast<int>(at(4, iy)) + 1);
        }
        for (int iy = 1; iy <= myc; ++iy) {
            iblkad.push_back(static_cast<int>(at(3, iy)) + 1);
        }
        iblkad.at(6) = static_cast<int>(iblkad.size()) + 1;
        iblkad.push_back(mxc);
        for (int ix = 1; ix <= mxc; ++ix) {
            iblkad.push_back(static_cast<int>(at(ix, myc - 3)) + 1);
        }
        for (int ix = 1; ix <= mxc; ++ix) {
            iblkad.push_back(static_cast<int>(at(ix, myc - 2)) + 1);
        }
        par.iblkad.allocate({static_cast<int>(iblkad.size())});
        for (std::size_t i = 0; i < iblkad.size(); ++i) {
            par.iblkad(static_cast<int>(i) + 1) = iblkad[i];
        }
    }
    m.m_diffr.difparam.allocate({mcgrd}, 7.5F);
    m.m_diffr.difpardx.allocate({mcgrd}, -2.5F);
    m.m_diffr.difpardy.allocate({mcgrd}, 3.25F);
    differential::store(m);
    fortran::Io io;

    const std::vector<int> xytst = {1, 1};
    std::vector<float> ac2_ref = ac2;
    difpar(m, io, ac2.data(), spcsig.data(), kgrpnt.data(), dep2.data(), cross.data(),
           xcgrid.data(), ycgrid.data(), xytst.data());
    difpar_(ac2_ref.data(), spcsig.data(), kgrpnt.data(), dep2.data(), cross.data(), xcgrid.data(),
            ycgrid.data(), xytst.data());
    EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "");

    model::Modules after{};
    differential::load(after);
    const auto state = differential::differences(m, after);
    EXPECT_TRUE(state.empty()) << "module state: " << (state.empty() ? "" : state.front());
}

TEST(Difpar, RegularGrid) {
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        Scenario s = make("regular");
        s.seed = seed;
        check(s);
    }
    Scenario s = make("regular, coarse");
    s.dx = 250.F;
    s.dy = 200.F;
    check(s);
    s = make("regular, no smoothing");
    s.smnum = 0.F;
    check(s);
    s = make("regular, strong smoothing");
    s.smpar = 0.45F;
    s.smnum = 10.F;
    check(s);
    // NaN energies, which MAX(ETOT,1.E-8) drops.
    s = make("regular, NaN energies");
    s.nan_every = 7;
    check(s);
    s.smnum = 0.F;
    s.name = "regular, NaN energies, no smoothing";
    check(s);
    // A NaN smoothing coefficient, which makes the smoothed energies NaN, and
    // MAX(EN(1:MCGRD),0.) drops them.
    s = make("regular, NaN smoothing");
    s.smpar = differential::kNaN;
    check(s);
}

TEST(Difpar, SphericalGrid) {
    Scenario s = make("spherical");
    s.spherical = true;
    check(s);
}

TEST(Difpar, CurvilinearGrid) {
    Scenario s = make("curvilinear");
    s.optg = 3;
    check(s);
    s.spherical = true;
    s.name = "curvilinear, spherical";
    check(s);
}

TEST(Difpar, Obstacles) {
    Scenario s = make("obstacles");
    s.obstacles = true;
    check(s);
    s.optg = 3;
    s.name = "obstacles, curvilinear";
    check(s);
}

TEST(Difpar, Subdomain) {
    Scenario s = make("subdomain");
    s.subdomain = true;
    check(s);
    s.obstacles = true;
    s.optg = 3;
    s.name = "subdomain, obstacles, curvilinear";
    check(s);
}

TEST(Difpar, SmallSpectraAndOneDimension) {
    Scenario s = make("three frequencies");
    s.mdc = 4;
    s.msc = 3;
    check(s);
    s = make("one row");
    s.myc = 1;
    s.mxc = 20;
    check(s);
}

TEST(Difpar, StopsAfterAnExchange) {
    Scenario s = make("stop while smoothing");
    s.leverr = 4;
    check(s);
    s = make("stop after the parameter");
    s.leverr = 4;
    s.smnum = 0.F;
    check(s);
    s = make("no stop when MAXERR is -1");
    s.leverr = 4;
    s.maxerr = -1;
    check(s);
}

}  // namespace
}  // namespace barracuda::swan
