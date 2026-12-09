// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXF against the reference: the wave-driven force at output locations
// over small regular, curvilinear, periodic and one-dimensional grids, in
// Cartesian and spherical coordinates, rotated to the user's axes: inside
// grid cells, on their sides and at grid points (within the 0.01 margins
// around grid lines), on the grids' edges and just past them, beyond the
// edges of periodic grids, with dry, land and wave-less corners, in a
// serial run and on one node of a parallel one; and the test and trace
// output (ITEST 80 and 100, IOUTES 20, ITRACE).

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "output/swoexf.hpp"
#include "quantities.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swoexf_(const int* mip, const float* xc, const float* yc, const int* voqr,
                        float* voq, const float* ac2, const float* dep2, const float* spcsig,
                        float* wk, float* cg, const float* spcdir, float* ne, float* ned,
                        const int* kgrpnt, const float* xcgrid, const float* ycgrid,
                        const float* hs, const int* ionod);

namespace barracuda::swan {
namespace {

constexpr std::size_t kMaxPoints = 12;
constexpr std::size_t kNmovar = 171;

// VOQ's columns: XP, YP, XC, YC, the depth and the two of the force.
constexpr int kColumns = 7;

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
    int mdc;
    int msc;
};

// The last two repeat with period 2, so that a location on a grid line in x
// has the same grid line on both sides (JXLO equal to JXUP).
constexpr std::array kGrids{Grid{6, 5, 0, false, 12, 10}, Grid{2, 2, 0, false, 8, 6},
                            Grid{7, 4, 1, false, 16, 8},  Grid{8, 1, 0, true, 10, 7},
                            Grid{3, 6, 0, false, 6, 12},  Grid{2, 3, 1, false, 8, 5},
                            Grid{2, 1, 1, true, 6, 4}};

// The class of a location: on a grid line in x (ONX) or y (ONY), from the
// 0.01 margins and the edges as SWOEXF tells them.
struct Where {
    bool onx = false;
    bool ony = false;
};

Where where(const model::Modules& m, float xc, float yc) {
    const auto on_line = [](float s, int n, bool periodic) {
        const auto j = static_cast<float>(std::lround(s));
        const bool edge = !periodic && (j == 0.F || j == static_cast<float>(n - 1));
        return !edge && s >= j - 0.01F && s <= j + 0.01F;
    };
    const auto& c3 = m.swcomm3;
    return Where{.onx = on_line(xc, c3.mxc, m.swcomm4.kreptx > 0),
                 .ony = c3.oned || on_line(yc, c3.myc, false)};
}

// A case: the model and SWOEXF's arguments, with the reference's copies of
// what SWOEXF changes.
struct Case {
    model::Modules m{};
    int mip = 0;
    std::vector<int> voqr;
    std::vector<float> voq;
    std::vector<float> voq_ref;
    std::vector<float> ac2;
    std::vector<float> dep2;
    std::vector<float> hs;
    std::vector<float> spcsig;
    std::vector<float> spcdir;
    std::vector<int> kgrpnt;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<int> ionod;
    std::array<std::vector<float>, 4> work;  // WK, CG, NE and NED
    std::array<std::vector<float>, 4> work_ref;

    [[nodiscard]] std::size_t nip() const { return static_cast<std::size_t>(mip); }

    // The index in VOQ of location ip, from 0, and column column.
    [[nodiscard]] std::size_t index(std::size_t ip, int column) const {
        return (static_cast<std::size_t>(column - 1) * nip()) + ip;
    }

    // XC and YC are VOQ's columns 3 and 4, as SWOUTP passes them.
    void reference() {
        swoexf_(&mip, &voq_ref[2 * nip()], &voq_ref[3 * nip()], voqr.data(), voq_ref.data(),
                ac2.data(), dep2.data(), spcsig.data(), work_ref[0].data(), work_ref[1].data(),
                spcdir.data(), work_ref[2].data(), work_ref[3].data(), kgrpnt.data(), xcgrid.data(),
                ycgrid.data(), hs.data(), ionod.data());
    }

    void port(fortran::Io& io) {
        swoexf(m, io, mip, &voq[2 * nip()], &voq[3 * nip()], voqr.data(), voq.data(), ac2.data(),
               dep2.data(), spcsig.data(), work[0].data(), work[1].data(), spcdir.data(),
               work[2].data(), work[3].data(), kgrpnt.data(), xcgrid.data(), ycgrid.data(),
               hs.data(), ionod.data());
    }

    // What differs between the sides, given the reference's modules.
    [[nodiscard]] std::string differences(const model::Modules& after) const {
        std::string text = testing::joined(differential::differences(m, after));
        if (const auto s = differential::mismatches<float>(voq, voq_ref); !s.empty()) {
            text += "VOQ: " + s + "\n";
        }
        constexpr std::array names{"WK", "CG", "NE", "NED"};
        for (std::size_t k = 0; k < work.size(); ++k) {
            if (const auto s = differential::mismatches<float>(work[k], work_ref[k]); !s.empty()) {
                text += std::string(names[k]) + ": " + s + "\n";
            }
        }
        return text;
    }
};

// A random case on grid. With all_wet every grid point is wet with waves
// and location 1 lies inside a cell, off its sides: then the test write
// prints no value that SWAN leaves undefined (see swoexf.cpp).
Case random_case(std::mt19937& rng, const Grid& grid, bool all_wet) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    Case c;
    model::Modules& m = c.m;
    testing::set_quantities(m);
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.printf = 33;
    m.ocpcomm4.screen = 34;
    auto& c1 = m.swcomm1;
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    auto& par = m.m_parall;
    c1.ovexcv(4) = pick(0, 1) == 0 ? -99.F : -9.F;
    c1.ovexcv(20) = pick(0, 1) == 0 ? -9.F : 0.F;
    c1.alcq = pick(0, 1) == 0 ? 0.F : (6.F * unit(rng)) - 3.F;
    c1.coscq = std::cos(c1.alcq);
    c1.sincq = std::sin(c1.alcq);

    const float frlow = 0.03F + (0.04F * unit(rng));
    const float frhig = 0.5F + (0.5F * unit(rng));
    const auto g =
        testing::spectral_grid(m, grid.mdc, grid.msc, frlow, frhig, (6.F * unit(rng)) - 3.F);
    c.spcsig = g.spcsig;
    c.spcdir = g.spcdir;
    c3.mxc = grid.mxc;
    c3.myc = grid.myc;
    c3.oned = grid.oned;
    c3.mcgrd = (grid.mxc * grid.myc) + 1;
    c3.depmin = 0.05F;
    c3.grav = 9.81F;
    c3.rho = 1025.F;
    c3.degrad = testing::kPi / 180.F;
    c4.kreptx = grid.kreptx;
    c4.kspher = pick(0, 2) == 0 ? 1 : 0;
    const bool spherical = c4.kspher > 0;
    c4.lendeg = 1.1E5F + (2.E3F * unit(rng));
    c2.yoffs = spherical ? (120.F * unit(rng)) - 60.F : 1000.F * unit(rng);

    // A rotated, stretched and (some of the time) distorted grid: metres,
    // or degrees in spherical coordinates.
    const auto nxy = static_cast<std::size_t>(grid.mxc) * static_cast<std::size_t>(grid.myc);
    const float scale = spherical ? 0.01F + (0.2F * unit(rng)) : 20.F + (500.F * unit(rng));
    const float stretch = 0.5F + unit(rng);
    const float angle = (6.F * unit(rng)) - 3.F;
    const float distortion = pick(0, 1) == 0 ? 0.F : 0.2F * unit(rng);
    c.xcgrid.resize(nxy);
    c.ycgrid.resize(nxy);
    for (int iy = 0; iy < grid.myc; ++iy) {
        for (int ix = 0; ix < grid.mxc; ++ix) {
            const auto k = (static_cast<std::size_t>(iy) * static_cast<std::size_t>(grid.mxc)) +
                           static_cast<std::size_t>(ix);
            const float u = static_cast<float>(ix) + (distortion * (unit(rng) - 0.5F));
            const float v = stretch * (static_cast<float>(iy) + (distortion * (unit(rng) - 0.5F)));
            c.xcgrid[k] = scale * ((u * std::cos(angle)) - (v * std::sin(angle)));
            c.ycgrid[k] = scale * ((u * std::sin(angle)) + (v * std::cos(angle)));
        }
    }

    // Point 1 is SWAN's dummy point, of depth 0; some points are land, dry
    // (some exactly at DEPMIN) or without waves (behind an obstacle), a few
    // with a wave height of NaN, which SWOEXF takes for waves.
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
    c.kgrpnt.resize(nxy);
    for (std::size_t k = 0; k < nxy; ++k) {
        c.kgrpnt[k] = !all_wet && unit(rng) < 0.03F ? 1 : static_cast<int>(k) + 2;
    }
    c.ac2.assign(nspec * mcgrd, 0.F);
    c.dep2.assign(mcgrd, 0.F);
    c.hs.assign(mcgrd, 0.F);
    for (std::size_t ip = 1; ip < mcgrd; ++ip) {
        const auto spectrum = testing::jonswap(g, 0.5F + (4.F * unit(rng)),
                                               4.F + (12.F * unit(rng)), 6.3F * unit(rng), rng);
        for (std::size_t k = 0; k < nspec; ++k) {
            c.ac2[(ip * nspec) + k] = spectrum[k];
        }
        c.dep2[ip] = 0.3F + (40.F * unit(rng));
        c.hs[ip] = 0.1F + (3.F * unit(rng));
        if (!all_wet) {
            const int kind = pick(0, 59);
            if (kind == 0) {
                c.dep2[ip] = c3.depmin;
            } else if (kind == 1) {
                c.dep2[ip] = c3.depmin - unit(rng);
            } else if (kind == 2) {
                c.hs[ip] = 0.F;
            } else if (kind == 3) {
                c.hs[ip] = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    // Locations anywhere over the grid and a little past its edges (well
    // past them where it repeats); at grid points and on grid lines, inside
    // or outside their 0.01 margins; at the edges, just inside and just
    // outside the margins there. In 1D, YC is 0 or near it.
    c.mip = static_cast<int>(kMaxPoints) - pick(0, 4);
    const std::size_t nip = c.nip();
    c.voqr.assign(kNmovar, 0);
    c.voqr[0] = 1;
    c.voqr[1] = 2;
    c.voqr[23] = 3;
    c.voqr[24] = 4;
    c.voqr[3] = 5;
    c.voqr[19] = 6;
    c.voq.resize(nip * static_cast<std::size_t>(kColumns));
    for (float& value : c.voq) {
        value = (10.F * unit(rng)) - 1.F;
    }
    const float xlow = grid.kreptx == 0 ? -0.3F : -2.5F;
    const float xhigh = static_cast<float>(grid.mxc - 1) + (grid.kreptx == 0 ? 0.3F : 2.5F);
    std::uniform_real_distribution<float> xs(xlow, xhigh);
    std::uniform_real_distribution<float> ys(-0.3F, static_cast<float>(grid.myc - 1) + 0.3F);
    const std::array margins{0.F, -0.0099F, 0.0099F, -0.0101F, 0.0101F, -0.005F, 0.003F};
    const auto margin = [&] { return margins[static_cast<std::size_t>(pick(0, 6))]; };
    for (std::size_t ip = 0; ip < nip; ++ip) {
        float xc = xs(rng);
        float yc = grid.oned ? 0.F : ys(rng);
        const int kind = pick(0, 9);
        if (kind <= 1) {
            xc = static_cast<float>(pick(grid.kreptx == 0 ? 0 : -2, grid.mxc + 1)) + margin();
        }
        if (kind == 1 || kind == 2) {
            yc = static_cast<float>(pick(0, grid.myc - 1)) + margin();
        }
        if (kind == 3) {
            xc = (pick(0, 1) == 0 ? 0.F : static_cast<float>(grid.mxc - 1)) + margin();
        }
        if (kind == 4) {
            yc = (pick(0, 1) == 0 ? 0.F : static_cast<float>(grid.myc - 1)) + margin();
        }
        if (grid.oned && kind != 4) {
            yc = 0.F;
        }
        if (ip == 0 && all_wet) {
            const auto inside = [&](int n) {
                return static_cast<float>(pick(0, n - 2)) + 0.05F + (0.4F * unit(rng)) +
                       (pick(0, 1) == 0 ? 0.F : 0.5F);
            };
            xc = inside(grid.mxc);
            yc = inside(grid.myc);
        }
        c.voq[c.index(ip, 3)] = xc;
        c.voq[c.index(ip, 4)] = yc;
        // The depth at the location: some dry, some the exception value.
        float& depth = c.voq[c.index(ip, 5)];
        depth = 0.3F + (40.F * unit(rng));
        if (ip > 0 || !all_wet) {
            const int dry = pick(0, 14);
            depth = dry == 0 ? 0.F : dry == 1 ? -unit(rng) : dry == 2 ? c1.ovexcv(4) : depth;
        }
    }

    // A serial run, or one of four nodes with IONOD marking the locations
    // of its own and other subdomains.
    par.parll = pick(0, 1) == 1;
    par.inode = par.parll ? pick(1, 4) : 1;
    par.iammaster = par.inode == 1;
    c.ionod.resize(nip);
    for (std::size_t ip = 0; ip < nip; ++ip) {
        c.ionod[ip] = par.parll && (ip > 0 || !all_wet) && pick(0, 3) == 0 ? pick(1, 4) : par.inode;
    }

    // KSCIP1's work arrays start with values SWOEXF never reads.
    for (auto& w : c.work) {
        w.resize(static_cast<std::size_t>(g.msc));
        for (float& value : w) {
            value = 100.F * unit(rng);
        }
    }
    c.work_ref = c.work;
    c.voq_ref = c.voq;
    return c;
}

TEST(Swoexf, MatchesReference) {
    std::mt19937 rng(5150);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int computed = 0;
    int exceptions = 0;
    int onx = 0;
    int ony = 0;
    int both = 0;
    int neither = 0;
    int spherical = 0;
    int wrapped = 0;
    int other_node = 0;
    int oned = 0;
    int same_x = 0;
    int same_xy = 0;
    int icase = 0;
    for (const Grid& grid : kGrids) {
        for (int k = 0; k < 60; ++k, ++icase) {
            Case c = random_case(rng, grid, false);
            differential::store(c.m);
            c.reference();
            model::Modules after{};
            differential::load(after);
            {
                fortran::Io io;
                c.port(io);
            }
            EXPECT_EQ(c.differences(after), "") << icase;

            const float excv = c.m.swcomm1.ovexcv(20);
            for (std::size_t ip = 0; ip < c.nip(); ++ip) {
                const float fx = c.voq_ref[c.index(ip, 6)];
                if (std::bit_cast<std::uint32_t>(fx) == std::bit_cast<std::uint32_t>(excv)) {
                    ++exceptions;
                    const bool parll = c.m.m_parall.parll;
                    other_node += static_cast<int>(parll && c.ionod[ip] != c.m.m_parall.inode);
                    continue;
                }
                ++computed;
                const float xc = c.voq[c.index(ip, 3)];
                const Where w = where(c.m, xc, c.voq[c.index(ip, 4)]);
                onx += static_cast<int>(w.onx && !w.ony);
                ony += static_cast<int>(w.ony && !w.onx && !grid.oned);
                both += static_cast<int>(w.onx && w.ony && !grid.oned);
                neither += static_cast<int>(!w.onx && !w.ony);
                spherical += static_cast<int>(c.m.swcomm4.kspher > 0);
                wrapped += static_cast<int>(grid.kreptx > 0 &&
                                            (xc < 0.F || xc > static_cast<float>(grid.mxc - 1)));
                oned += static_cast<int>(grid.oned);
                const bool period2 = grid.kreptx > 0 && grid.mxc == 2 && w.onx;
                same_x += static_cast<int>(period2 && !grid.oned);
                same_xy += static_cast<int>(period2 && grid.oned);
            }
        }
    }
    EXPECT_GT(computed, 850);
    EXPECT_GT(exceptions, 1200);
    EXPECT_GT(onx, 60);
    EXPECT_GT(ony, 25);
    EXPECT_GT(both, 15);
    EXPECT_GT(neither, 430);
    EXPECT_GT(spherical, 250);
    EXPECT_GT(wrapped, 280);
    EXPECT_GT(other_node, 190);
    EXPECT_GT(oned, 330);
    EXPECT_GT(same_x, 30);
    EXPECT_GT(same_xy, 30);
}

TEST(Swoexf, TestOutputMatchesReference) {
    std::mt19937 rng(5727);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    constexpr std::array itests{0, 80, 100};
    constexpr std::array grids{0, 1, 2, 4};
    for (std::size_t icase = 0; icase < 18; ++icase) {
        const Grid& grid = kGrids[static_cast<std::size_t>(grids[icase % grids.size()])];
        Case c = random_case(rng, grid, true);
        auto& c4 = c.m.ocpcomm4;
        c4.itest = itests[icase % 3];
        c.m.swcomm4.ioutes = (icase / 3) % 2 == 0 ? 0 : 20;
        const bool trace = icase >= 12;
        c4.ltrace = trace;
        c4.itrace = trace ? 5000 : 0;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(c.m);
                c.reference();
                differential::load(after);
            },
            [&](fortran::Io& io) { c.port(io); }, [&] { return c.differences(after); });
        EXPECT_EQ(written.differences, "") << icase;
        const bool quiet = !trace && c4.itest < 80 && c.m.swcomm4.ioutes < 20;
        EXPECT_EQ(written.files.empty(), quiet) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
