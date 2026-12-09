// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXD against the reference: every quantity it computes, at locations
// over small regular grids with land and dry points and obstacles, off the
// grids, at their points and in the 0.01 margins around them, repeating in
// x or one-dimensional, in Cartesian and spherical coordinates; from fields
// SWAN keeps or not (J index 1), with constant or variable wind, friction,
// water level, air-sea temperature difference and ice, with and without
// currents, setup and diffraction, in m2/s or W/m2; the locations in this
// node's subdomain in parallel runs, also for BLKV output; and what the
// vertices of an unstructured grid (LCOMPGRD) get without interpolation;
// a point set without points; and the file a parallel run on an
// unstructured grid writes for locations other than its vertices.
// Cases with the test output of ITEST and IOUTES, or the trace, compare the
// files they write too.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "compda_fields.hpp"
#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "output/swoexd.hpp"
#include "quantities.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swoexd_(const char* rtype, const int* oqproc, const int* mip, const float* xc,
                        const float* yc, const int* voqr, float* voq, const float* compda,
                        const int* kgrpnt, const float* force, const int* cross, int* ionod,
                        const int* irq, std::size_t rtype_len);

namespace barracuda::swan {
namespace {

using Field = testing::CompdaField;
constexpr const auto& kFields = testing::kCompdaFields;
constexpr const auto& kOptionalFields = testing::kOptionalCompdaFields;

// The quantities SWOEXD computes, but for the force (20), which it has only
// on unstructured grids, by an interpolation not yet ported; and those of
// them it always interpolates, which the unstructured grids here cannot
// have.
constexpr std::array kComputed{3,  4,  5,  6,  7,  8,  9,  26, 27, 30, 31, 34, 35, 36, 37, 38, 39,
                               41, 45, 46, 49, 50, 51, 52, 54, 55, 56, 57, 60, 61, 62, 63, 64, 65,
                               66, 67, 68, 69, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 82, 83};
constexpr std::array kInterpolated{4, 6, 7, 8, 9, 30, 31, 34, 45, 52, 83};

constexpr std::size_t kNmovar = 171;
constexpr std::size_t kMaxPoints = 12;

// The index of quantity ivtype in OQPROC and VOQR.
constexpr std::size_t q(int ivtype) {
    return static_cast<std::size_t>(ivtype - 1);
}

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
    bool unstructured;
};

constexpr std::array kGrids{Grid{10, 9, 0, false, false}, Grid{12, 8, 1, false, false},
                            Grid{9, 1, 0, true, false}, Grid{4, 3, 0, false, false},
                            Grid{11, 1, 0, false, true}};

// A case: the model and SWOEXD's arguments, with the reference's copies, and
// the inputs, of what SWOEXD changes.
struct Case {
    model::Modules m{};
    std::string rtype;
    int mip = 0;
    int irq = 0;
    bool nan_depth = false;
    std::vector<int> voqr;
    std::array<bool, kNmovar> oqproc{};
    std::array<int, kNmovar> oqproc_ref{};
    std::vector<float> voq;
    std::vector<float> voq_in;
    std::vector<float> voq_ref;
    std::vector<float> compda;
    std::vector<int> kgrpnt;
    std::array<bool, 4 * kMaxPoints> cross{};
    std::array<int, 4 * kMaxPoints> cross_ref{};
    std::vector<int> ionod;
    std::vector<int> ionod_in;
    std::vector<int> ionod_ref;
    std::array<float, 2> force{};

    [[nodiscard]] std::size_t nip() const { return static_cast<std::size_t>(mip); }

    // The index in VOQ of location ip, from 0, and quantity ivtype.
    [[nodiscard]] std::size_t index(std::size_t ip, int ivtype, int offset = 0) const {
        const int column = voqr[q(ivtype)] + offset;
        return (static_cast<std::size_t>(column - 1) * nip()) + ip;
    }

    // XC and YC are VOQ's columns 3 and 4, as SWOUTP passes them.
    void reference() {
        swoexd_(rtype.data(), oqproc_ref.data(), &mip, &voq_ref[2 * nip()], &voq_ref[3 * nip()],
                voqr.data(), voq_ref.data(), compda.data(), kgrpnt.data(), force.data(),
                cross_ref.data(), ionod_ref.data(), &irq, rtype.size());
    }

    void port(fortran::Io& io) {
        swoexd(m, io, rtype, oqproc.data(), mip, &voq[2 * nip()], &voq[3 * nip()], voqr.data(),
               voq.data(), compda.data(), kgrpnt.data(), force.data(), cross.data(), ionod.data(),
               irq);
    }

    // What differs between the sides, given the reference's modules.
    [[nodiscard]] std::string differences(const model::Modules& after) const {
        std::string text = testing::joined(differential::differences(m, after));
        if (const auto s = differential::mismatches<float>(voq, voq_ref); !s.empty()) {
            text += "VOQ: " + s + "\n";
        }
        if (const auto s = differential::mismatches<int>(ionod, ionod_ref); !s.empty()) {
            text += "IONOD: " + s + "\n";
        }
        return text;
    }
};

Case random_case(std::mt19937& rng, const Grid& grid) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    const bool regular = !grid.unstructured;
    Case c;
    model::Modules& m = c.m;
    testing::set_quantities(m);
    auto& c1 = m.swcomm1;
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    auto& par = m.m_parall;
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.printf = 33;
    m.ocpcomm4.screen = 34;
    c3.mxc = grid.mxc;
    c3.myc = grid.myc;
    c3.mcgrd = (grid.mxc * grid.myc) + (regular ? 1 : 0);
    c3.oned = grid.oned;
    c4.kreptx = grid.kreptx;
    c2.optg = regular ? 1 : 5;
    m.outp_data.lcompgrd = grid.unstructured;
    c3.depmin = 0.05F;
    c3.grav = 9.81F;
    c3.rho = 1025.F;
    c3.pi = 4.F * std::atan(1.F);
    c3.degrad = c3.pi / 180.F;
    c4.lendeg = 1.11E5F;
    c4.kspher = pick(0, 2) == 0 ? 1 : 0;
    const bool spherical = c4.kspher > 0;
    c2.xoffs = spherical ? 4.F * unit(rng) : 1000.F * unit(rng);
    c2.yoffs = spherical ? 30.F + (30.F * unit(rng)) : 1000.F * unit(rng);
    c1.alcq = pick(0, 1) == 0 ? 0.F : (0.6F * unit(rng)) - 0.3F;
    c1.coscq = std::cos(c1.alcq);
    c1.sincq = std::sin(c1.alcq);
    c1.inrhog = pick(0, 1);
    c1.outpar(1) = 3600.F * unit(rng);
    m.timecomm.timco = 1.E6 * static_cast<double>(unit(rng));

    // Fields constant or variable, given or not; on the unstructured grid
    // only those SWOEXD needs no interpolation for. Constant ice and
    // friction at times the exception value.
    c3.icur = regular ? pick(0, 1) : 0;
    c2.varwi = regular && pick(0, 1) == 1;
    c2.varfr = regular && pick(0, 1) == 1;
    c2.varwlv = regular && pick(0, 1) == 1;
    c2.varast = regular && pick(0, 1) == 1;
    c2.varaice = regular && pick(0, 1) == 1;
    c3.lsetup = regular ? pick(0, 1) : 0;
    c3.idiffr = regular ? pick(0, 1) : 0;
    c3.u10 = 20.F * unit(rng);
    c3.wdip = 6.3F * unit(rng);
    c3.ibot = std::array{0, 1, 2, 3, 5}[static_cast<std::size_t>(pick(0, 4))];
    const bool excepted_friction = pick(0, 9) == 0;
    for (int k = 1; k <= model::Swcomm3::mbot; ++k) {
        c3.pbot(k) = excepted_friction ? c1.ovexcv(27) : 0.01F + (0.1F * unit(rng));
    }
    c3.wlev = (2.F * unit(rng)) - 1.F;
    c3.pice(1) = pick(0, 4) == 0 ? c1.ovexcv(77) : unit(rng);
    c3.pice(2) = 2.F * unit(rng);
    c3.psurf(2) = 0.5F + (0.3F * unit(rng));

    // Every field in its own COMPDA column, in a random order.
    std::vector<int> columns(kFields.size() + kOptionalFields.size());
    std::iota(columns.begin(), columns.end(), 2);
    std::shuffle(columns.begin(), columns.end(), rng);
    c3.mcmvar = static_cast<int>(columns.size()) + 1;
    auto column = columns.begin();
    for (const Field j : kFields) {
        c3.*j = *column++;
    }
    for (const Field j : kOptionalFields) {
        c3.*j = regular && pick(0, 3) != 0 ? *column : 1;
        ++column;
    }
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    c.compda.resize(mcgrd * static_cast<std::size_t>(c3.mcmvar));
    for (float& value : c.compda) {
        value = (10.F * unit(rng)) - 2.F;
    }
    // Depths, a few at or below DEPMIN, some of those 0, which stay dry
    // where SWOEXD lowers DEPMIN below the lowest depth; at times NaN at the
    // dummy point, which SWIPOL never reads but MINVAL does.
    const auto depth = [&](std::size_t ip) -> float& {
        return c.compda[(static_cast<std::size_t>(c3.jdp2 - 1) * mcgrd) + ip];
    };
    for (std::size_t ip = 0; ip < mcgrd; ++ip) {
        const float u = unit(rng);
        depth(ip) = u < 0.03F   ? 0.F
                    : u < 0.08F ? 0.05F - (0.5F * unit(rng))
                                : 0.5F + (60.F * unit(rng));
    }
    c.nan_depth = regular && pick(0, 3) == 0;
    if (c.nan_depth) {
        depth(0) = std::numeric_limits<float>::quiet_NaN();
    }
    if (c3.idiffr == 1) {
        auto& difparam = m.m_diffr.difparam;
        difparam.allocate({fortran::Bounds(1, c3.mcgrd)});
        for (int ip = 1; ip <= c3.mcgrd; ++ip) {
            difparam(ip) = 0.5F + unit(rng);
        }
    }

    // Point 1 of a regular grid is SWAN's dummy point; some points are land.
    c.kgrpnt.resize(static_cast<std::size_t>(grid.mxc) * static_cast<std::size_t>(grid.myc));
    for (std::size_t k = 0; k < c.kgrpnt.size(); ++k) {
        c.kgrpnt[k] = regular && unit(rng) < 0.08F ? 1 : static_cast<int>(k) + (regular ? 2 : 1);
    }

    // VOQR: XP, YP, XC and YC in columns 1 to 4, as SWOUTP has them, then
    // a column (two for vectors) for every other quantity.
    c.voqr.assign(kNmovar, 0);
    c.voqr[q(1)] = 1;
    c.voqr[q(2)] = 2;
    c.voqr[q(24)] = 3;
    c.voqr[q(25)] = 4;
    int ncol = 4;
    for (const auto& quantity : testing::kQuantities) {
        int& col = c.voqr[q(quantity.ivtype)];
        if (col == 0) {
            col = ncol + 1;
            ncol += quantity.ovsvty == 3 ? 2 : 1;
        }
    }
    for (std::size_t k = 0; k < kNmovar; ++k) {
        c.oqproc[k] = pick(0, 2) != 0;
    }
    if (grid.unstructured) {
        c.oqproc[q(20)] = false;
        for (const int ivtype : kInterpolated) {
            c.oqproc[q(ivtype)] = false;
        }
    }
    std::transform(c.oqproc.begin(), c.oqproc.end(), c.oqproc_ref.begin(),
                   [](bool b) { return static_cast<int>(b); });

    // Locations over the grid and off it, at its points, in the 0.01 margin
    // around them; on the unstructured grid its vertices. The user
    // coordinates at times the exception value.
    c.mip = regular ? pick(1, static_cast<int>(kMaxPoints)) : c3.mcgrd;
    const std::size_t nip = c.nip();
    c.voq.resize(nip * static_cast<std::size_t>(ncol));
    for (float& value : c.voq) {
        value = (10.F * unit(rng)) - 1.F;
    }
    std::uniform_real_distribution<float> xs(-0.7F, static_cast<float>(grid.mxc) + 0.3F);
    std::uniform_real_distribution<float> ys(-0.7F, static_cast<float>(grid.myc) + 0.3F);
    const std::array edges{-0.0101F, -0.0099F, 0.0099F, 0.0101F};
    for (std::size_t ip = 0; ip < nip; ++ip) {
        float xc = static_cast<float>(ip);
        float yc = 0.F;
        if (regular) {
            xc = xs(rng);
            yc = grid.oned ? 0.F : ys(rng);
            const int where = pick(0, 9);
            if (where <= 2) {
                xc = static_cast<float>(pick(0, grid.mxc - 1));
                yc = grid.oned ? 0.F : static_cast<float>(pick(0, grid.myc - 1));
            }
            if (where == 2) {
                const float e = edges[static_cast<std::size_t>(pick(0, 3))];
                if (grid.oned || pick(0, 1) == 0) {
                    xc += e;
                } else {
                    yc += e;
                }
            }
        }
        c.voq[c.index(ip, 1)] = spherical ? 0.01F * xc : (100.F * xc) + 5.F;
        c.voq[c.index(ip, 2)] = spherical ? 0.01F * yc : (100.F * yc) + 7.F;
        if (pick(0, 19) == 0) {
            const int ivtype = pick(1, 2);
            c.voq[c.index(ip, ivtype)] = c1.ovexcv(ivtype);
        }
        c.voq[c.index(ip, 24)] = xc;
        c.voq[c.index(ip, 25)] = yc;
    }
    for (std::size_t k = 0; k < c.cross.size(); ++k) {
        c.cross[k] = unit(rng) < 0.05F;
        c.cross_ref[k] = static_cast<int>(c.cross[k]);
    }

    // A serial run, or one of four nodes, with subdomains at the domain's
    // edges or not; IONOD as SWOUTP sets it.
    par.parll = pick(0, 1) == 1;
    par.inode = par.parll ? pick(1, 4) : 1;
    par.iammaster = par.inode == 1;
    par.lmxf = pick(0, 1) == 1;
    par.lmxl = pick(0, 1) == 1;
    par.lmyf = pick(0, 1) == 1;
    par.lmyl = pick(0, 1) == 1;
    c.rtype = std::array{"TABP", "BLKP", "BLKV", "SPEC"}[static_cast<std::size_t>(pick(0, 3))];
    c.irq = pick(1, 9);
    c.ionod.assign(nip, par.parll ? -999 : 1);

    c.voq_in = c.voq;
    c.voq_ref = c.voq;
    c.ionod_in = c.ionod;
    c.ionod_ref = c.ionod;
    return c;
}

TEST(Swoexd, MatchesReference) {
    std::mt19937 rng(1467);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::array<int, kNmovar + 1> computed{};
    int exceptions = 0;
    int wet = 0;
    int nan_minval = 0;
    int spherical = 0;
    int marked = 0;
    int unmarked = 0;
    int marked_vertices = 0;
    int icase = 0;
    for (const Grid& grid : kGrids) {
        for (int k = 0; k < 60; ++k, ++icase) {
            Case c = random_case(rng, grid);
            differential::store(c.m);
            c.reference();
            model::Modules after{};
            differential::load(after);
            {
                fortran::Io io;
                c.port(io);
            }
            EXPECT_EQ(c.differences(after), "") << icase;

            const auto& c1 = c.m.swcomm1;
            const auto& par = c.m.m_parall;
            const auto value = [&c](std::size_t ip, int ivtype) {
                return c.voq_ref[c.index(ip, ivtype)];
            };
            nan_minval += static_cast<int>(c.nan_depth && c.oqproc[q(52)]);
            for (std::size_t ip = 0; ip < c.nip(); ++ip) {
                for (const int ivtype : kComputed) {
                    if (!c.oqproc[q(ivtype)]) {
                        continue;
                    }
                    if (value(ip, ivtype) == c1.ovexcv(ivtype)) {
                        ++exceptions;
                    } else if (value(ip, ivtype) != c.voq_in[c.index(ip, ivtype)]) {
                        ++computed[static_cast<std::size_t>(ivtype)];
                    }
                }
                if (c.oqproc[q(4)] && value(ip, 4) == c1.ovexcv(4) && c.oqproc[q(52)] &&
                    value(ip, 52) != c1.ovexcv(52)) {
                    ++wet;
                }
                spherical += static_cast<int>(c.m.swcomm4.kspher > 0 && c.oqproc[q(3)] && ip > 0);
                if (par.parll) {
                    const bool own = c.ionod_ref[ip] == par.inode;
                    marked += static_cast<int>(own);
                    unmarked += static_cast<int>(!own);
                    marked_vertices += static_cast<int>(own && grid.unstructured);
                }
            }
        }
    }
    for (const int ivtype : kComputed) {
        EXPECT_GT(computed[static_cast<std::size_t>(ivtype)], 150) << ivtype;
    }
    EXPECT_GT(exceptions, 2000);
    EXPECT_GT(wet, 20);
    EXPECT_GT(nan_minval, 10);
    EXPECT_GT(spherical, 200);
    EXPECT_GT(marked, 100);
    EXPECT_GT(unmarked, 100);
    EXPECT_GT(marked_vertices, 10);
}

TEST(Swoexd, TestOutputMatchesReference) {
    std::mt19937 rng(2941);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    constexpr std::array itests{0, 60, 120};
    constexpr std::array levels{0, 10, 20};
    for (std::size_t icase = 0; icase < 27; ++icase) {
        Case c = random_case(rng, kGrids[icase % kGrids.size()]);
        auto& c4 = c.m.ocpcomm4;
        c4.itest = itests[icase % 3];
        c.m.swcomm4.ioutes = levels[(icase / 3) % 3];
        const bool trace = icase / 9 == 1;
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
        const bool quiet = !trace && c4.itest < 50 && c.m.swcomm4.ioutes < 10;
        EXPECT_EQ(written.files.empty(), quiet) << icase;
    }
}

// A point set without points, as SWOUTP passes it: a VOQ of no elements,
// which SWOEXD must not index, with and without test output.
TEST(Swoexd, EmptyPointSet) {
    std::mt19937 rng(3307);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (std::size_t icase = 0; icase < 8; ++icase) {
        Case c = random_case(rng, kGrids[icase % 4]);
        c.mip = 0;
        c.voq.assign(1, 0.F);
        c.voq_ref = c.voq;
        c.ionod.clear();
        c.ionod_ref.clear();
        c.m.ocpcomm4.itest = icase < 4 ? 0 : 120;
        c.m.swcomm4.ioutes = icase < 4 ? 0 : 20;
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
    }
}

// The file of a parallel run on an unstructured grid whose locations are
// not its vertices, which FOR opens: the request's number and the number of
// this node's vertices, 0 without METIS. Each point set is empty, as its
// points would need SwanFindPoint, not ported yet. At error level 4 the run
// stops once the file is open.
TEST(Swoexd, WritesTheOutputSetOfAParallelRun) {
    std::mt19937 rng(2919);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (std::size_t icase = 0; icase < 4; ++icase) {
        Case c = random_case(rng, kGrids[4]);
        model::Modules& m = c.m;
        m.outp_data.lcompgrd = false;
        m.m_parall.parll = true;
        m.m_parall.inode = static_cast<int>(icase) + 1;
        m.m_parall.iammaster = icase == 0;
        m.ocpcomm4.leverr = icase == 3 ? 4 : 0;
        // FOR's unit numbers, as OCPINI sets them.
        m.ocpcomm4.iunmin = 0;
        m.ocpcomm4.iunmax = 99999;
        m.ocpcomm4.funlo = 21;
        m.ocpcomm4.funhi = 99999;
        c.mip = 0;
        c.voq.assign(1, 0.F);
        c.voq_ref = c.voq;
        c.ionod.clear();
        c.ionod_ref.clear();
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
        EXPECT_TRUE(written.files.contains("output.set-00" + std::to_string(icase + 1))) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
