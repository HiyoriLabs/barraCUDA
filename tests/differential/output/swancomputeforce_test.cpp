// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanComputeForce against the reference: the wave-induced force at the
// vertices of random unstructured grids (jittered, stretched and rotated
// rectangles split into triangles, numbered at random) in Cartesian and
// spherical coordinates: at boundary vertices, around dry vertices (some
// exactly at DEPMIN) and around vertices without waves (a wave height of
// zero, or NaN, which counts as waves); and the error for a centroid dual of
// negative or zero area, and the trace output (ITRACE) on the master node
// and off it.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "output/swancomputeforce.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swancomputeforce_(float* fx, float* fy, const float* ac2, const float* dep2,
                                  const float* hs, const float* spcsig, const float* spcdir);

namespace barracuda::swan {
namespace {

using model::SwanGridobjects;

// A rectangle of nx by ny vertices, and the spectral grid.
struct Shape {
    int nx;
    int ny;
    int mdc;
    int msc;
};

constexpr std::array kShapes{Shape{3, 3, 12, 10}, Shape{5, 4, 8, 6}, Shape{7, 6, 16, 8},
                             Shape{4, 7, 6, 12}};

struct Point {
    float x = 0.F;
    float y = 0.F;
};

// The cells around an interior vertex: counterclockwise, as SWAN orders
// them, clockwise, or none.
enum class Ring : std::uint8_t { counterclockwise, clockwise, empty };

// A random unstructured grid in m: a rectangle of shape's vertices, jittered,
// stretched and rotated, each quadrilateral split into two triangles along a
// random diagonal, with vertices and cells numbered at random. The cells
// around a vertex start at a random one, each pointing to the next
// (NEXTCELL). With faulty, the cells around some interior vertices run
// clockwise, or there are none. The attributes SwanComputeForce never reads
// hold other valid values.
void random_grid(std::mt19937& rng, model::Modules& m, const Shape& shape, bool faulty) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    const int nverts = shape.nx * shape.ny;
    m.swangriddata.nverts = nverts;
    const auto nv = static_cast<std::size_t>(nverts);

    // SWAN's number of the vertex at (ix, iy); by number, the vertex's
    // place and whether it lies on the boundary.
    std::vector<int> number(nv);
    std::iota(number.begin(), number.end(), 1);
    std::ranges::shuffle(number, rng);
    const auto at = [&](int ix, int iy) {
        const auto k = static_cast<std::size_t>(ix) +
                       (static_cast<std::size_t>(shape.nx) * static_cast<std::size_t>(iy));
        return number[k];
    };
    std::vector<Point> point(nv + 1);
    std::vector<bool> boundary(nv + 1);
    const bool spherical = m.swcomm4.kspher > 0;
    const float scale = spherical ? 0.01F + (0.2F * unit(rng)) : 20.F + (500.F * unit(rng));
    const float stretch = 0.5F + unit(rng);
    const float angle = (6.F * unit(rng)) - 3.F;
    for (int iy = 0; iy < shape.ny; ++iy) {
        for (int ix = 0; ix < shape.nx; ++ix) {
            const float u = static_cast<float>(ix) + (0.4F * (unit(rng) - 0.5F));
            const float v = stretch * (static_cast<float>(iy) + (0.4F * (unit(rng) - 0.5F)));
            const auto iv = static_cast<std::size_t>(at(ix, iy));
            point[iv] = Point{.x = scale * ((u * std::cos(angle)) - (v * std::sin(angle))),
                              .y = scale * ((u * std::sin(angle)) + (v * std::cos(angle)))};
            boundary[iv] = ix == 0 || iy == 0 || ix == shape.nx - 1 || iy == shape.ny - 1;
        }
    }

    // The triangles, counterclockwise from a random corner, in random order.
    std::vector<std::array<int, 3>> triangles;
    const auto add = [&](int a, int b, int c) {
        const std::array corners{a, b, c};
        const auto r = static_cast<std::size_t>(pick(0, 2));
        triangles.push_back(std::array{corners[r], corners[(r + 1) % 3], corners[(r + 2) % 3]});
    };
    for (int iy = 0; iy + 1 < shape.ny; ++iy) {
        for (int ix = 0; ix + 1 < shape.nx; ++ix) {
            const int a = at(ix, iy);
            const int b = at(ix + 1, iy);
            const int c = at(ix + 1, iy + 1);
            const int d = at(ix, iy + 1);
            if (pick(0, 1) == 0) {
                add(a, b, c);
                add(a, c, d);
            } else {
                add(a, b, d);
                add(b, c, d);
            }
        }
    }
    std::ranges::shuffle(triangles, rng);
    const int ncells = static_cast<int>(triangles.size());

    auto& grid = m.swangridobjects.gridobject;
    grid.cell_grid.allocate({fortran::Bounds{ncells}});
    std::vector<Point> centroid(triangles.size() + 1);
    for (int ic = 1; ic <= ncells; ++ic) {
        const auto& t = triangles[static_cast<std::size_t>(ic - 1)];
        const Point& p1 = point[static_cast<std::size_t>(t[0])];
        const Point& p2 = point[static_cast<std::size_t>(t[1])];
        const Point& p3 = point[static_cast<std::size_t>(t[2])];
        Point& g = centroid[static_cast<std::size_t>(ic)];
        g = Point{.x = (p1.x + p2.x + p3.x) / 3.F, .y = (p1.y + p2.y + p3.y) / 3.F};
        model::Celltype& cell = grid.cell_grid(ic);
        cell.nov = 3;
        cell.nof = 3;
        cell.active = true;
        cell.atti(SwanGridobjects::cellid) = ic;
        cell.atti(SwanGridobjects::cmarker) = pick(0, 1);
        cell.atti(SwanGridobjects::nextcell) = pick(1, ncells);
        cell.atti(SwanGridobjects::cellv1) = t[0];
        cell.atti(SwanGridobjects::cellv2) = t[1];
        cell.atti(SwanGridobjects::cellv3) = t[2];
        cell.attr(SwanGridobjects::cellarea) = scale * scale * unit(rng);
        cell.attr(SwanGridobjects::cellcx) = g.x;
        cell.attr(SwanGridobjects::cellcy) = g.y;
        cell.attr(SwanGridobjects::cellccx) = g.x + (scale * (unit(rng) - 0.5F));
        cell.attr(SwanGridobjects::cellccy) = g.y + (scale * (unit(rng) - 0.5F));
    }

    std::vector<std::vector<int>> around(nv + 1);
    for (int ic = 1; ic <= ncells; ++ic) {
        for (const int iv : triangles[static_cast<std::size_t>(ic - 1)]) {
            around[static_cast<std::size_t>(iv)].push_back(ic);
        }
    }
    std::vector<Ring> rings(nv + 1, Ring::counterclockwise);
    if (faulty) {
        std::vector<std::size_t> interior;
        for (std::size_t iv = 1; iv <= nv; ++iv) {
            if (!boundary[iv]) {
                interior.push_back(iv);
            }
        }
        for (const std::size_t iv : interior) {
            const int k = pick(0, 5);
            rings[iv] = k == 0 ? Ring::clockwise : k == 1 ? Ring::empty : Ring::counterclockwise;
        }
        const int last = static_cast<int>(interior.size()) - 1;
        rings[interior[static_cast<std::size_t>(pick(0, last))]] =
            pick(0, 1) == 0 ? Ring::clockwise : Ring::empty;
    }
    grid.vert_grid.allocate({fortran::Bounds{nverts}});
    for (int iv = 1; iv <= nverts; ++iv) {
        const auto k = static_cast<std::size_t>(iv);
        const Point& p = point[k];
        std::vector<int>& ring = around[k];
        std::ranges::sort(ring, {}, [&](int ic) {
            const Point& g = centroid[static_cast<std::size_t>(ic)];
            return std::atan2(static_cast<double>(g.y - p.y), static_cast<double>(g.x - p.x));
        });
        std::ranges::rotate(ring, ring.begin() + pick(0, static_cast<int>(ring.size()) - 1));
        if (rings[k] == Ring::clockwise) {
            std::ranges::reverse(ring);
        } else if (rings[k] == Ring::empty) {
            ring.clear();
        }

        model::Verttype& vert = grid.vert_grid(iv);
        vert.active = true;
        vert.fullupdated = pick(0, 1) == 1;
        vert.atti(SwanGridobjects::vertid) = iv;
        vert.atti(SwanGridobjects::vmarker) = boundary[k] ? 1 : 0;
        vert.atti(SwanGridobjects::vbc) = 0;
        vert.atti(SwanGridobjects::vertf1) = pick(1, 3 * nverts);
        vert.atti(SwanGridobjects::vertf2) = pick(1, 3 * nverts);
        vert.atti(SwanGridobjects::bpol) = boundary[k] ? 1 : 0;
        vert.attr(SwanGridobjects::vertx) = p.x;
        vert.attr(SwanGridobjects::verty) = p.y;
        vert.noc = static_cast<int>(ring.size());
        for (std::size_t j = 0; j < ring.size(); ++j) {
            model::Celltype& cell = vert.cell(static_cast<int>(j) + 1);
            cell = grid.cell_grid(pick(1, ncells));
            cell.atti(SwanGridobjects::cellid) = ring[j];
            const bool last = j + 1 == ring.size();
            cell.atti(SwanGridobjects::nextcell) = !last ? ring[j + 1] : boundary[k] ? 0 : ring[0];
        }
    }
}

// A case: the model and SwanComputeForce's arguments, with the reference's
// copies of the force.
struct Case {
    model::Modules m{};
    std::vector<float> fx;
    std::vector<float> fy;
    std::vector<float> fx_ref;
    std::vector<float> fy_ref;
    std::vector<float> ac2;
    std::vector<float> dep2;
    std::vector<float> hs;
    std::vector<float> spcsig;
    std::vector<float> spcdir;

    void reference() {
        swancomputeforce_(fx_ref.data(), fy_ref.data(), ac2.data(), dep2.data(), hs.data(),
                          spcsig.data(), spcdir.data());
    }

    void port(fortran::Io& io) {
        swancomputeforce(m, io, fx.data(), fy.data(), ac2.data(), dep2.data(), hs.data(),
                         spcsig.data(), spcdir.data());
    }

    // What differs between the sides, given the reference's modules.
    [[nodiscard]] std::string differences(const model::Modules& after) const {
        std::string text = testing::joined(differential::differences(m, after));
        if (const auto s = differential::mismatches<float>(fx, fx_ref); !s.empty()) {
            text += "FX: " + s + "\n";
        }
        if (const auto s = differential::mismatches<float>(fy, fy_ref); !s.empty()) {
            text += "FY: " + s + "\n";
        }
        return text;
    }
};

// A random case on a grid of shape. Some vertices are dry (some exactly at
// DEPMIN) or without waves (behind an obstacle), a few with a wave height of
// NaN, which SwanComputeForce takes for waves. With faulty, the grid has
// faulty vertices (see random_grid) and every vertex is wet, so that each
// faulty one gets to its error.
Case random_case(std::mt19937& rng, const Shape& shape, bool faulty) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    Case c;
    model::Modules& m = c.m;
    auto& c4 = m.ocpcomm4;
    c4.prtest = 32;
    c4.printf = 33;
    c4.screen = 34;
    // MSGERR copies errors (level 2) past MAXERR to an error file it opens,
    // and the port has no OPEN yet.
    c4.maxerr = 2;
    m.m_parall.iammaster = true;
    auto& c3 = m.swcomm3;
    const auto g = testing::spectral_grid(m, shape.mdc, shape.msc, 0.03F + (0.04F * unit(rng)),
                                          0.5F + (0.5F * unit(rng)), (6.F * unit(rng)) - 3.F);
    c.spcsig = g.spcsig;
    c.spcdir = g.spcdir;
    c3.depmin = 0.05F;
    c3.grav = 9.81F;
    c3.rho = 1025.F;
    c3.degrad = testing::kPi / 180.F;
    m.swcomm4.kspher = pick(0, 2) == 0 ? 1 : 0;
    m.swcomm4.lendeg = 1.1E5F + (2.E3F * unit(rng));
    m.swcomm2.yoffs = m.swcomm4.kspher > 0 ? (120.F * unit(rng)) - 60.F : 1000.F * unit(rng);
    random_grid(rng, m, shape, faulty);

    const auto nverts = static_cast<std::size_t>(m.swangriddata.nverts);
    const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
    c.ac2.resize(nspec * nverts);
    c.dep2.resize(nverts);
    c.hs.resize(nverts);
    for (std::size_t iv = 0; iv < nverts; ++iv) {
        const auto spectrum = testing::jonswap(g, 0.5F + (4.F * unit(rng)),
                                               4.F + (12.F * unit(rng)), 6.3F * unit(rng), rng);
        std::ranges::copy(spectrum, c.ac2.begin() + static_cast<std::ptrdiff_t>(iv * nspec));
        c.dep2[iv] = 0.3F + (40.F * unit(rng));
        c.hs[iv] = 0.1F + (3.F * unit(rng));
        const int kind = pick(0, 39);
        if (kind == 0 && !faulty) {
            c.dep2[iv] = c3.depmin;
        } else if (kind == 1 && !faulty) {
            c.dep2[iv] = c3.depmin - unit(rng);
        } else if (kind == 2) {
            c.hs[iv] = 0.F;
        } else if (kind == 3) {
            c.hs[iv] = std::numeric_limits<float>::quiet_NaN();
        }
    }

    // The force starts with values SwanComputeForce overwrites.
    c.fx.resize(nverts);
    c.fy.resize(nverts);
    for (std::size_t iv = 0; iv < nverts; ++iv) {
        c.fx[iv] = 100.F * unit(rng);
        c.fy[iv] = 100.F * unit(rng);
    }
    c.fx_ref = c.fx;
    c.fy_ref = c.fy;
    return c;
}

// How SwanComputeForce takes vertex iv: on the boundary, next to a dry
// vertex, or computed.
enum class Kind : std::uint8_t { boundary, dry, computed };

Kind kind(const Case& c, int iv) {
    const auto& grid = c.m.swangridobjects.gridobject;
    const model::Verttype& vert = grid.vert_grid(iv);
    if (vert.atti(SwanGridobjects::vmarker) == 1) {
        return Kind::boundary;
    }
    for (int jc = 1; jc <= vert.noc; ++jc) {
        const model::Celltype& cell = grid.cell_grid(vert.cell(jc).atti(SwanGridobjects::cellid));
        for (const int corner :
             {SwanGridobjects::cellv1, SwanGridobjects::cellv2, SwanGridobjects::cellv3}) {
            const auto i = static_cast<std::size_t>(cell.atti(corner) - 1);
            if (c.dep2[i] <= c.m.swcomm3.depmin) {
                return Kind::dry;
            }
        }
    }
    return Kind::computed;
}

TEST(SwanComputeForce, MatchesReference) {
    std::mt19937 rng(1066);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int boundary = 0;
    int dry = 0;
    int computed = 0;
    int spherical = 0;
    int at_depmin = 0;
    int calm = 0;
    int nan_hs = 0;
    int icase = 0;
    for (const Shape& shape : kShapes) {
        for (int k = 0; k < 50; ++k, ++icase) {
            Case c = random_case(rng, shape, false);
            differential::store(c.m);
            c.reference();
            model::Modules after{};
            differential::load(after);
            {
                fortran::Io io;
                c.port(io);
            }
            EXPECT_EQ(c.differences(after), "") << icase;
            EXPECT_EQ(after.ocpcomm4.leverr, 0) << icase;

            const float depmin = c.m.swcomm3.depmin;
            for (int iv = 1; iv <= c.m.swangriddata.nverts; ++iv) {
                const Kind which = kind(c, iv);
                boundary += static_cast<int>(which == Kind::boundary);
                dry += static_cast<int>(which == Kind::dry);
                computed += static_cast<int>(which == Kind::computed);
                spherical += static_cast<int>(which == Kind::computed && c.m.swcomm4.kspher > 0);
                const auto i = static_cast<std::size_t>(iv - 1);
                at_depmin += static_cast<int>(c.dep2[i] == depmin);
                const bool wet = c.dep2[i] > depmin;
                calm += static_cast<int>(wet && c.hs[i] == 0.F);
                nan_hs += static_cast<int>(wet && std::isnan(c.hs[i]));
            }
        }
    }
    EXPECT_GT(boundary, 1500);
    EXPECT_GT(dry, 300);
    EXPECT_GT(computed, 600);
    EXPECT_GT(spherical, 180);
    EXPECT_GT(at_depmin, 70);
    EXPECT_GT(calm, 65);
    EXPECT_GT(nan_hs, 60);
}

TEST(SwanComputeForce, ErrorsAndTraceMatchReference) {
    std::mt19937 rng(2121);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (std::size_t icase = 0; icase < 12; ++icase) {
        const bool faulty = icase % 4 != 2;
        const bool trace = icase % 2 == 1 || !faulty;
        Case c = random_case(rng, kShapes[icase % kShapes.size()], faulty);
        auto& c4 = c.m.ocpcomm4;
        c4.ltrace = trace;
        c4.itrace = trace ? 5000 : 0;
        // Off the master node, the trace skips the screen.
        const bool master = icase < 8;
        c.m.m_parall.iammaster = master;
        model::Modules after{};
        const auto written = testing::compare_writers(
            "force" + std::to_string(icase),
            [&] {
                differential::store(c.m);
                c.reference();
                differential::load(after);
            },
            [&](fortran::Io& io) { c.port(io); }, [&] { return c.differences(after); });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_EQ(written.files.contains("fort.32"), trace) << icase;
        EXPECT_EQ(written.files.contains("fort.33"), faulty) << icase;
        EXPECT_EQ(written.files.contains("fort.34"), trace && master) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
