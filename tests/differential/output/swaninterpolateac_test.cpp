// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolateAc against the reference: JONSWAP-like action densities with
// noise (spectra.hpp) at the vertices of random unstructured grids
// (meshes.hpp: with islands and bays, numbered at random, every cell
// clockwise, in metres and in degrees), interpolated to points at the
// vertices, inside the cells, on their sides, just beside the sides and past
// their ends, scattered over and beyond the grid's extent, and on the
// extent's corners and sides: off the grid, in no cell around the closest
// vertex (a warning), at a vertex, and interpolated. With obstacles across
// the grid, NUMOBS short of, beyond and below the obstacles listed; and, on
// a regular grid, short obstacles that cut a cell's centroid off from one or
// two of its vertices, and closed ones around it, which cut off all three,
// so that the weights are 0/0 and the spectrum is NaN. The obstacles'
// corners at TEST level 120, and the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "output/swaninterpolateac.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swaninterpolateac_(float* acintp, const float* x, const float* y, const float* ac2,
                                   int* excpt);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

struct Point {
    float x = 0.F;
    float y = 0.F;
};

using Corner = std::array<float, 2>;
using Polyline = std::vector<Corner>;

// The extent of a mesh's vertices.
struct Extent {
    float xmin = 0.F;
    float xmax = 0.F;
    float ymin = 0.F;
    float ymax = 0.F;
};

Extent extent_of(const meshes::Mesh& mesh) {
    Extent e{
        .xmin = mesh.xy[0][0], .xmax = mesh.xy[0][0], .ymin = mesh.xy[0][1], .ymax = mesh.xy[0][1]};
    for (const auto& xy : mesh.xy) {
        e.xmin = std::min(e.xmin, xy[0]);
        e.xmax = std::max(e.xmax, xy[0]);
        e.ymin = std::min(e.ymin, xy[1]);
        e.ymax = std::max(e.ymax, xy[1]);
    }
    return e;
}

// Points on and around the mesh: its vertices, in order; in each cell a
// point inside it, and along each side points on it, just beside it on
// either side and just past its ends; points scattered over the extent
// widened by a tenth on each side; and the extent's corners and the middles
// of its sides.
std::vector<Point> sample(const meshes::Mesh& mesh, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<Point> points;
    points.reserve(mesh.xy.size() + (28 * mesh.cells.size()) + 309);
    for (const auto& xy : mesh.xy) {
        points.push_back({.x = xy[0], .y = xy[1]});
    }
    for (const auto& corners : mesh.cells) {
        std::array<Corner, 3> t{};
        for (std::size_t k = 0; k < 3; ++k) {
            t[k] = mesh.xy[static_cast<std::size_t>(corners[k] - 1)];
        }
        const float wa = 0.05F + unit(rng);
        const float wb = 0.05F + unit(rng);
        const float wc = 0.05F + unit(rng);
        const float wsum = (wa + wb) + wc;
        points.push_back({.x = (((wa * t[0][0]) + (wb * t[1][0])) + (wc * t[2][0])) / wsum,
                          .y = (((wa * t[0][1]) + (wb * t[1][1])) + (wc * t[2][1])) / wsum});
        for (std::size_t k = 0; k < 3; ++k) {
            const Corner& a = t[k];
            const Corner& b = t[(k + 1) % 3];
            const float dx = b[0] - a[0];
            const float dy = b[1] - a[1];
            const float u = unit(rng);
            // (r, s): r along the side from a, s to its left, in side lengths.
            const std::array<std::array<float, 2>, 9> offsets{{{0.5F, 0.F},
                                                               {u, 0.F},
                                                               {u, 0.004F},
                                                               {u, -0.004F},
                                                               {u, 0.03F},
                                                               {u, -0.03F},
                                                               {-0.006F, 0.F},
                                                               {1.006F, 0.F},
                                                               {1.03F, 0.F}}};
            for (const auto& [r, s] : offsets) {
                points.push_back(
                    {.x = (a[0] + (r * dx)) - (s * dy), .y = (a[1] + (r * dy)) + (s * dx)});
            }
        }
    }
    const Extent e = extent_of(mesh);
    const float wx = e.xmax - e.xmin;
    const float wy = e.ymax - e.ymin;
    for (int n = 0; n < 300; ++n) {
        const float fx = (1.2F * unit(rng)) - 0.1F;
        const float fy = (1.2F * unit(rng)) - 0.1F;
        points.push_back({.x = e.xmin + (fx * wx), .y = e.ymin + (fy * wy)});
    }
    for (const float x : {e.xmin, e.xmin + (0.37F * wx), e.xmax}) {
        for (const float y : {e.ymin, e.ymin + (0.61F * wy), e.ymax}) {
            points.push_back({.x = x, .y = y});
        }
    }
    return points;
}

// XCGMIN, XCGMAX, YCGMIN and YCGMAX, which SwanReadGrid sets as here and
// meshes::load leaves to the reader.
void set_extent(model::Modules& m) {
    auto& c3 = m.swcomm3;
    const auto& g = m.swangriddata;
    c3.xcgmin = 1.e9F;
    c3.ycgmin = 1.e9F;
    c3.xcgmax = -1.e9F;
    c3.ycgmax = -1.e9F;
    for (int i = 1; i <= g.nverts; ++i) {
        if (g.xcugrd(i) < c3.xcgmin) {
            c3.xcgmin = g.xcugrd(i);
        }
        if (g.ycugrd(i) < c3.ycgmin) {
            c3.ycgmin = g.ycugrd(i);
        }
        if (g.xcugrd(i) > c3.xcgmax) {
            c3.xcgmax = g.xcugrd(i);
        }
        if (g.ycugrd(i) > c3.ycgmax) {
            c3.ycgmax = g.ycugrd(i);
        }
    }
    c3.xclen = c3.xcgmax - c3.xcgmin;
    c3.yclen = c3.ycgmax - c3.ycgmin;
}

model::Obstdat obstacle(const Polyline& corners) {
    model::Obstdat o;
    o.ncrpts = static_cast<int>(corners.size());
    o.xcrp.allocate({o.ncrpts});
    o.ycrp.allocate({o.ncrpts});
    for (int k = 1; k <= o.ncrpts; ++k) {
        o.xcrp(k) = corners[static_cast<std::size_t>(k - 1)][0];
        o.ycrp(k) = corners[static_cast<std::size_t>(k - 1)][1];
    }
    return o;
}

struct Interpolation {
    meshes::Spec spec;
    int mdc = 12;
    int msc = 8;
    // Obstacles across the grid, with corners given as fractions of the
    // grid's extent from its lower left corner.
    std::vector<Polyline> across;
    // Cells whose centroid a closed obstacle encloses, and cells whose
    // centroid short obstacles cut off from the cell's first vertex, or from
    // its first two. Their centroids follow the sampled points.
    std::vector<int> enclosed;
    std::vector<int> cut_one;
    std::vector<int> cut_two;
    // NUMOBS less the number of obstacles listed.
    int numobs_change = 0;
    // The offset of the user's coordinates, which the warnings print.
    float xoffs = 0.F;
    float yoffs = 0.F;
    int itest = 0;
    int itrace = 0;
    // The number of sampled points tried, every one when 0, which also
    // checks the outcomes they reach.
    std::size_t count = 0;
};

// The obstacles of a case in the grid's coordinates, the last one far
// outside the grid (so that NUMOBS one short drops only that one), and the
// centroids of the cells they enclose or cut off, in the order of the
// Interpolation's lists.
struct Layout {
    std::vector<Polyline> obstacles;
    std::vector<Point> centroids;
};

Layout layout(const Interpolation& t, const meshes::Mesh& mesh) {
    Layout l;
    const Extent e = extent_of(mesh);
    const float wx = e.xmax - e.xmin;
    const float wy = e.ymax - e.ymin;
    for (const Polyline& fractions : t.across) {
        Polyline corners;
        corners.reserve(fractions.size());
        for (const Corner& f : fractions) {
            corners.push_back({e.xmin + (f[0] * wx), e.ymin + (f[1] * wy)});
        }
        l.obstacles.push_back(corners);
    }
    const auto vertex = [&mesh](int icell, std::size_t k) {
        const std::array<int, 3>& c = mesh.cells[static_cast<std::size_t>(icell - 1)];
        return mesh.xy[static_cast<std::size_t>(c[k] - 1)];
    };
    const auto centroid = [&vertex](int icell) {
        const Corner a = vertex(icell, 0);
        const Corner b = vertex(icell, 1);
        const Corner c = vertex(icell, 2);
        return Corner{((a[0] + b[0]) + c[0]) / 3.F, ((a[1] + b[1]) + c[1]) / 3.F};
    };
    for (const int icell : t.enclosed) {
        const Corner p = centroid(icell);
        // a closed square around the centroid, well inside the cell
        float nearest = 0.F;
        for (std::size_t k = 0; k < 3; ++k) {
            const Corner v = vertex(icell, k);
            const float dist = std::hypot(v[0] - p[0], v[1] - p[1]);
            nearest = (k == 0) ? dist : std::min(nearest, dist);
        }
        const float d = 0.05F * nearest;
        l.obstacles.push_back({{p[0] - d, p[1] - d},
                               {p[0] + d, p[1] - d},
                               {p[0] + d, p[1] + d},
                               {p[0] - d, p[1] + d},
                               {p[0] - d, p[1] - d}});
        l.centroids.push_back({.x = p[0], .y = p[1]});
    }
    // a short obstacle across the middle of the segment from the centroid of
    // cell icell to its vertex k
    const auto cut = [&](int icell, std::size_t k) {
        const Corner p = centroid(icell);
        const Corner v = vertex(icell, k);
        const float dx = v[0] - p[0];
        const float dy = v[1] - p[1];
        const float mx = p[0] + (0.5F * dx);
        const float my = p[1] + (0.5F * dy);
        l.obstacles.push_back(
            {{mx + (0.05F * dy), my - (0.05F * dx)}, {mx - (0.05F * dy), my + (0.05F * dx)}});
    };
    for (const int icell : t.cut_one) {
        cut(icell, 0);
        const Corner p = centroid(icell);
        l.centroids.push_back({.x = p[0], .y = p[1]});
    }
    for (const int icell : t.cut_two) {
        cut(icell, 0);
        cut(icell, 1);
        const Corner p = centroid(icell);
        l.centroids.push_back({.x = p[0], .y = p[1]});
    }
    if (!l.obstacles.empty()) {
        l.obstacles.push_back({{e.xmax + (2.F * wx), e.ymax + (2.F * wy)},
                               {e.xmax + (3.F * wx), e.ymax + (2.5F * wy)}});
    }
    return l;
}

// The outcomes that the points of a case failed to reach, from the
// reference's results: at the centroids, NaN where obstacles enclose them
// and finite values where they cut off one or two vertices; and with every
// sampled point tried, a spectrum interpolated, and none.
std::string unreached(const Interpolation& t, std::size_t first_centroid, std::size_t nspec,
                      const std::vector<float>& acintp, const std::vector<int>& excpt) {
    std::string out;
    if (t.count == 0) {
        int found = 0;
        int lost = 0;
        for (std::size_t i = 0; i < first_centroid; ++i) {
            found += (excpt[i] == 0) ? 1 : 0;
            lost += (excpt[i] != 0) ? 1 : 0;
        }
        if (found == 0) {
            out += "no spectrum interpolated\n";
        }
        if (lost == 0) {
            out += "no point without a spectrum\n";
        }
    }
    for (std::size_t i = first_centroid; i < excpt.size(); ++i) {
        const bool enclosed = i - first_centroid < t.enclosed.size();
        const auto begin = acintp.begin() + static_cast<std::ptrdiff_t>(i * nspec);
        const auto end = begin + static_cast<std::ptrdiff_t>(nspec);
        const bool all_nan = std::all_of(begin, end, [](float a) { return std::isnan(a); });
        const bool all_finite = std::all_of(begin, end, [](float a) { return std::isfinite(a); });
        if (excpt[i] != 0 || (enclosed ? !all_nan : !all_finite)) {
            out += "centroid " + std::to_string(i - first_centroid) + " not " +
                   (enclosed ? "NaN" : "finite") + "\n";
        }
    }
    return out;
}

// SwanInterpolateAc at every point of the case.
std::string interpolate(const std::string& name, const Interpolation& t) {
    const meshes::Mesh mesh = meshes::mesh(t.spec);
    std::vector<Point> points = sample(mesh, t.spec.seed);
    if (t.count > 0 && t.count < points.size()) {
        points.resize(t.count);
    }
    const Layout lay = layout(t, mesh);
    const std::size_t first_centroid = points.size();
    points.insert(points.end(), lay.centroids.begin(), lay.centroids.end());
    const std::size_t n = points.size();
    const auto nspec = static_cast<std::size_t>(t.mdc) * static_cast<std::size_t>(t.msc);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> ac2;
    // ACINTP and EXCPT start with values that SwanInterpolateAc overwrites.
    std::vector<float> port_acintp(n * nspec, -1.F);
    std::vector<float> ref_acintp(n * nspec, -1.F);
    std::vector<int> port_excpt(n, 7);
    std::vector<int> ref_excpt(n, 7);
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, mesh, t.spec.generator);
        meshes::reference_topology(m);
        // What the reference wrote while preparing went to init/; the sides
        // write to their own directories.
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        set_extent(m);
        // the spectra at the vertices
        const testing::SpectralGrid g = testing::spectral_grid(m, t.mdc, t.msc, 0.04F, 0.8F, 0.3F);
        std::mt19937 rng(t.spec.seed + 11U);
        std::uniform_real_distribution<float> unit(0.F, 1.F);
        ac2.clear();
        for (std::size_t iv = 0; iv < mesh.xy.size(); ++iv) {
            const std::vector<float> spectrum = testing::jonswap(
                g, 0.5F + (4.F * unit(rng)), 4.F + (12.F * unit(rng)), 6.3F * unit(rng), rng);
            ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
        }
        if (!lay.obstacles.empty()) {
            m.m_obsta.fobstac.clear();
            for (const Polyline& corners : lay.obstacles) {
                m.m_obsta.fobstac.push_back(obstacle(corners));
            }
            m.swcomm3.numobs = static_cast<int>(lay.obstacles.size()) + t.numobs_change;
        }
        m.swcomm2.xoffs = t.xoffs;
        m.swcomm2.yoffs = t.yoffs;
        m.ocpcomm4.itest = t.itest;
        m.ocpcomm4.itrace = t.itrace;
        m.ocpcomm4.ltrace = t.itrace > 0;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t i = 0; i < n; ++i) {
            swaninterpolateac_(&ref_acintp[i * nspec], &points[i].x, &points[i].y, ac2.data(),
                               &ref_excpt[i]);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t i = 0; i < n; ++i) {
            bool excpt = false;
            swaninterpolateac(port_after, io, &port_acintp[i * nspec], points[i].x, points[i].y,
                              ac2.data(), excpt);
            port_excpt[i] = excpt ? 1 : 0;
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (const std::string s = differential::mismatches<float>(port_acintp, ref_acintp);
            !s.empty()) {
            out += "acintp:" + s + "\n";
        }
        // gfortran's .TRUE. is 1
        if (const std::string s = differential::mismatches<int>(port_excpt, ref_excpt);
            !s.empty()) {
            out += "excpt:" + s + "\n";
        }
        out += unreached(t, first_centroid, nspec, ref_acintp, ref_excpt);
        return out;
    };
    return differential::sides::compare(name, c);
}

// A jitter below 1/6 keeps every cell the right way round.
const std::array<meshes::Spec, 5> kSpecs{{
    {.nx = 6, .ny = 4, .jitter = 0.15F, .seed = 51},
    // an island, and a bay in a corner
    {.nx = 8, .ny = 7, .jitter = 0.15F, .seed = 52, .holes = {{2, 4, 2, 4}, {5, 8, 5, 7}}},
    // in degrees
    {.nx = 5, .ny = 6, .spacing = 0.01F, .jitter = 0.15F, .seed = 53, .shuffled = true},
    // a bay on the side x = 0 and an island, every cell clockwise, so that
    // no cell holds a point
    {.nx = 7,
     .ny = 3,
     .jitter = 0.15F,
     .seed = 54,
     .holes = {{0, 2, 1, 2}, {4, 5, 1, 2}},
     .mirrored = true},
    {.nx = 3, .ny = 9, .spacing = 2500.F, .jitter = 0.15F, .seed = 55, .shuffled = true},
}};

// Obstacles across the grid: two that cross many cells, one with a side that
// ends inside a cell, and one from corner to corner.
const std::vector<Polyline> kAcross{
    {{0.07F, -0.02F}, {0.36F, 0.46F}, {0.69F, 0.24F}, {0.98F, 0.94F}},
    {{-0.03F, 0.62F}, {1.01F, 0.58F}},
    {{0.47F, 0.28F}, {0.51F, 0.34F}},
    {{0.17F, 0.96F}, {0.86F, 0.04F}},
};

TEST(SwanInterpolateAc, Grids) {
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        Interpolation t;
        t.spec = kSpecs[k];
        // user coordinates in metres, or in degrees
        const bool degrees = kSpecs[k].spacing < 1.F;
        t.xoffs = degrees ? 4.25F : 1.5e5F;
        t.yoffs = degrees ? 52.1F : 4.2e5F;
        EXPECT_EQ(interpolate("grid-" + std::to_string(k), t), "") << k;
    }
}

// Obstacles across the grids, with NUMOBS as many as listed, one more (the
// walk ends at the list's end), one fewer (the last, outside the grid, is
// left out), and zero.
TEST(SwanInterpolateAc, ObstaclesAcross) {
    const std::array<int, 4> changes{0, 1, -1, -static_cast<int>(kAcross.size()) - 1};
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        Interpolation t;
        t.spec = kSpecs[k];
        t.across = kAcross;
        t.numobs_change = changes[k % changes.size()];
        EXPECT_EQ(interpolate("across-" + std::to_string(k), t), "") << k;
    }
}

// On a regular grid, the centroids of cells enclosed by obstacles, and cut
// off from one or two vertices, with NUMOBS as many as listed, one more and
// one fewer.
TEST(SwanInterpolateAc, ObstaclesAroundCentroids) {
    for (const int change : {0, 1, -1}) {
        Interpolation t;
        t.spec = {.nx = 6, .ny = 4, .jitter = 0.F, .seed = 56};
        t.enclosed = {5, 20, 33};
        t.cut_one = {8, 26};
        t.cut_two = {12, 41};
        t.numobs_change = change;
        EXPECT_EQ(interpolate("centroids" + std::to_string(change), t), "") << change;
    }
}

// The obstacles' corners at TEST level 120, and the crossings TCROSS
// reports.
TEST(SwanInterpolateAc, Test120) {
    Interpolation t;
    t.spec = {.nx = 4, .ny = 3, .jitter = 0.F, .seed = 57};
    t.across = {kAcross[0], kAcross[1]};
    t.enclosed = {3};
    t.xoffs = 1.5e5F;
    t.yoffs = 4.2e5F;
    t.itest = 120;
    t.count = 40;
    EXPECT_EQ(interpolate("test120", t), "");
}

TEST(SwanInterpolateAc, Trace) {
    Interpolation t;
    t.spec = {.nx = 3, .ny = 2, .jitter = 0.15F, .seed = 58};
    t.across = {kAcross[3]};
    // Far more entries than any routine makes, so that the entry counts of
    // shared routines such as EQREAL, which earlier tests in this process may
    // have raised, never end the trace on one side alone.
    t.itrace = 100000;
    t.count = 60;
    EXPECT_EQ(interpolate("trace", t), "");
}

}  // namespace
}  // namespace barracuda::swan
