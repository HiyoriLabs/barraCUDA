// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolateOutput against the reference: two output quantities at the
// vertices of random unstructured grids (meshes.hpp: with islands and bays,
// numbered at random, every cell clockwise, in metres and in degrees),
// depths from 0.01 to 1000 m and a current from -2 to 2 m/s, interpolated to
// points at the vertices, inside the cells, on their sides, just beside the
// sides and past their ends, scattered over and beyond the grid's extent,
// and on the extent's corners and sides, each with the closest vertex that
// the reference's SwanFindPoint gives it, as SWOEXD does: off the grid, at a
// vertex, in no cell around the closest vertex (a warning), and
// interpolated. Also with some vertices inactive, some points' KVERT -1 or
// another vertex, NaN at some vertices, the points the grid's own vertices,
// with LCOMPGRD and without; with obstacles across the grid, NUMOBS short of,
// beyond and below the obstacles listed; and, on a regular grid, short
// obstacles that cut a cell's centroid off from one or two of its vertices,
// and closed ones around it, which cut off all three, so that the weights are
// 0/0 and the result NaN. The obstacles' corners at TEST level 120, and the
// trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "output/swaninterpolateoutput.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swaninterpolateoutput_(float* foutp, const float* x, const float* y, const float* finp,
                            const int* mip, const int* kvert, const float* excval);
void swanfindpoint_(const float* x, const float* y, int* kvert);
}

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

struct Output {
    meshes::Spec spec;
    // Obstacles across the grid, with corners given as fractions of the
    // grid's extent from its lower left corner.
    std::vector<Polyline> across;
    // Cells whose centroid a closed obstacle encloses, and cells whose
    // centroid short obstacles cut off from the cell's first vertex, or from
    // its first two. Their centroids follow the other points.
    std::vector<int> enclosed;
    std::vector<int> cut_one;
    std::vector<int> cut_two;
    // NUMOBS less the number of obstacles listed.
    int numobs_change = 0;
    // One vertex in this many inactive, none when 0.
    int inactive = 0;
    // One KVERT in lost made -1, and one in moved another vertex than
    // SwanFindPoint's; none when 0.
    int lost = 0;
    int moved = 0;
    // NaN at one vertex in this many, in both quantities; none when 0.
    int nan = 0;
    // The points are the grid's vertices, in order, each its own KVERT.
    bool vertices = false;
    bool lcompgrd = false;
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
// Output's lists.
struct Layout {
    std::vector<Polyline> obstacles;
    std::vector<Point> centroids;
};

Layout layout(const Output& o, const meshes::Mesh& mesh) {
    Layout l;
    const Extent e = extent_of(mesh);
    const float wx = e.xmax - e.xmin;
    const float wy = e.ymax - e.ymin;
    for (const Polyline& fractions : o.across) {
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
    for (const int icell : o.enclosed) {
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
    for (const int icell : o.cut_one) {
        cut(icell, 0);
        const Corner p = centroid(icell);
        l.centroids.push_back({.x = p[0], .y = p[1]});
    }
    for (const int icell : o.cut_two) {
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

// An output quantity at the vertices, and its exception value.
struct Quantity {
    std::vector<float> values;
    float excval = 0.F;
};

// Depths from 0.01 to 1000 m, most of them shallow, with the exception value
// -9, and a current from -2 to 2 m/s, with -99; NaN at some vertices of
// both.
std::vector<Quantity> quantities(const Output& o, std::size_t nverts) {
    std::mt19937 rng(o.spec.seed + 7U);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> pick(0, 1 << 20);
    std::vector<Quantity> q(2);
    q[0].excval = -9.F;
    q[1].excval = -99.F;
    for (std::size_t iv = 0; iv < nverts; ++iv) {
        const float u = unit(rng);
        float depth = 0.01F + (999.99F * ((u * u) * u));
        float current = (4.F * unit(rng)) - 2.F;
        if (o.nan > 0 && pick(rng) % o.nan == 0) {
            depth = std::numeric_limits<float>::quiet_NaN();
            current = std::numeric_limits<float>::quiet_NaN();
        }
        q[0].values.push_back(depth);
        q[1].values.push_back(current);
    }
    return q;
}

// The outcomes that the points of a case failed to reach, from the
// reference's results for the first quantity: at the centroids, NaN where
// obstacles enclose them and finite values where they cut off one or two
// vertices; with every sampled point tried, the exception value and
// another; and FINP itself on the grid's own vertices with LCOMPGRD.
std::string unreached(const Output& o, std::size_t first_centroid, const Quantity& q,
                      const std::vector<float>& foutp) {
    std::string out;
    if (o.vertices && o.lcompgrd) {
        if (!differential::mismatches<float>(foutp, q.values).empty()) {
            out += "FINP not copied\n";
        }
        return out;
    }
    if (o.count == 0) {
        int excepted = 0;
        int other = 0;
        for (std::size_t i = 0; i < first_centroid; ++i) {
            excepted += (foutp[i] == q.excval) ? 1 : 0;
            other += (foutp[i] != q.excval) ? 1 : 0;
        }
        if (excepted == 0) {
            out += "no exception value\n";
        }
        if (other == 0) {
            out += "no value but the exception value\n";
        }
    }
    for (std::size_t i = first_centroid; i < foutp.size(); ++i) {
        const bool enclosed = i - first_centroid < o.enclosed.size();
        if (enclosed ? !std::isnan(foutp[i]) : !std::isfinite(foutp[i])) {
            out += "centroid " + std::to_string(i - first_centroid) + " not " +
                   (enclosed ? "NaN" : "finite") + "\n";
        }
    }
    return out;
}

// SwanInterpolateOutput for each quantity at the points of the case.
std::string interpolate(const std::string& name, const Output& o) {
    const meshes::Mesh mesh = meshes::mesh(o.spec);
    std::vector<Point> points;
    if (o.vertices) {
        points.reserve(mesh.xy.size());
        for (const auto& xy : mesh.xy) {
            points.push_back({.x = xy[0], .y = xy[1]});
        }
    } else {
        points = sample(mesh, o.spec.seed);
        if (o.count > 0 && o.count < points.size()) {
            points.resize(o.count);
        }
    }
    const Layout lay = layout(o, mesh);
    const std::size_t first_centroid = points.size();
    points.insert(points.end(), lay.centroids.begin(), lay.centroids.end());
    const std::size_t n = points.size();
    const int mip = static_cast<int>(n);
    std::vector<float> xs(n);
    std::vector<float> ys(n);
    for (std::size_t i = 0; i < n; ++i) {
        xs[i] = points[i].x;
        ys[i] = points[i].y;
    }
    const std::vector<Quantity> q = quantities(o, mesh.xy.size());
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    // KVERT starts at -1, which SwanFindPoint overwrites.
    std::vector<int> kvert(n, -1);
    // FOUTP starts with values that SwanInterpolateOutput overwrites.
    std::vector<std::vector<float>> port_foutp(q.size(), std::vector<float>(n, 1.F));
    std::vector<std::vector<float>> ref_foutp = port_foutp;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, mesh, o.spec.generator);
        meshes::reference_topology(m);
        // What the reference wrote while preparing went to init/; the sides
        // write to their own directories.
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        set_extent(m);
        auto& g = m.swangriddata;
        // as SwanInitCompGrid sets it in a serial run
        g.nvertsg = g.nverts;
        // KVERT as SWOEXD finds it, then changed
        if (o.vertices) {
            for (std::size_t i = 0; i < n; ++i) {
                kvert[i] = static_cast<int>(i) + 1;
            }
        } else {
            differential::store(m);
            for (std::size_t i = 0; i < n; ++i) {
                swanfindpoint_(&xs[i], &ys[i], &kvert[i]);
            }
        }
        std::mt19937 rng(o.spec.seed + 13U);
        std::uniform_int_distribution<int> pick(0, 1 << 20);
        std::uniform_int_distribution<int> vertex(1, g.nverts);
        for (std::size_t i = 0; i < first_centroid; ++i) {
            const int k = pick(rng);
            if (o.lost > 0 && k % o.lost == 0) {
                kvert[i] = -1;
            } else if (o.moved > 0 && k % o.moved == 1) {
                kvert[i] = vertex(rng);
            }
        }
        for (int iv = 1; iv <= g.nverts; ++iv) {
            if (o.inactive > 0 && pick(rng) % o.inactive == 0) {
                m.swangridobjects.gridobject.vert_grid(iv).active = false;
            }
        }
        if (!lay.obstacles.empty()) {
            m.m_obsta.fobstac.clear();
            for (const Polyline& corners : lay.obstacles) {
                m.m_obsta.fobstac.push_back(obstacle(corners));
            }
            m.swcomm3.numobs = static_cast<int>(lay.obstacles.size()) + o.numobs_change;
        }
        m.outp_data.lcompgrd = o.lcompgrd;
        m.swcomm2.xoffs = o.xoffs;
        m.swcomm2.yoffs = o.yoffs;
        m.ocpcomm4.itest = o.itest;
        m.ocpcomm4.itrace = o.itrace;
        m.ocpcomm4.ltrace = o.itrace > 0;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t k = 0; k < q.size(); ++k) {
            swaninterpolateoutput_(ref_foutp[k].data(), xs.data(), ys.data(), q[k].values.data(),
                                   &mip, kvert.data(), &q[k].excval);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t k = 0; k < q.size(); ++k) {
            swaninterpolateoutput(port_after, io, port_foutp[k].data(), xs.data(), ys.data(),
                                  q[k].values.data(), mip, kvert.data(), q[k].excval);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        for (std::size_t k = 0; k < q.size(); ++k) {
            const std::string s = differential::mismatches<float>(port_foutp[k], ref_foutp[k]);
            if (!s.empty()) {
                out += "foutp " + std::to_string(k + 1) + ":" + s + "\n";
            }
        }
        out += unreached(o, first_centroid, q[0], ref_foutp[0]);
        return out;
    };
    return differential::sides::compare(name, c);
}

// A jitter below 1/6 keeps every cell the right way round.
const std::array<meshes::Spec, 5> kSpecs{{
    {.nx = 6, .ny = 4, .jitter = 0.15F, .seed = 61},
    // an island, and a bay in a corner
    {.nx = 8, .ny = 7, .jitter = 0.15F, .seed = 62, .holes = {{2, 4, 2, 4}, {5, 8, 5, 7}}},
    // in degrees
    {.nx = 5, .ny = 6, .spacing = 0.01F, .jitter = 0.15F, .seed = 63, .shuffled = true},
    // a bay on the side x = 0 and an island, every cell clockwise, so that
    // no cell holds a point
    {.nx = 7,
     .ny = 3,
     .jitter = 0.15F,
     .seed = 64,
     .holes = {{0, 2, 1, 2}, {4, 5, 1, 2}},
     .mirrored = true},
    {.nx = 3, .ny = 9, .spacing = 2500.F, .jitter = 0.15F, .seed = 65, .shuffled = true},
}};

// Obstacles across the grid: two that cross many cells, one with a side that
// ends inside a cell, and one from corner to corner.
const std::vector<Polyline> kAcross{
    {{0.07F, -0.02F}, {0.36F, 0.46F}, {0.69F, 0.24F}, {0.98F, 0.94F}},
    {{-0.03F, 0.62F}, {1.01F, 0.58F}},
    {{0.47F, 0.28F}, {0.51F, 0.34F}},
    {{0.17F, 0.96F}, {0.86F, 0.04F}},
};

TEST(SwanInterpolateOutput, Grids) {
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        Output o;
        o.spec = kSpecs[k];
        // user coordinates in metres, or in degrees
        const bool degrees = kSpecs[k].spacing < 1.F;
        o.xoffs = degrees ? 4.25F : 1.5e5F;
        o.yoffs = degrees ? 52.1F : 4.2e5F;
        EXPECT_EQ(interpolate("grid-" + std::to_string(k), o), "") << k;
    }
}

// Inactive vertices, as the closest vertex and in the triangle; points whose
// KVERT is -1, or another vertex than the closest; and NaN at some vertices,
// of one kind only, so that no two different NaNs meet.
TEST(SwanInterpolateOutput, InactiveLostMovedAndNaN) {
    for (std::size_t k = 0; k < 3; ++k) {
        Output o;
        o.spec = kSpecs[k];
        o.inactive = 5;
        o.lost = 9;
        o.moved = 11;
        o.nan = (k == 1) ? 13 : 0;
        EXPECT_EQ(interpolate("inactive-" + std::to_string(k), o), "") << k;
    }
}

// The grid's own vertices as the points: with LCOMPGRD and as many points as
// NVERTSG, FINP itself; without LCOMPGRD, each vertex's own value, or the
// exception value where it is inactive. And LCOMPGRD with other points.
TEST(SwanInterpolateOutput, OwnVertices) {
    Output o;
    o.spec = kSpecs[1];
    o.inactive = 4;
    o.vertices = true;
    o.lcompgrd = true;
    EXPECT_EQ(interpolate("lcompgrd", o), "");
    o.lcompgrd = false;
    EXPECT_EQ(interpolate("vertices", o), "");
    o.vertices = false;
    o.lcompgrd = true;
    EXPECT_EQ(interpolate("lcompgrd-points", o), "");
}

// Obstacles across the grids, with NUMOBS as many as listed, one more (the
// walk ends at the list's end), one fewer (the last, outside the grid, is
// left out), and zero.
TEST(SwanInterpolateOutput, ObstaclesAcross) {
    const std::array<int, 4> changes{0, 1, -1, -static_cast<int>(kAcross.size()) - 1};
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        Output o;
        o.spec = kSpecs[k];
        o.across = kAcross;
        o.numobs_change = changes[k % changes.size()];
        o.inactive = (k == 4) ? 6 : 0;
        EXPECT_EQ(interpolate("across-" + std::to_string(k), o), "") << k;
    }
}

// On a regular grid, the centroids of cells enclosed by obstacles, and cut
// off from one or two vertices, with NUMOBS as many as listed, one more and
// one fewer.
TEST(SwanInterpolateOutput, ObstaclesAroundCentroids) {
    for (const int change : {0, 1, -1}) {
        Output o;
        o.spec = {.nx = 6, .ny = 4, .jitter = 0.F, .seed = 66};
        o.enclosed = {5, 20, 33};
        o.cut_one = {8, 26};
        o.cut_two = {12, 41};
        o.numobs_change = change;
        EXPECT_EQ(interpolate("centroids" + std::to_string(change), o), "") << change;
    }
}

// The obstacles' corners at TEST level 120, and the crossings TCROSS
// reports.
TEST(SwanInterpolateOutput, Test120) {
    Output o;
    o.spec = {.nx = 4, .ny = 3, .jitter = 0.F, .seed = 67};
    o.across = {kAcross[0], kAcross[1]};
    o.enclosed = {3};
    o.xoffs = 1.5e5F;
    o.yoffs = 4.2e5F;
    o.itest = 120;
    o.count = 40;
    EXPECT_EQ(interpolate("test120", o), "");
}

TEST(SwanInterpolateOutput, Trace) {
    Output o;
    o.spec = {.nx = 3, .ny = 2, .jitter = 0.15F, .seed = 68};
    o.across = {kAcross[3]};
    o.inactive = 5;
    // Far more entries than any routine makes, so that the entry counts of
    // shared routines such as EQREAL, which earlier tests in this process may
    // have raised, never end the trace on one side alone.
    o.itrace = 100000;
    o.count = 60;
    EXPECT_EQ(interpolate("trace", o), "");
}

}  // namespace
}  // namespace barracuda::swan
