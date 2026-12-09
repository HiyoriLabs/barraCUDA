// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolatePoint against the reference: depths from 0.01 to 1000 m at
// the vertices of random unstructured grids (meshes.hpp: with islands and
// bays, numbered at random, every cell clockwise, in metres and in degrees,
// with the offsets of user coordinates that the warnings print), some of
// them the exception value, or NaN, which EQREAL takes for it. The points lie
// at the vertices, inside the cells, on their sides, just beside the sides
// and past their ends, scattered over and beyond the grid's extent, and on
// the extent's corners and sides, so that they reach every branch: off the
// grid and in no cell around the closest vertex (each a warning), at a
// vertex, next to an exception value, and interpolated. The exception value
// zero, as SwanQCM gives it. And the trace.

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
#include "grid/swaninterpolatepoint.hpp"
#include "meshes.hpp"
#include "model/modules.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swaninterpolatepoint_(float* foutp, const float* x, const float* y,
                                      const float* finp, const float* excval);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

struct Point {
    float x = 0.F;
    float y = 0.F;
};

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
        std::array<std::array<float, 2>, 3> t{};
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
            const std::array<float, 2>& a = t[k];
            const std::array<float, 2>& b = t[(k + 1) % 3];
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

struct Interpolation {
    meshes::Spec spec;
    float excval = -99.F;
    // One vertex in this many holds the exception value, and one in nan
    // holds NaN; none when 0.
    int exceptions = 7;
    int nan = 0;
    // The offset of the user's coordinates, which the warnings print.
    float xoffs = 0.F;
    float yoffs = 0.F;
    int itrace = 0;
    // The number of points tried, every one when 0, which also checks the
    // outcomes they reach.
    std::size_t count = 0;
};

// The scalar at the vertices: depths from 0.01 to 1000 m, most of them
// shallow, with the exception value and NaN at some.
std::vector<float> depths(const Interpolation& t, std::size_t nverts) {
    std::mt19937 rng(t.spec.seed + 7U);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> pick(0, 1 << 20);
    std::vector<float> finp(nverts);
    for (float& depth : finp) {
        const float u = unit(rng);
        depth = 0.01F + (999.99F * ((u * u) * u));
        const int k = pick(rng);
        if (t.exceptions > 0 && k % t.exceptions == 0) {
            depth = t.excval;
        } else if (t.nan > 0 && k % t.nan == 1) {
            depth = std::numeric_limits<float>::quiet_NaN();
        }
    }
    return finp;
}

// The outcomes that no point of a case reached, from the reference's
// results: a vertex's own value, a value interpolated in a cell (where the
// cells run counterclockwise), the exception value, and, with NaN at some
// vertices, the exception value at such a vertex.
std::string unreached(const Interpolation& t, const std::vector<float>& finp,
                      const std::vector<float>& foutp) {
    int own = 0;
    int interpolated = 0;
    int excepted = 0;
    int nan_excepted = 0;
    for (std::size_t i = 0; i < foutp.size(); ++i) {
        const bool vertex = i < finp.size();
        if (foutp[i] == t.excval) {
            ++excepted;
            nan_excepted += (vertex && std::isnan(finp[i])) ? 1 : 0;
        } else if (vertex) {
            own += (foutp[i] == finp[i]) ? 1 : 0;
        } else {
            ++interpolated;
        }
    }
    std::string out;
    if (own == 0) {
        out += "no vertex's own value\n";
    }
    if (interpolated == 0 && !t.spec.mirrored) {
        out += "no value interpolated\n";
    }
    if (excepted == 0) {
        out += "no exception value\n";
    }
    if (t.nan > 0 && nan_excepted == 0) {
        out += "no NaN taken for the exception value\n";
    }
    return out;
}

// SwanInterpolatePoint at every point of the case.
std::string interpolate(const std::string& name, const Interpolation& t) {
    const meshes::Mesh mesh = meshes::mesh(t.spec);
    std::vector<Point> points = sample(mesh, t.spec.seed);
    if (t.count > 0 && t.count < points.size()) {
        points.resize(t.count);
    }
    const std::size_t n = points.size();
    const std::vector<float> finp = depths(t, mesh.xy.size());
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    // FOUTP starts with a value that SwanInterpolatePoint overwrites.
    std::vector<float> port_foutp(n, 1.F);
    std::vector<float> ref_foutp(n, 1.F);
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, mesh, t.spec.generator);
        meshes::reference_topology(m);
        // What the reference wrote while preparing went to init/; the sides
        // write to their own directories.
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        set_extent(m);
        m.swcomm2.xoffs = t.xoffs;
        m.swcomm2.yoffs = t.yoffs;
        m.ocpcomm4.itrace = t.itrace;
        m.ocpcomm4.ltrace = t.itrace > 0;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t i = 0; i < n; ++i) {
            swaninterpolatepoint_(&ref_foutp[i], &points[i].x, &points[i].y, finp.data(),
                                  &t.excval);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t i = 0; i < n; ++i) {
            swaninterpolatepoint(port_after, io, port_foutp[i], points[i].x, points[i].y,
                                 finp.data(), t.excval);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (const std::string s = differential::mismatches<float>(port_foutp, ref_foutp);
            !s.empty()) {
            out += "foutp:" + s + "\n";
        }
        if (t.count == 0) {
            out += unreached(t, finp, ref_foutp);
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

// A jitter below 1/6 keeps every cell the right way round.
const std::array<meshes::Spec, 5> kSpecs{{
    {.nx = 6, .ny = 4, .jitter = 0.15F, .seed = 41},
    // an island, and a bay in a corner
    {.nx = 8, .ny = 7, .jitter = 0.15F, .seed = 42, .holes = {{2, 4, 2, 4}, {5, 8, 5, 7}}},
    // in degrees
    {.nx = 5, .ny = 6, .spacing = 0.01F, .jitter = 0.15F, .seed = 43, .shuffled = true},
    // a bay on the side x = 0 and an island, every cell clockwise, so that
    // no cell holds a point
    {.nx = 7,
     .ny = 3,
     .jitter = 0.15F,
     .seed = 44,
     .holes = {{0, 2, 1, 2}, {4, 5, 1, 2}},
     .mirrored = true},
    {.nx = 3, .ny = 9, .spacing = 2500.F, .jitter = 0.15F, .seed = 45, .shuffled = true},
}};

TEST(SwanInterpolatePoint, Grids) {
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

// The exception value zero, as SwanQCM gives it, and -999, with NaN at some
// vertices besides.
TEST(SwanInterpolatePoint, ExceptionValues) {
    const std::array<float, 2> excvals{0.F, -999.F};
    for (std::size_t k = 0; k < excvals.size(); ++k) {
        Interpolation t;
        t.spec = kSpecs[1];
        t.excval = excvals[k];
        t.exceptions = 5;
        t.nan = 9;
        EXPECT_EQ(interpolate("excval-" + std::to_string(k), t), "") << excvals[k];
    }
}

TEST(SwanInterpolatePoint, Trace) {
    Interpolation t;
    t.spec = {.nx = 3, .ny = 2, .jitter = 0.15F, .seed = 46};
    // Far more entries than any routine makes, so that the entry counts of
    // shared routines such as EQREAL, which earlier tests in this process may
    // have raised, never end the trace on one side alone.
    t.itrace = 100000;
    t.count = 60;
    EXPECT_EQ(interpolate("trace", t), "");
}

}  // namespace
}  // namespace barracuda::swan
