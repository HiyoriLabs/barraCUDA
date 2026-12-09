// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBCPT against the reference: the locations of a nesting boundary file,
// one call each as BCFILE makes them, on the outline that CGBOUN finds of
// a rotated grid with a hole, Cartesian and spherical across the date line
// of the nest file; closed and open boundaries, repeated locations,
// locations off the outline, a file with one location, test points in a
// subdomain, and the test output. And on unstructured grids (meshes.hpp)
// with an island, in metres and in degrees across longitude 0: the boundary
// vertices without boundary conditions, below EXCMARK, some with boundary
// conditions already or marked from EXCMARK on, with the global numbers of
// the parallel branch, and the test output.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "boundary/swbcpt.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/cgboun.hpp"
#include "grid/meshes.hpp"
#include "grid/random_grids.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swbcpt_(const float* xcgrid, const float* ycgrid, const int* kgrpnt,
                        const int* xytst, const int* kgrbnd, float* xp2, float* yp2,
                        const int* ibounc, const int* nbounc, int* donall);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

struct Nest {
    bool spherical = false;
    // A spherical grid from longitude 0 to 180, so that the nest file's
    // first side is half way round the globe.
    bool half_globe = false;
    float alpha = 0.3F;
    bool hole = true;
    // The boundary is open: SWBCPT does not close it.
    bool open = false;
    // Locations per side of the grid, besides the corners.
    int per_side = 3;
    // How far locations stray from the outline, relative to a side.
    float stray = 0.05F;
    bool repeat_location = false;
    // How far the locations of the second and third corners lie past the
    // grid, in grid steps.
    float overshoot = 0.F;
    // A second pass over the locations, after the first, as SAVE leaves it.
    bool twice = false;
    // The file has one location only.
    bool single = false;
    int nbspec = 0;
    int nptst = 0;
    int itest = 0;
    int mxf = 1;
    int myf = 1;
};

// The grid and its outline, and the nest file's locations as (u, v) in
// grid steps along the outline, counterclockwise from the origin.
model::Modules state(const Nest& n, std::mt19937& rng,
                     std::vector<std::pair<float, float>>& locations) {
    model::Modules m = differential::sides::swan_defaults();
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    constexpr int mxc = 8;
    constexpr int myc = 6;
    c3.mxc = mxc;
    c3.myc = myc;
    m.swcomm4.kspher = n.spherical ? 1 : 0;
    m.swcomm2.nbspec = n.nbspec;
    m.swcomm2.xoffs = n.spherical ? 0.F : 431250.F;
    m.swcomm2.yoffs = n.spherical ? 0.F : 3762400.F;
    m.swcomm4.nptst = n.nptst;
    m.ocpcomm4.itest = n.itest;
    m.m_parall.mxf = n.mxf;
    m.m_parall.myf = n.myf;

    std::vector<int> kgrpnt;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const bool dry = n.hole && ix >= 4 && ix <= 5 && iy == 3;
            kgrpnt.push_back(dry ? 1 : 2);
        }
    }
    c3.mcgrd = differential::stabilise(kgrpnt, mxc, myc);
    g.kgrpnt.allocate({mxc, myc});
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            g.kgrpnt(ix, iy) = kgrpnt[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)];
        }
    }
    g.kgrbnd.allocate({(4 * mxc * myc) + 8}, -99);
    {
        fortran::Io io;
        cgboun(m, io, g.kgrpnt.data(), g.kgrbnd.data());
    }

    // Spherical grids straddle longitude 0, where the nest file counts
    // from 0 to 360.
    float x0 = n.spherical ? -1.5F : 1250.F;
    float y0 = n.spherical ? 51.2F : -730.F;
    float dx = n.spherical ? 0.5F : 200.F;
    float dy = n.spherical ? 0.4F : 150.F;
    if (n.half_globe) {
        x0 = 0.F;
        y0 = -10.F;
        dx = 180.F / static_cast<float>(mxc - 1);
        dy = 5.F;
    }
    const float cosa = math::cos(n.alpha);
    const float sina = math::sin(n.alpha);
    const auto x = [&](float u, float v) { return x0 + (u * dx * cosa) - (v * dy * sina); };
    const auto y = [&](float u, float v) { return y0 + (u * dx * sina) + (v * dy * cosa); };
    g.xcgrid.allocate({mxc, myc});
    g.ycgrid.allocate({mxc, myc});
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            g.xcgrid(ix, iy) = x(static_cast<float>(ix - 1), static_cast<float>(iy - 1));
            g.ycgrid(ix, iy) = y(static_cast<float>(ix - 1), static_cast<float>(iy - 1));
        }
    }
    const int xytst_size = 2 * std::max(n.nptst, 1);
    g.xytst.allocate({xytst_size});
    for (int i = 1; i <= n.nptst; ++i) {
        // Boundary points, counted in the subdomain.
        g.xytst((2 * i) - 1) = (i == 1 ? 1 : mxc) - n.mxf + 1;
        g.xytst(2 * i) = (i == 1 ? 3 : myc) - n.myf + 1;
    }

    // The corners, and per_side random points on each side, strayed across
    // it; a location on a corner coincides with a grid point.
    std::uniform_real_distribution<float> along(0.F, 1.F);
    std::uniform_real_distribution<float> across(-n.stray, n.stray);
    const float umax = static_cast<float>(mxc - 1);
    const float vmax = static_cast<float>(myc - 1);
    const std::vector<std::pair<float, float>> corners = {
        {0.F, 0.F}, {umax, 0.F}, {umax, vmax}, {0.F, vmax}};
    locations.clear();
    for (std::size_t side = 0; side < corners.size(); ++side) {
        const auto [u1, v1] = corners[side];
        const auto [u2, v2] = corners[(side + 1) % corners.size()];
        locations.emplace_back(side == 1 || side == 2 ? u1 + n.overshoot : u1, v1);
        if (n.repeat_location && side == 1) {
            locations.emplace_back(u1, v1);
        }
        std::vector<float> t(static_cast<std::size_t>(n.per_side));
        for (float& ti : t) {
            ti = along(rng);
        }
        std::sort(t.begin(), t.end());
        for (const float ti : t) {
            const float off = across(rng);
            locations.emplace_back(u1 + (ti * (u2 - u1)) + (off * (v2 - v1)),
                                   v1 + (ti * (v2 - v1)) - (off * (u2 - u1)));
        }
    }
    if (n.open) {
        // The last side stays open.
        locations.resize(locations.size() - static_cast<std::size_t>(n.per_side));
    }
    if (n.single) {
        locations.resize(1);
    }
    for (auto& [u, v] : locations) {
        const float xl = x(u, v);
        const float yl = y(u, v);
        u = n.spherical && xl < 0.F ? xl + 360.F : xl;
        v = yl;
    }
    return m;
}

// The calls for a nest file's locations, from the state make gives them.
struct Calls {
    std::function<model::Modules(std::vector<std::pair<float, float>>&)> make{};
    // The boundary is open: SWBCPT does not close it.
    bool open = false;
    // Passes over the locations, the second from the state the first leaves.
    int passes = 1;
    // The boundary points (FBGP's nodes) the port must find at least.
    std::size_t min_points = 0;
    // On an unstructured grid, whose grid objects are compared where SWAN
    // sets them.
    bool mesh = false;
};

std::string compare_calls(const std::string& name, const Calls& calls) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<std::pair<float, float>> locations;
    // XP2, YP2 and DONALL after each call.
    std::vector<float> out_port;
    std::vector<float> out_ref;
    differential::sides::Case c;
    c.setup = [&] { m = calls.make(locations); };
    c.reference = [&] {
        const int nbounc = static_cast<int>(locations.size());
        differential::store(m);
        const model::MGenarr& g = m.m_genarr;
        for (int pass = 0; pass < calls.passes; ++pass) {
            int donall = calls.open ? 1 : 0;
            for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
                float xp2 = locations[static_cast<std::size_t>(ibounc - 1)].first;
                float yp2 = locations[static_cast<std::size_t>(ibounc - 1)].second;
                swbcpt_(g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), g.xytst.data(),
                        g.kgrbnd.data(), &xp2, &yp2, &ibounc, &nbounc, &donall);
                out_ref.insert(out_ref.end(), {xp2, yp2, static_cast<float>(donall)});
            }
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        const int nbounc = static_cast<int>(locations.size());
        port_after = m;
        const model::MGenarr& g = m.m_genarr;
        for (int pass = 0; pass < calls.passes; ++pass) {
            bool donall = calls.open;
            for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
                float xp2 = locations[static_cast<std::size_t>(ibounc - 1)].first;
                float yp2 = locations[static_cast<std::size_t>(ibounc - 1)].second;
                swbcpt(port_after, io, g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(),
                       g.xytst.data(), g.kgrbnd.data(), xp2, yp2, ibounc, nbounc, donall);
                out_port.insert(out_port.end(), {xp2, yp2, donall ? 1.F : 0.F});
            }
        }
    };
    c.differences = [&] {
        if (calls.mesh) {
            meshes::defined_topology(port_after, true);
            meshes::defined_topology(ref_after, true);
        }
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string out = differential::mismatches<float>(out_port, out_ref);
        if (!out.empty()) {
            report += "XP2, YP2, DONALL: " + out + "\n";
        }
        if (port_after.m_bndspec.fbgp.size() < calls.min_points) {
            report +=
                "few boundary points: " + std::to_string(port_after.m_bndspec.fbgp.size()) + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

std::string compare(const std::string& name, const Nest& n, std::uint32_t seed) {
    return compare_calls(name, {.make =
                                    [&n, seed](std::vector<std::pair<float, float>>& locations) {
                                        std::mt19937 rng(seed);
                                        return state(n, rng, locations);
                                    },
                                .open = n.open,
                                .passes = n.twice ? 2 : 1,
                                .min_points = n.single ? 0U : 8U});
}

// An unstructured grid of 6 by 4 squares of 100 m with an island of 2 by 2,
// its side x = 0 marked 1 and the rest of its boundary 2.
const meshes::Spec kIsland{.nx = 6, .ny = 4, .seed = 5, .holes = {{2, 4, 1, 3}}};

struct MeshNest {
    // In degrees, 0.005 a metre, from longitude -1.5 and latitude 51.2.
    bool spherical = false;
    bool open = false;
    // Locations per side of the grid, besides the corners, and how far they
    // stray from it, relative to a side.
    int per_side = 2;
    float stray = 0.05F;
    int excmark = 999;
    // The boundary vertices at these grid points have boundary conditions
    // already, from a BOUNDSPEC.
    std::vector<std::array<int, 2>> vbc{};
    // PARLL, with global vertex numbers counted backwards.
    bool parallel = false;
    int nbspec = 0;
    int itest = 0;
};

// The grid as SWBOUN leaves it for BCFILE, and the nest file's locations:
// the corners of the grid and per_side random points on each side, strayed
// across it, counterclockwise from the origin.
model::Modules mesh_state(const MeshNest& n, std::mt19937& rng,
                          std::vector<std::pair<float, float>>& locations) {
    model::Modules m = differential::sides::swan_defaults();
    meshes::Mesh mesh = meshes::mesh(kIsland);
    std::vector<int> with_vbc;
    for (const auto& [i, j] : n.vbc) {
        const float x = kIsland.spacing * static_cast<float>(i);
        const float y = kIsland.spacing * static_cast<float>(j);
        std::size_t nearest = 0;
        float least = std::numeric_limits<float>::infinity();
        for (std::size_t k = 0; k < mesh.xy.size(); ++k) {
            const float dx = mesh.xy[k][0] - x;
            const float dy = mesh.xy[k][1] - y;
            if ((dx * dx) + (dy * dy) < least) {
                least = (dx * dx) + (dy * dy);
                nearest = k;
            }
        }
        with_vbc.push_back(static_cast<int>(nearest) + 1);
    }
    if (n.spherical) {
        for (std::array<float, 2>& xy : mesh.xy) {
            xy[0] = -1.5F + (0.005F * xy[0]);
            xy[1] = 51.2F + (0.005F * xy[1]);
        }
    }
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    // What the reference wrote while preparing went to init/; the sides
    // write to their own directories.
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    model::SwanGriddata& g = m.swangriddata;
    m.swcomm2.optg = 5;
    m.swcomm3.mxc = g.nverts;
    m.swcomm3.myc = 1;
    m.swcomm3.mcgrd = g.nverts;
    m.swcomm4.kspher = n.spherical ? 1 : 0;
    m.swcomm2.nbspec = n.nbspec;
    m.ocpcomm4.itest = n.itest;
    g.excmark = n.excmark;
    for (const int k : with_vbc) {
        m.swangridobjects.gridobject.vert_grid(k).atti(model::SwanGridobjects::vbc) = 1;
    }
    if (n.parallel) {
        m.m_parall.parll = true;
        g.ivertg.allocate({g.nverts});
        for (int i = 1; i <= g.nverts; ++i) {
            g.ivertg(i) = g.nverts + 1 - i;
        }
    }

    float xmin = mesh.xy[0][0];
    float xmax = mesh.xy[0][0];
    float ymin = mesh.xy[0][1];
    float ymax = mesh.xy[0][1];
    for (const std::array<float, 2>& xy : mesh.xy) {
        xmin = std::min(xmin, xy[0]);
        xmax = std::max(xmax, xy[0]);
        ymin = std::min(ymin, xy[1]);
        ymax = std::max(ymax, xy[1]);
    }
    const std::array<std::array<float, 2>, 4> corners{
        {{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}}};
    std::uniform_real_distribution<float> along(0.F, 1.F);
    std::uniform_real_distribution<float> across(-n.stray, n.stray);
    locations.clear();
    for (std::size_t side = 0; side < corners.size(); ++side) {
        const auto [x1, y1] = corners[side];
        const auto [x2, y2] = corners[(side + 1) % corners.size()];
        locations.emplace_back(x1, y1);
        std::vector<float> t(static_cast<std::size_t>(n.per_side));
        for (float& ti : t) {
            ti = along(rng);
        }
        std::sort(t.begin(), t.end());
        for (const float ti : t) {
            const float off = across(rng);
            locations.emplace_back(x1 + (ti * (x2 - x1)) + (off * (y2 - y1)),
                                   y1 + (ti * (y2 - y1)) - (off * (x2 - x1)));
        }
    }
    if (n.open) {
        // The last side stays open.
        locations.resize(locations.size() - static_cast<std::size_t>(n.per_side));
    }
    // The nest file counts longitudes from 0 to 360.
    for (std::pair<float, float>& location : locations) {
        if (n.spherical && location.first < 0.F) {
            location.first = location.first + 360.F;
        }
    }
    return m;
}

std::string compare_mesh(const std::string& name, const MeshNest& n, std::uint32_t seed,
                         std::size_t min_points) {
    return compare_calls(name, {.make =
                                    [&n, seed](std::vector<std::pair<float, float>>& locations) {
                                        std::mt19937 rng(seed);
                                        return mesh_state(n, rng, locations);
                                    },
                                .open = n.open,
                                .min_points = min_points,
                                .mesh = true});
}

TEST(Swbcpt, ClosedBoundary) {
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        Nest n;
        n.alpha = seed % 2 == 0 ? 0.F : 0.3F;
        n.stray = seed <= 2 ? 0.F : 0.12F;
        n.nbspec = static_cast<int>(3 * seed);
        EXPECT_EQ(compare("seed" + std::to_string(seed), n, seed), "");
    }
}

TEST(Swbcpt, OpenBoundary) {
    Nest n;
    n.open = true;
    n.nbspec = 4;
    EXPECT_EQ(compare("open", n, 11), "");
    n.twice = true;
    EXPECT_EQ(compare("twice", n, 12), "");
}

TEST(Swbcpt, SphericalAcrossLongitudeZero) {
    Nest n;
    n.spherical = true;
    EXPECT_EQ(compare("closed", n, 21), "");
    n.open = true;
    n.alpha = 0.F;
    EXPECT_EQ(compare("open", n, 22), "");
}

// The two ways round are equally short, and SWBCPT takes the first: west.
TEST(Swbcpt, HalfWayRoundTheGlobe) {
    Nest n;
    n.spherical = true;
    n.half_globe = true;
    n.alpha = 0.F;
    n.hole = false;
    n.per_side = 0;
    n.stray = 0.F;
    EXPECT_EQ(compare("corners", n, 25), "");
}

// The two corners past the grid are in their sides' segments with weights
// 0.9993 and 0.0007, which SWBCPT rounds to 1 and 0.
TEST(Swbcpt, LocationsJustPastTheGrid) {
    Nest n;
    n.per_side = 0;
    n.stray = 0.F;
    n.overshoot = 0.0049F;
    EXPECT_EQ(compare("overshoot", n, 27), "");
}

TEST(Swbcpt, RepeatedLocation) {
    Nest n;
    n.repeat_location = true;
    n.hole = false;
    EXPECT_EQ(compare("repeated", n, 31), "");
}

TEST(Swbcpt, OneLocation) {
    Nest n;
    n.single = true;
    EXPECT_EQ(compare("closed", n, 35), "");
    n.open = true;
    EXPECT_EQ(compare("open", n, 36), "");
}

TEST(Swbcpt, TestPointsAndOutput) {
    Nest n;
    n.nptst = 2;
    EXPECT_EQ(compare("serial", n, 41), "");
    n.mxf = 3;
    n.myf = 2;
    n.itest = 80;
    EXPECT_EQ(compare("subdomain", n, 42), "");
}

TEST(Swbcpt, MeshClosedBoundary) {
    for (std::uint32_t seed = 51; seed <= 53; ++seed) {
        MeshNest n;
        n.stray = seed == 51 ? 0.F : 0.05F;
        n.nbspec = static_cast<int>(seed % 4);
        EXPECT_EQ(compare_mesh("seed" + std::to_string(seed), n, seed, 15), "");
    }
}

TEST(Swbcpt, MeshOpenBoundary) {
    MeshNest n;
    n.open = true;
    n.nbspec = 2;
    EXPECT_EQ(compare_mesh("open", n, 55, 10), "");
}

TEST(Swbcpt, MeshSphericalAcrossLongitudeZero) {
    MeshNest n;
    n.spherical = true;
    EXPECT_EQ(compare_mesh("closed", n, 57, 15), "");
    n.open = true;
    EXPECT_EQ(compare_mesh("open", n, 58, 10), "");
}

// Vertices that have boundary conditions already, and vertices marked from
// EXCMARK on, are passed over.
TEST(Swbcpt, MeshVerticesPassedOver) {
    MeshNest n;
    n.vbc = {{1, 0}, {2, 0}, {3, 0}, {6, 2}};
    EXPECT_EQ(compare_mesh("boundary-conditions", n, 61, 12), "");
    n.vbc.clear();
    // Only the side x = 0, marked 1, is left.
    n.excmark = 2;
    EXPECT_EQ(compare_mesh("exception-markers", n, 62, 4), "");
}

TEST(Swbcpt, MeshParallelAndOutput) {
    MeshNest n;
    n.parallel = true;
    n.itest = 80;
    EXPECT_EQ(compare_mesh("parallel", n, 65, 12), "");
}

}  // namespace
}  // namespace barracuda::swan
