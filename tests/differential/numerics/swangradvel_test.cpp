// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGradVel against the reference, at every vertex of random grids, one
// with an island and its vertices numbered at random, of a fan of cells
// around one vertex, of a mirrored grid, whose centroid duals run clockwise,
// and of a grid in spherical coordinates:
// - without the frequency shift and refraction, and with the QC model, which
//   need no gradients;
// - for the frequency shift (ITFRE), refraction (IREFR 1 or -1), or both;
// - currents of up to 2 m/s; dry vertices, at DEPMIN and below, in the cells
//   around a vertex and in their next cells; boundary vertices; the error at
//   a dual of negative area; and the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swangradvel.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swangradvel_(const float* dep2, const float* ux2, const float* uy2, float* duxdx,
                             float* duxdy, float* duydx, float* duydy, const int* ivert);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// The switches of one case.
struct Gradient {
    int itfre = 0;
    int irefr = 0;
    int iqcm = 0;
    // The grid in degrees north of YOFFS, in spherical coordinates.
    bool spherical = false;
    // Each dry-th vertex is dry, at DEPMIN or below; none if 0.
    int dry = 7;
    int itrace = 0;
};

Gradient switches(int itfre, int irefr) {
    Gradient g;
    g.itfre = itfre;
    g.irefr = irefr;
    return g;
}

// The depths and currents both sides take.
struct Inputs {
    std::vector<float> dep2;
    std::vector<float> ux2;
    std::vector<float> uy2;
};

// The modules and inputs both sides start from.
void prepare(const meshes::Mesh& mesh, const Gradient& g, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c3 = m.swcomm3;
    c3.itfre = g.itfre;
    c3.irefr = g.irefr;
    c3.iqcm = g.iqcm;
    // SwanCompUnstruc calls SwanGradVel only with a current.
    c3.icur = 1;
    if (g.spherical) {
        m.swcomm4.kspher = 1;
        m.swcomm2.yoffs = 52.F;
    }
    m.ocpcomm4.itrace = g.itrace;
    m.ocpcomm4.ltrace = g.itrace > 0;

    const auto nverts = static_cast<std::size_t>(m.swangriddata.nverts);
    std::mt19937 rng(4152);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    in.dep2.assign(nverts, 0.F);
    in.ux2.assign(nverts, 0.F);
    in.uy2.assign(nverts, 0.F);
    for (std::size_t i = 0; i < nverts; ++i) {
        // 0.05 to 500 m, and currents of up to 2 m/s
        in.dep2[i] = 0.05F * math::pow(10.F, 4.F * unit(rng));
        in.ux2[i] = 4.F * unit(rng) - 2.F;
        in.uy2[i] = 4.F * unit(rng) - 2.F;
        if (g.dry > 0 && i % static_cast<std::size_t>(g.dry) == 2) {
            in.dep2[i] = i % 2 == 0 ? c3.depmin : -1.F;
        }
    }
}

// SwanGradVel at every vertex of the mesh, on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Gradient& g) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    // DUXDX, DUXDY, DUYDX and DUYDY of each vertex in turn, from 7, which
    // each call overwrites.
    constexpr std::size_t size = 4;
    std::vector<float> port;
    std::vector<float> ref;
    differential::sides::Case c;
    c.setup = [&] {
        prepare(mesh, g, m, in);
        port.assign(static_cast<std::size_t>(m.swangriddata.nverts) * size, 7.F);
        ref = port;
    };
    c.reference = [&] {
        differential::store(m);
        for (int ivert = 1; ivert <= m.swangriddata.nverts; ++ivert) {
            const std::size_t at = static_cast<std::size_t>(ivert - 1) * size;
            swangradvel_(in.dep2.data(), in.ux2.data(), in.uy2.data(), &ref[at], &ref[at + 1],
                         &ref[at + 2], &ref[at + 3], &ivert);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int ivert = 1; ivert <= port_after.swangriddata.nverts; ++ivert) {
            const std::size_t at = static_cast<std::size_t>(ivert - 1) * size;
            swangradvel(port_after, io, in.dep2.data(), in.ux2.data(), in.uy2.data(), port[at],
                        port[at + 1], port[at + 2], port[at + 3], ivert);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string gradients = differential::mismatches<float>(port, ref);
        if (!gradients.empty()) {
            report += "DUXDX, DUXDY, DUYDX and DUYDY of each vertex: " + gradients + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

// Every switch, on a random grid with dry vertices.
TEST(SwanGradVel, Switches) {
    const meshes::Mesh mesh = meshes::mesh({.nx = 6, .ny = 5, .seed = 51});
    // no gradients
    EXPECT_EQ(compare("off", mesh, switches(0, 0)), "");
    Gradient qcm = switches(1, 1);
    qcm.iqcm = 1;
    EXPECT_EQ(compare("qcm", mesh, qcm), "");
    // the gradients
    EXPECT_EQ(compare("shift", mesh, switches(1, 0)), "");
    EXPECT_EQ(compare("refraction", mesh, switches(0, 1)), "");
    EXPECT_EQ(compare("both", mesh, switches(1, -1)), "");
}

// Other grids: an island, with the vertices numbered at random; the cells
// around one vertex; and small cells.
TEST(SwanGradVel, Grids) {
    Gradient g = switches(1, 1);
    EXPECT_EQ(compare("island",
                      meshes::mesh({.nx = 7,
                                    .ny = 6,
                                    .jitter = 0.35F,
                                    .seed = 52,
                                    .holes = {{2, 4, 2, 4}},
                                    .shuffled = true}),
                      g),
              "");
    g.dry = 0;
    EXPECT_EQ(compare("fan", meshes::fan(7), g), "");
    g.dry = 5;
    EXPECT_EQ(compare("small", meshes::mesh({.nx = 5, .ny = 4, .spacing = 5.F, .seed = 53}), g),
              "");
}

// A grid in degrees, around 52 degrees north.
TEST(SwanGradVel, Spherical) {
    Gradient g = switches(1, 1);
    g.spherical = true;
    EXPECT_EQ(
        compare("spherical", meshes::mesh({.nx = 6, .ny = 5, .spacing = 0.01F, .seed = 54}), g),
        "");
}

// A mirrored grid, whose cells run clockwise: the error.
TEST(SwanGradVel, ClockwiseDual) {
    EXPECT_EQ(compare("clockwise", meshes::mesh({.nx = 5, .ny = 4, .seed = 55, .mirrored = true}),
                      switches(1, 1)),
              "");
}

TEST(SwanGradVel, Trace) {
    Gradient g = switches(1, 1);
    g.dry = 0;
    g.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 3, .ny = 3, .seed = 56}), g), "");
}

}  // namespace
}  // namespace barracuda::swan
