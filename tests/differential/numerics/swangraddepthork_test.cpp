// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGradDepthorK against the reference, at every vertex of random grids,
// one with an island and its vertices numbered at random, of a fan of cells
// around one vertex, of a mirrored grid, whose centroid duals run clockwise,
// and of a grid in spherical coordinates:
// - without the frequency shift and refraction, with only one of ITFRE and
//   ICUR, and with PNUMS(32) neither 0 nor 1, which need no gradient;
// - the depth gradient, for the frequency shift (ITFRE and ICUR) or for
//   refraction from the depth (PNUMS(32) 0); the wave number gradient, for
//   refraction from the wave numbers (PNUMS(32) 1, with IREFR 1 or -1); and
//   both;
// - without mud, and over a uniform (PMUD(1)) or a varying (MUDL2) mud
//   layer, some of it too thin for KSCIP2;
// - dry vertices, at DEPMIN and below, in the cells around a vertex and in
//   their next cells; boundary vertices; the error at a dual of negative
//   area; and the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swangraddepthork.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swangraddepthork_(const float* dep2, const float* mudl2, const float* spcsig,
                                  float* dhdx, float* dhdy, float* dkdx, float* dkdy,
                                  const int* ivert);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// The switches and sizes of one case.
struct Gradient {
    int itfre = 0;
    int icur = 0;
    int irefr = 0;
    float pnums32 = 1.F;
    int imud = 0;
    bool varmud = false;
    int msc = 24;
    // The grid in degrees north of YOFFS, in spherical coordinates.
    bool spherical = false;
    // Each dry-th vertex is dry, at DEPMIN or below; none if 0.
    int dry = 7;
    int itrace = 0;
};

Gradient switches(int itfre, int icur, int irefr, float pnums32) {
    Gradient g;
    g.itfre = itfre;
    g.icur = icur;
    g.irefr = irefr;
    g.pnums32 = pnums32;
    return g;
}

// The depths, mud layers and frequencies both sides take.
struct Inputs {
    std::vector<float> dep2;
    std::vector<float> mudl2;
    std::vector<float> spcsig;
};

// msc relative frequencies from 0.04 to 1 Hz, spaced logarithmically.
std::vector<float> frequencies(int msc) {
    const float pi2 = 2.F * std::numbers::pi_v<float>;
    const float frintf = math::log(1.F / 0.04F) / static_cast<float>(msc - 1);
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    for (std::size_t is = 0; is < spcsig.size(); ++is) {
        spcsig[is] = (pi2 * 0.04F) * math::exp(frintf * static_cast<float>(is));
    }
    return spcsig;
}

// The modules and inputs both sides start from.
void prepare(const meshes::Mesh& mesh, const Gradient& g, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c3 = m.swcomm3;
    c3.itfre = g.itfre;
    c3.icur = g.icur;
    c3.irefr = g.irefr;
    c3.pnums(32) = g.pnums32;
    c3.imud = g.imud;
    c3.pmud(1) = 0.4F;
    c3.msc = g.msc;
    m.swcomm2.varmud = g.varmud;
    if (g.spherical) {
        m.swcomm4.kspher = 1;
        m.swcomm2.yoffs = 52.F;
    }
    m.ocpcomm4.itrace = g.itrace;
    m.ocpcomm4.ltrace = g.itrace > 0;

    const auto nverts = static_cast<std::size_t>(m.swangriddata.nverts);
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    in.dep2.assign(nverts, 0.F);
    in.mudl2.assign(nverts, 0.F);
    for (std::size_t i = 0; i < nverts; ++i) {
        // 0.05 to 500 m, and mud layers of up to 1.5 m, some too thin for
        // KSCIP2
        in.dep2[i] = 0.05F * math::pow(10.F, 4.F * unit(rng));
        in.mudl2[i] = i % 5 == 0 ? 0.F : 1.5F * unit(rng);
        if (g.dry > 0 && i % static_cast<std::size_t>(g.dry) == 2) {
            in.dep2[i] = i % 2 == 0 ? c3.depmin : -1.F;
        }
    }
    in.spcsig = frequencies(g.msc);
}

// SwanGradDepthorK at every vertex of the mesh, on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Gradient& g) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    // DHDX, DHDY, DKDX and DKDY of each vertex in turn, from 7, which each
    // call overwrites.
    const auto msc = static_cast<std::size_t>(g.msc);
    const std::size_t size = 2 + (2 * msc);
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
            swangraddepthork_(in.dep2.data(), in.mudl2.data(), in.spcsig.data(), &ref[at],
                              &ref[at + 1], &ref[at + 2], &ref[at + 2 + msc], &ivert);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int ivert = 1; ivert <= port_after.swangriddata.nverts; ++ivert) {
            const std::size_t at = static_cast<std::size_t>(ivert - 1) * size;
            swangraddepthork(port_after, io, in.dep2.data(), in.mudl2.data(), in.spcsig.data(),
                             port[at], port[at + 1], &port[at + 2], &port[at + 2 + msc], ivert);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string gradients = differential::mismatches<float>(port, ref);
        if (!gradients.empty()) {
            report += "DHDX, DHDY, DKDX and DKDY, " + std::to_string(size) +
                      " values a vertex: " + gradients + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

// Every switch, on a random grid with dry vertices.
TEST(SwanGradDepthorK, Switches) {
    const meshes::Mesh mesh = meshes::mesh({.nx = 6, .ny = 5, .seed = 41});
    // no gradient
    EXPECT_EQ(compare("off", mesh, switches(0, 0, 0, 1.F)), "");
    EXPECT_EQ(compare("itfre", mesh, switches(1, 0, 0, 1.F)), "");
    EXPECT_EQ(compare("icur", mesh, switches(0, 1, 0, 0.F)), "");
    EXPECT_EQ(compare("pnums32-2", mesh, switches(0, 0, 1, 2.F)), "");
    // the depth gradient
    EXPECT_EQ(compare("shift", mesh, switches(1, 1, 0, 1.F)), "");
    EXPECT_EQ(compare("refraction-depth", mesh, switches(0, 0, 1, 0.F)), "");
    EXPECT_EQ(compare("shift-refraction-depth", mesh, switches(1, 1, 1, 0.F)), "");
    // the wave number gradient, and both
    EXPECT_EQ(compare("refraction-wnum", mesh, switches(0, 1, 1, 1.F)), "");
    EXPECT_EQ(compare("shift-refraction-wnum", mesh, switches(1, 1, -1, 1.F)), "");
}

// Other grids: an island, with the vertices numbered at random; the cells
// around one vertex; and small cells.
TEST(SwanGradDepthorK, Grids) {
    Gradient g = switches(1, 1, 1, 1.F);
    g.msc = 36;
    EXPECT_EQ(compare("island",
                      meshes::mesh({.nx = 7,
                                    .ny = 6,
                                    .jitter = 0.35F,
                                    .seed = 42,
                                    .holes = {{2, 4, 2, 4}},
                                    .shuffled = true}),
                      g),
              "");
    g.dry = 0;
    EXPECT_EQ(compare("fan", meshes::fan(7), g), "");
    g.msc = 10;
    g.dry = 5;
    EXPECT_EQ(compare("small", meshes::mesh({.nx = 5, .ny = 4, .spacing = 5.F, .seed = 43}), g),
              "");
}

// The wave numbers over a uniform and a varying mud layer.
TEST(SwanGradDepthorK, Mud) {
    const meshes::Mesh mesh = meshes::mesh({.nx = 6, .ny = 5, .seed = 44});
    for (const bool varmud : {false, true}) {
        Gradient g = switches(1, 1, 1, 1.F);
        g.imud = 1;
        g.varmud = varmud;
        EXPECT_EQ(compare(varmud ? "varying" : "uniform", mesh, g), "") << varmud;
    }
    // MUDL2 read without mud
    Gradient g = switches(0, 0, 1, 1.F);
    g.varmud = true;
    EXPECT_EQ(compare("no-mud", mesh, g), "");
}

// A grid in degrees, around 52 degrees north.
TEST(SwanGradDepthorK, Spherical) {
    const meshes::Mesh mesh = meshes::mesh({.nx = 6, .ny = 5, .spacing = 0.01F, .seed = 45});
    for (const float pnums32 : {0.F, 1.F}) {
        Gradient g = switches(1, 1, 1, pnums32);
        g.spherical = true;
        EXPECT_EQ(compare("pnums32-" + std::to_string(static_cast<int>(pnums32)), mesh, g), "")
            << pnums32;
    }
}

// A mirrored grid, whose cells run clockwise: the error at the depth
// gradient, which ends the routine, and at the wave number gradient.
TEST(SwanGradDepthorK, ClockwiseDual) {
    const meshes::Mesh mesh = meshes::mesh({.nx = 5, .ny = 4, .seed = 46, .mirrored = true});
    EXPECT_EQ(compare("depth", mesh, switches(1, 1, 1, 1.F)), "");
    EXPECT_EQ(compare("wnum", mesh, switches(0, 0, 1, 1.F)), "");
}

TEST(SwanGradDepthorK, Trace) {
    Gradient g = switches(1, 1, 1, 1.F);
    g.imud = 1;
    g.msc = 10;
    g.dry = 0;
    g.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 3, .ny = 3, .seed = 47}), g), "");
}

}  // namespace
}  // namespace barracuda::swan
