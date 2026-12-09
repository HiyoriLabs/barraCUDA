// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanDiffPar against the reference, on random grids, one with an island and
// its vertices numbered at random, one of cells a few metres wide, over
// which the wave height changes fast enough for delta to fall below -1, on a
// fan of cells around one vertex, on a mirrored grid, whose centroid duals
// run clockwise, and on a grid in spherical coordinates: JONSWAP-like spectra
// with noise, vertices without energy, dry vertices, at DEPMIN and below,
// boundary vertices, and the trace.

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
#include "numerics/swandiffpar.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swandiffpar_(const float* ac2, const float* dep2, const float* spcsig);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// The sizes and fields of one case.
struct Diffraction {
    int mdc = 24;
    int msc = 20;
    // The grid in degrees north of YOFFS, in spherical coordinates.
    bool spherical = false;
    // The ratio of the largest to the smallest wave height.
    float spread = 3.F;
    // Each dry-th vertex is dry, at DEPMIN or below, and each calm-th has no
    // energy; none if 0.
    int dry = 9;
    int calm = 11;
    int itrace = 0;
};

// The action densities, depths and frequencies both sides take.
struct Inputs {
    std::vector<float> ac2;
    std::vector<float> dep2;
    std::vector<float> spcsig;
};

// The modules and inputs both sides start from.
void prepare(const meshes::Mesh& mesh, const Diffraction& o, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c3 = m.swcomm3;
    const float pi2 = 2.F * std::numbers::pi_v<float>;
    c3.mdc = o.mdc;
    c3.msc = o.msc;
    c3.ddir = pi2 / static_cast<float>(o.mdc);
    c3.frintf = math::log(1.F / 0.04F) / static_cast<float>(o.msc - 1);
    c3.idiffr = 1;
    if (o.spherical) {
        m.swcomm4.kspher = 1;
        m.swcomm2.yoffs = 52.F;
    }

    const int nverts = m.swangriddata.nverts;
    const auto nv = static_cast<std::size_t>(nverts);
    const auto mdc = static_cast<std::size_t>(o.mdc);
    const auto msc = static_cast<std::size_t>(o.msc);
    std::mt19937 rng(4156);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);

    // DIFPARAM and its gradients, which SwanDiffPar sets everywhere
    auto& d = m.m_diffr;
    d.difparam.allocate({nverts}, 5.F);
    d.difpardx.allocate({nverts}, -5.F);
    d.difpardy.allocate({nverts}, 7.F);

    // relative frequencies from 0.04 to 1 Hz
    in.spcsig.assign(msc, 0.F);
    for (std::size_t is = 0; is < msc; ++is) {
        in.spcsig[is] = (pi2 * 0.04F) * math::exp(c3.frintf * static_cast<float>(is));
    }

    // depths of 1 to 50 m, and spectra peaking at 0.1 Hz with a spread of
    // the cosine squared round a direction of each vertex's own, scaled by
    // up to spread squared, with noise of 10 %
    in.dep2.assign(nv, 0.F);
    in.ac2.assign(nv * msc * mdc, 0.F);
    const float sigp = pi2 * 0.1F;
    for (std::size_t i = 0; i < nv; ++i) {
        in.dep2[i] = math::pow(50.F, unit(rng));
        if (o.dry > 0 && i % static_cast<std::size_t>(o.dry) == 2) {
            in.dep2[i] = i % 2 == 0 ? c3.depmin : -1.F;
        }
        const float scale = math::pow(o.spread, 2.F * unit(rng));
        const float dir = pi2 * unit(rng);
        const bool calm = o.calm > 0 && i % static_cast<std::size_t>(o.calm) == 4;
        for (std::size_t is = 0; is < msc; ++is) {
            const float ratio = sigp / in.spcsig[is];
            const float shape = (ratio * ratio) * (ratio * ratio);
            const float energy = (0.01F * scale) * math::exp(-1.25F * shape) * (shape * ratio);
            for (std::size_t id = 0; id < mdc; ++id) {
                const float theta = (static_cast<float>(id) + 0.5F) * c3.ddir;
                const float spreading = math::cos(0.5F * (theta - dir));
                const float noise = 0.9F + (0.2F * unit(rng));
                in.ac2[(((i * msc) + is) * mdc) + id] =
                    calm ? 0.F : (((energy * (spreading * spreading)) * noise) / in.spcsig[is]);
            }
        }
    }

    m.ocpcomm4.itrace = o.itrace;
    m.ocpcomm4.ltrace = o.itrace > 0;
}

// SwanDiffPar on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Diffraction& o) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    differential::sides::Case c;
    c.setup = [&] { prepare(mesh, o, m, in); };
    c.reference = [&] {
        differential::store(m);
        swandiffpar_(in.ac2.data(), in.dep2.data(), in.spcsig.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swandiffpar(port_after, io, in.ac2.data(), in.dep2.data(), in.spcsig.data());
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

TEST(SwanDiffPar, Grids) {
    const Diffraction o;
    EXPECT_EQ(compare("plain", meshes::mesh({.nx = 7, .ny = 6, .seed = 91}), o), "");
    EXPECT_EQ(compare("island",
                      meshes::mesh({.nx = 7,
                                    .ny = 6,
                                    .jitter = 0.35F,
                                    .seed = 92,
                                    .holes = {{2, 4, 2, 4}},
                                    .shuffled = true}),
                      o),
              "");
    Diffraction fan;
    fan.dry = 0;
    fan.calm = 0;
    EXPECT_EQ(compare("fan", meshes::fan(8), fan), "");
}

// Cells a few metres wide and wave heights a factor 30 apart, so that delta
// falls below -1 at the vertices where the wave height peaks.
TEST(SwanDiffPar, SteepHeights) {
    Diffraction o;
    o.spread = 30.F;
    o.mdc = 36;
    o.msc = 30;
    EXPECT_EQ(compare("steep", meshes::mesh({.nx = 7, .ny = 6, .spacing = 4.F, .seed = 93}), o),
              "");
}

// A mirrored grid, whose cells run clockwise: no positive area anywhere.
TEST(SwanDiffPar, ClockwiseDual) {
    EXPECT_EQ(compare("clockwise", meshes::mesh({.nx = 5, .ny = 4, .seed = 94, .mirrored = true}),
                      Diffraction{}),
              "");
}

// A grid in degrees, around 52 degrees north, of cells about 50 m wide.
TEST(SwanDiffPar, Spherical) {
    Diffraction o;
    o.spherical = true;
    o.spread = 10.F;
    EXPECT_EQ(
        compare("spherical", meshes::mesh({.nx = 6, .ny = 5, .spacing = 0.0005F, .seed = 95}), o),
        "");
}

TEST(SwanDiffPar, Trace) {
    Diffraction o;
    o.mdc = 12;
    o.msc = 10;
    o.dry = 0;
    o.calm = 0;
    o.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 3, .ny = 3, .seed = 96}), o), "");
}

}  // namespace
}  // namespace barracuda::swan
