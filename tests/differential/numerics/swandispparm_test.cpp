// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanDispParm against the reference, at every stencil SwanCompUnstruc makes
// of a random grid, each vertex of each cell with the cell's others, for 10
// to 36 frequencies:
// - without mud, and over a uniform (PMUD(1)) or a varying (MUDL2) mud layer,
//   some of it too thin for KSCIP2, and MUDL2 read without mud;
// - depths from 0.05 to 500 m, and dry vertices, at DEPMIN and below;
// - the trace.

#include <gtest/gtest.h>

#include <array>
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
#include "numerics/swandispparm.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swandispparm_(float* kwave, float* cgo, float* dmw, const float* dep2,
                              const float* mudl2, const float* spcsig);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// SwanCompUnstruc's stencil.
constexpr int kIcmax = 3;

// The switches and sizes of one case.
struct Dispersion {
    int imud = 0;
    bool varmud = false;
    int msc = 24;
    // Each dry-th vertex is dry, at DEPMIN or below; none if 0.
    int dry = 7;
    int itrace = 0;
};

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

// The stencils of SwanCompUnstruc: each vertex of each cell, then the cell's
// next two in turn.
std::vector<std::array<int, kIcmax>> stencils(const meshes::Mesh& mesh) {
    std::vector<std::array<int, kIcmax>> all;
    all.reserve(3 * mesh.cells.size());
    for (const auto& t : mesh.cells) {
        for (std::size_t k = 0; k < 3; ++k) {
            all.push_back({t[k], t[(k + 1) % 3], t[(k + 2) % 3]});
        }
    }
    return all;
}

// VS of SwanCompdata, as SwanCompUnstruc sets it.
void set_stencil(model::Modules& m, const std::array<int, kIcmax>& vs) {
    for (int ic = 1; ic <= kIcmax; ++ic) {
        m.swancompdata.vs(ic) = vs[static_cast<std::size_t>(ic - 1)];
    }
}

// The modules and inputs both sides start from.
void prepare(const meshes::Mesh& mesh, const Dispersion& o, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c3 = m.swcomm3;
    c3.icmax = kIcmax;
    c3.imud = o.imud;
    c3.pmud(1) = 0.4F;
    c3.msc = o.msc;
    m.swcomm2.varmud = o.varmud;
    m.ocpcomm4.itrace = o.itrace;
    m.ocpcomm4.ltrace = o.itrace > 0;

    const auto nverts = static_cast<std::size_t>(m.swangriddata.nverts);
    std::mt19937 rng(4153);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    in.dep2.assign(nverts, 0.F);
    in.mudl2.assign(nverts, 0.F);
    for (std::size_t i = 0; i < nverts; ++i) {
        // 0.05 to 500 m, and mud layers of up to 1.5 m, some too thin for
        // KSCIP2
        in.dep2[i] = 0.05F * math::pow(10.F, 4.F * unit(rng));
        in.mudl2[i] = i % 5 == 0 ? 0.F : 1.5F * unit(rng);
        if (o.dry > 0 && i % static_cast<std::size_t>(o.dry) == 2) {
            in.dep2[i] = i % 2 == 0 ? c3.depmin : -1.F;
        }
    }
    in.spcsig = frequencies(o.msc);
}

// SwanDispParm at every stencil of the mesh, on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Dispersion& o) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    const std::vector<std::array<int, kIcmax>> calls = stencils(mesh);
    // KWAVE, CGO and DMW of each stencil in turn, MSC by ICMAX each, from 7,
    // which DMW keeps where SWAN sets none.
    const std::size_t block = static_cast<std::size_t>(o.msc) * kIcmax;
    const std::size_t size = 3 * block;
    std::vector<float> port(calls.size() * size, 7.F);
    std::vector<float> ref = port;
    differential::sides::Case c;
    c.setup = [&] { prepare(mesh, o, m, in); };
    c.reference = [&] {
        model::Modules state = m;
        for (std::size_t i = 0; i < calls.size(); ++i) {
            set_stencil(state, calls[i]);
            differential::store(state);
            const std::size_t at = i * size;
            swandispparm_(&ref[at], &ref[at + block], &ref[at + (2 * block)], in.dep2.data(),
                          in.mudl2.data(), in.spcsig.data());
            differential::load(state);
        }
        ref_after = state;
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t i = 0; i < calls.size(); ++i) {
            set_stencil(port_after, calls[i]);
            const std::size_t at = i * size;
            swandispparm(port_after, io, &port[at], &port[at + block], &port[at + (2 * block)],
                         in.dep2.data(), in.mudl2.data(), in.spcsig.data());
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string waves = differential::mismatches<float>(port, ref);
        if (!waves.empty()) {
            report += "KWAVE, CGO and DMW, " + std::to_string(size) +
                      " values a stencil: " + waves + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

const meshes::Mesh& grid() {
    static const meshes::Mesh mesh = meshes::mesh({.nx = 5, .ny = 4, .seed = 61});
    return mesh;
}

TEST(SwanDispParm, WithoutMud) {
    Dispersion o;
    EXPECT_EQ(compare("plain", grid(), o), "");
    o.msc = 10;
    o.dry = 3;
    EXPECT_EQ(compare("few", grid(), o), "");
    // MUDL2 read without mud
    o.msc = 36;
    o.dry = 7;
    o.varmud = true;
    EXPECT_EQ(compare("varmud", grid(), o), "");
}

TEST(SwanDispParm, Mud) {
    for (const bool varmud : {false, true}) {
        Dispersion o;
        o.imud = 1;
        o.varmud = varmud;
        o.msc = varmud ? 36 : 24;
        EXPECT_EQ(compare(varmud ? "varying" : "uniform", grid(), o), "") << varmud;
    }
}

TEST(SwanDispParm, Trace) {
    Dispersion o;
    o.imud = 1;
    o.msc = 10;
    o.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 2, .ny = 2, .seed = 62}), o), "");
}

}  // namespace
}  // namespace barracuda::swan
