// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPropvelX against the reference, at every stencil SwanCompUnstruc makes
// of a random grid, each vertex of each cell with the cell's others, for the
// full circle of 12 to 36 directions and 10 to 36 frequencies:
// - without and with a current of up to 2 m/s (ICUR);
// - without diffraction, with diffraction (IDIFFR) but PDIFFR(3) 0, which
//   leaves the velocities as they are, and with both;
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
#include "numerics/swanpropvelx.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanpropvelx_(float* cax, float* cay, const float* ux2, const float* uy2,
                              const float* cgo, const float* ecos, const float* esin);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// SwanCompUnstruc's stencil.
constexpr int kIcmax = 3;

// The switches and sizes of one case.
struct Velocity {
    int icur = 0;
    int idiffr = 0;
    float pdiffr3 = 0.F;
    int mdc = 36;
    int msc = 24;
    int itrace = 0;
};

// The currents, group velocities and directions both sides take: CGO for
// each stencil in turn.
struct Inputs {
    std::vector<float> ux2;
    std::vector<float> uy2;
    std::vector<float> cgo;
    std::vector<float> ecos;
    std::vector<float> esin;
};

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
void prepare(const meshes::Mesh& mesh, const Velocity& o, std::size_t calls, model::Modules& m,
             Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c3 = m.swcomm3;
    c3.icmax = kIcmax;
    c3.mdc = o.mdc;
    c3.msc = o.msc;
    c3.icur = o.icur;
    c3.idiffr = o.idiffr;
    c3.pdiffr(3) = o.pdiffr3;
    m.ocpcomm4.itrace = o.itrace;
    m.ocpcomm4.ltrace = o.itrace > 0;

    const int nverts = m.swangriddata.nverts;
    std::mt19937 rng(4154);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    // the diffraction parameter, about 1
    auto& d = m.m_diffr;
    d.difparam.allocate({nverts});
    d.difpardx.allocate({nverts});
    d.difpardy.allocate({nverts});
    const auto size = static_cast<std::size_t>(nverts);
    in.ux2.assign(size, 0.F);
    in.uy2.assign(size, 0.F);
    for (int i = 1; i <= nverts; ++i) {
        d.difparam(i) = 0.5F + unit(rng);
        d.difpardx(i) = 0.001F * (unit(rng) - 0.5F);
        d.difpardy(i) = 0.001F * (unit(rng) - 0.5F);
    }
    for (std::size_t i = 0; i < size; ++i) {
        in.ux2[i] = 4.F * unit(rng) - 2.F;
        in.uy2[i] = 4.F * unit(rng) - 2.F;
    }
    // group velocities of 0.5 to 20 m/s, and some of dry points
    in.cgo.assign(calls * static_cast<std::size_t>(o.msc) * kIcmax, 0.F);
    for (std::size_t i = 0; i < in.cgo.size(); ++i) {
        in.cgo[i] = i % 11 == 4 ? 0.F : 0.5F + 19.5F * unit(rng);
    }
    // the full circle
    const float ddir = (2.F * std::numbers::pi_v<float>) / static_cast<float>(o.mdc);
    in.ecos.assign(static_cast<std::size_t>(o.mdc), 0.F);
    in.esin.assign(static_cast<std::size_t>(o.mdc), 0.F);
    for (std::size_t id = 0; id < in.ecos.size(); ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * ddir;
        in.ecos[id] = math::cos(theta);
        in.esin[id] = math::sin(theta);
    }
}

// SwanPropvelX at every stencil of the mesh, on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Velocity& o) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    const std::vector<std::array<int, kIcmax>> calls = stencils(mesh);
    const std::size_t stride = static_cast<std::size_t>(o.msc) * kIcmax;
    // CAX and CAY of each stencil in turn, MDC by MSC by ICMAX each, from 7,
    // which each call overwrites.
    const std::size_t block = static_cast<std::size_t>(o.mdc) * stride;
    const std::size_t size = 2 * block;
    std::vector<float> port(calls.size() * size, 7.F);
    std::vector<float> ref = port;
    differential::sides::Case c;
    c.setup = [&] { prepare(mesh, o, calls.size(), m, in); };
    c.reference = [&] {
        model::Modules state = m;
        for (std::size_t i = 0; i < calls.size(); ++i) {
            set_stencil(state, calls[i]);
            differential::store(state);
            const std::size_t at = i * size;
            swanpropvelx_(&ref[at], &ref[at + block], in.ux2.data(), in.uy2.data(),
                          &in.cgo[i * stride], in.ecos.data(), in.esin.data());
            differential::load(state);
        }
        ref_after = state;
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t i = 0; i < calls.size(); ++i) {
            set_stencil(port_after, calls[i]);
            const std::size_t at = i * size;
            swanpropvelx(port_after, io, &port[at], &port[at + block], in.ux2.data(), in.uy2.data(),
                         &in.cgo[i * stride], in.ecos.data(), in.esin.data());
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string velocities = differential::mismatches<float>(port, ref);
        if (!velocities.empty()) {
            report +=
                "CAX and CAY, " + std::to_string(size) + " values a stencil: " + velocities + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

const meshes::Mesh& grid() {
    static const meshes::Mesh mesh = meshes::mesh({.nx = 4, .ny = 3, .seed = 71});
    return mesh;
}

Velocity switches(int icur, int idiffr, float pdiffr3) {
    Velocity o;
    o.icur = icur;
    o.idiffr = idiffr;
    o.pdiffr3 = pdiffr3;
    return o;
}

TEST(SwanPropvelX, Switches) {
    EXPECT_EQ(compare("still", grid(), switches(0, 0, 1.F)), "");
    EXPECT_EQ(compare("current", grid(), switches(1, 0, 0.F)), "");
    EXPECT_EQ(compare("diffraction-off", grid(), switches(1, 1, 0.F)), "");
    EXPECT_EQ(compare("diffraction", grid(), switches(0, 1, 1.F)), "");
    EXPECT_EQ(compare("both", grid(), switches(1, 1, 1.F)), "");
}

TEST(SwanPropvelX, Sizes) {
    Velocity o = switches(1, 1, 1.F);
    o.mdc = 12;
    o.msc = 10;
    EXPECT_EQ(compare("small", grid(), o), "");
    o.mdc = 13;
    o.msc = 36;
    EXPECT_EQ(compare("odd", grid(), o), "");
}

TEST(SwanPropvelX, Trace) {
    Velocity o = switches(1, 1, 1.F);
    o.mdc = 12;
    o.msc = 10;
    o.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 2, .ny = 2, .seed = 72}), o), "");
}

}  // namespace
}  // namespace barracuda::swan
