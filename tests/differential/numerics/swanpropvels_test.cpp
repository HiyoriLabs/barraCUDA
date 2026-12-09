// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPropvelS against the reference, at every stencil SwanCompUnstruc makes
// of a random grid, each vertex of each cell with the cell's others and the
// cell's geometry there, for sectors of directions that wrap round the circle
// and for the full circle:
// - without the frequency shift and refraction, and with the frequency shift
//   but neither a changing depth nor a current, which give no velocities;
// - the frequency shift from a changing depth (DYNDEP) and from a current of
//   up to 2 m/s (ICUR), with diffraction (IDIFFR), limited by Courant numbers
//   (PNUMS(33)) that cut many or few of the velocities;
// - refraction from the depth (PNUMS(32) 0) and from the wave numbers
//   (PNUMS(32) 1, with IREFR 1 or -1), with diffraction, the current's shear,
//   the earth's curvature in spherical coordinates, the limiter at low
//   frequencies (PNUMS(29)), and Courant numbers (PNUMS(35));
// - dry vertices, at DEPMIN and below, in the stencil; and the trace.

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
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swanpropvels.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanpropvels_(float* cad, float* cas, const float* ux2, const float* uy2,
                              const float* dep1, const float* dep2, const float* cax,
                              const float* cay, const float* kwave, const float* cgo,
                              const float* spcsig, const int* iddlow, const int* iddtop,
                              const float* ecos, const float* esin, const float* coscos,
                              const float* sincos, const float* sinsin, const float* rdx,
                              const float* rdy, const float* dhdx, const float* dhdy,
                              const float* dkdx, const float* dkdy, const float* duxdx,
                              const float* duxdy, const float* duydx, const float* duydy);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

// SwanCompUnstruc's stencil.
constexpr int kIcmax = 3;

// The switches and sizes of one case.
struct Turning {
    int itfre = 0;
    bool dyndep = false;
    int icur = 0;
    int irefr = 0;
    float pnums32 = 1.F;
    int idiffr = 0;
    // The grid in degrees north of YOFFS, in spherical coordinates.
    bool spherical = false;
    // The limiter at low frequencies (PNUMS(29)).
    bool frlim = false;
    // The Courant numbers of CAS (PNUMS(34)) and CAD (PNUMS(36)); 0 for no
    // limit.
    float cfl_cas = 0.F;
    float cfl_cad = 0.F;
    int mdc = 36;
    int msc = 24;
    // Each dry-th vertex is dry, at DEPMIN or below; none if 0.
    int dry = 7;
    int itrace = 0;
};

// The scalar arguments of one call.
struct Call {
    std::array<int, kIcmax> vs{};
    int iddlow = 0;
    int iddtop = 0;
    std::array<float, 2> rdx{};
    std::array<float, 2> rdy{};
    // DHDX, DHDY, DUXDX, DUXDY, DUYDX and DUYDY
    std::array<float, 6> grad{};
};

// What both sides take: the calls, the fields at the vertices, the
// frequencies and directions, and the arrays of each call in turn.
struct Inputs {
    std::vector<Call> calls;
    std::vector<float> dep1;
    std::vector<float> dep2;
    std::vector<float> ux2;
    std::vector<float> uy2;
    std::vector<float> spcsig;
    std::vector<float> ecos;
    std::vector<float> esin;
    std::vector<float> coscos;
    std::vector<float> sincos;
    std::vector<float> sinsin;
    // MSC by ICMAX each call
    std::vector<float> kwave;
    std::vector<float> cgo;
    // MDC by MSC by ICMAX each call
    std::vector<float> cax;
    std::vector<float> cay;
    // MSC each call
    std::vector<float> dkdx;
    std::vector<float> dkdy;
};

// The modules and inputs both sides start from.
void prepare(const meshes::Mesh& mesh, const Turning& o, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    const float pi2 = 2.F * std::numbers::pi_v<float>;
    c3.icmax = kIcmax;
    c3.mdc = o.mdc;
    c3.msc = o.msc;
    c3.itfre = o.itfre;
    c3.icur = o.icur;
    c3.irefr = o.irefr;
    c3.idiffr = o.idiffr;
    c3.pnums(32) = o.pnums32;
    c3.pnums(29) = o.frlim ? 1.F : 0.F;
    c3.pnums(26) = 0.2F;
    c3.pnums(27) = 2.F;
    c3.pnums(33) = o.cfl_cas > 0.F ? 1.F : 0.F;
    c3.pnums(34) = o.cfl_cas;
    c3.pnums(35) = o.cfl_cad > 0.F ? 1.F : 0.F;
    c3.pnums(36) = o.cfl_cad;
    c3.ddir = pi2 / static_cast<float>(o.mdc);
    c3.frintf = math::log(1.F / 0.04F) / static_cast<float>(o.msc - 1);
    c2.dyndep = o.dyndep;
    c2.rdtim = 1. / 600.;
    if (o.spherical) {
        m.swcomm4.kspher = 1;
        c2.yoffs = 52.F;
    }

    const int nverts = m.swangriddata.nverts;
    const auto nv = static_cast<std::size_t>(nverts);
    const auto mdc = static_cast<std::size_t>(o.mdc);
    const auto msc = static_cast<std::size_t>(o.msc);
    std::mt19937 rng(4155);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + ((hi - lo) * unit(rng)); };

    // relative frequencies from 0.04 to 1 Hz, and the full circle
    in.spcsig.assign(msc, 0.F);
    for (std::size_t is = 0; is < msc; ++is) {
        in.spcsig[is] = (pi2 * 0.04F) * math::exp(c3.frintf * static_cast<float>(is));
    }
    in.ecos.assign(mdc, 0.F);
    in.esin.assign(mdc, 0.F);
    in.coscos.assign(mdc, 0.F);
    in.sincos.assign(mdc, 0.F);
    in.sinsin.assign(mdc, 0.F);
    for (std::size_t id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * c3.ddir;
        in.ecos[id] = math::cos(theta);
        in.esin[id] = math::sin(theta);
        in.coscos[id] = in.ecos[id] * in.ecos[id];
        in.sincos[id] = in.esin[id] * in.ecos[id];
        in.sinsin[id] = in.esin[id] * in.esin[id];
    }

    // depths of 0.05 to 500 m, changing by up to 1 %, currents of up to
    // 2 m/s, and the diffraction parameter, about 1
    in.dep1.assign(nv, 0.F);
    in.dep2.assign(nv, 0.F);
    in.ux2.assign(nv, 0.F);
    in.uy2.assign(nv, 0.F);
    for (std::size_t i = 0; i < nv; ++i) {
        in.dep2[i] = 0.05F * math::pow(10.F, 4.F * unit(rng));
        in.dep1[i] = in.dep2[i] * uniform(0.99F, 1.01F);
        in.ux2[i] = uniform(-2.F, 2.F);
        in.uy2[i] = uniform(-2.F, 2.F);
        if (o.dry > 0 && i % static_cast<std::size_t>(o.dry) == 2) {
            in.dep2[i] = i % 2 == 0 ? c3.depmin : -1.F;
        }
    }
    auto& d = m.m_diffr;
    d.difparam.allocate({nverts});
    d.difpardx.allocate({nverts});
    d.difpardy.allocate({nverts});
    for (int i = 1; i <= nverts; ++i) {
        d.difparam(i) = uniform(0.5F, 1.5F);
        d.difpardx(i) = uniform(-0.002F, 0.002F);
        d.difpardy(i) = uniform(-0.002F, 0.002F);
    }

    // the wave numbers and group velocities at each vertex, as SwanDispParm
    // gives them
    std::vector<float> kv(nv * msc, -1.F);
    std::vector<float> cv(nv * msc, 0.F);
    std::vector<float> n(msc);
    std::vector<float> nd(msc);
    {
        fortran::Io io;
        for (std::size_t i = 0; i < nv; ++i) {
            if (in.dep2[i] > c3.depmin) {
                kscip1(m, io, o.msc, in.spcsig.data(), in.dep2[i], &kv[i * msc], &cv[i * msc],
                       n.data(), nd.data());
            }
        }
    }

    // each vertex of each cell, with the geometry of the cell there
    in.calls.clear();
    in.calls.reserve(3 * mesh.cells.size());
    std::uniform_int_distribution<int> top(1, o.mdc + 1);
    std::uniform_int_distribution<int> width(1, o.mdc);
    const auto& cells = m.swangridobjects.gridobject.cell_grid;
    for (std::size_t ci = 0; ci < mesh.cells.size(); ++ci) {
        for (int k = 1; k <= 3; ++k) {
            const auto& t = mesh.cells[ci];
            Call call;
            call.vs = {t[static_cast<std::size_t>(k - 1)], t[static_cast<std::size_t>(k % 3)],
                       t[static_cast<std::size_t>((k + 1) % 3)]};
            if (in.calls.size() % 4 == 0) {
                call.iddlow = 1;
                call.iddtop = o.mdc;
            } else {
                call.iddtop = top(rng);
                call.iddlow = call.iddtop - width(rng) + 1;
            }
            const model::Geomtype& geom = cells(static_cast<int>(ci) + 1).geom(k);
            call.rdx = {geom.rdx1, geom.rdx2};
            call.rdy = {geom.rdy1, geom.rdy2};
            if (o.spherical) {
                const float y = m.swangridobjects.gridobject.vert_grid(call.vs[0])
                                    .attr(model::SwanGridobjects::verty);
                const float coslat = math::cos(c3.degrad * (y + c2.yoffs));
                for (std::size_t j = 0; j < 2; ++j) {
                    call.rdx[j] = call.rdx[j] / (coslat * m.swcomm4.lendeg);
                    call.rdy[j] = call.rdy[j] / m.swcomm4.lendeg;
                }
            }
            call.grad = {uniform(-0.05F, 0.05F),   uniform(-0.05F, 0.05F),
                         uniform(-0.002F, 0.002F), uniform(-0.002F, 0.002F),
                         uniform(-0.002F, 0.002F), uniform(-0.002F, 0.002F)};
            in.calls.push_back(call);
        }
    }

    // the arrays of each call
    constexpr auto icmax = static_cast<std::size_t>(kIcmax);
    const std::size_t calls = in.calls.size();
    in.kwave.assign(calls * msc * icmax, 0.F);
    in.cgo.assign(in.kwave.size(), 0.F);
    in.cax.assign(calls * mdc * msc * icmax, 0.F);
    in.cay.assign(in.cax.size(), 0.F);
    in.dkdx.assign(calls * msc, 0.F);
    in.dkdy.assign(calls * msc, 0.F);
    for (std::size_t i = 0; i < calls; ++i) {
        for (std::size_t ic = 0; ic < icmax; ++ic) {
            const auto v = static_cast<std::size_t>(in.calls[i].vs[ic] - 1);
            for (std::size_t is = 0; is < msc; ++is) {
                const std::size_t at = (((i * icmax) + ic) * msc) + is;
                in.kwave[at] = kv[(v * msc) + is];
                in.cgo[at] = cv[(v * msc) + is];
                for (std::size_t id = 0; id < mdc; ++id) {
                    const std::size_t x = (at * mdc) + id;
                    in.cax[x] = (in.cgo[at] * in.ecos[id]) + in.ux2[v];
                    in.cay[x] = (in.cgo[at] * in.esin[id]) + in.uy2[v];
                }
            }
        }
        for (std::size_t is = 0; is < msc; ++is) {
            in.dkdx[(i * msc) + is] = uniform(-0.001F, 0.001F);
            in.dkdy[(i * msc) + is] = uniform(-0.001F, 0.001F);
        }
    }

    m.ocpcomm4.itrace = o.itrace;
    m.ocpcomm4.ltrace = o.itrace > 0;
}

// VS of SwanCompdata, as SwanCompUnstruc sets it.
void set_stencil(model::Modules& m, const std::array<int, kIcmax>& vs) {
    for (int ic = 1; ic <= kIcmax; ++ic) {
        m.swancompdata.vs(ic) = vs[static_cast<std::size_t>(ic - 1)];
    }
}

// SwanPropvelS at every stencil of the mesh, on both sides.
std::string compare(const std::string& name, const meshes::Mesh& mesh, const Turning& o) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    const auto msc = static_cast<std::size_t>(o.msc);
    const std::size_t ksize = msc * static_cast<std::size_t>(kIcmax);
    const std::size_t xsize = static_cast<std::size_t>(o.mdc) * ksize;
    // CAD and CAS of each call in turn, MDC by MSC each, from 7, which each
    // call overwrites.
    const std::size_t block = static_cast<std::size_t>(o.mdc) * msc;
    const std::size_t size = 2 * block;
    std::vector<float> port;
    std::vector<float> ref;
    differential::sides::Case c;
    c.setup = [&] {
        prepare(mesh, o, m, in);
        port.assign(in.calls.size() * size, 7.F);
        ref = port;
    };
    c.reference = [&] {
        model::Modules state = m;
        for (std::size_t i = 0; i < in.calls.size(); ++i) {
            const Call& call = in.calls[i];
            set_stencil(state, call.vs);
            differential::store(state);
            const std::size_t at = i * size;
            swanpropvels_(&ref[at], &ref[at + block], in.ux2.data(), in.uy2.data(), in.dep1.data(),
                          in.dep2.data(), &in.cax[i * xsize], &in.cay[i * xsize],
                          &in.kwave[i * ksize], &in.cgo[i * ksize], in.spcsig.data(), &call.iddlow,
                          &call.iddtop, in.ecos.data(), in.esin.data(), in.coscos.data(),
                          in.sincos.data(), in.sinsin.data(), call.rdx.data(), call.rdy.data(),
                          &call.grad[0], &call.grad[1], &in.dkdx[i * msc], &in.dkdy[i * msc],
                          &call.grad[2], &call.grad[3], &call.grad[4], &call.grad[5]);
            differential::load(state);
        }
        ref_after = state;
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t i = 0; i < in.calls.size(); ++i) {
            const Call& call = in.calls[i];
            set_stencil(port_after, call.vs);
            const std::size_t at = i * size;
            swanpropvels(port_after, io, &port[at], &port[at + block], in.ux2.data(), in.uy2.data(),
                         in.dep1.data(), in.dep2.data(), &in.cax[i * xsize], &in.cay[i * xsize],
                         &in.kwave[i * ksize], &in.cgo[i * ksize], in.spcsig.data(), call.iddlow,
                         call.iddtop, in.ecos.data(), in.esin.data(), in.coscos.data(),
                         in.sincos.data(), in.sinsin.data(), call.rdx.data(), call.rdy.data(),
                         call.grad[0], call.grad[1], &in.dkdx[i * msc], &in.dkdy[i * msc],
                         call.grad[2], call.grad[3], call.grad[4], call.grad[5]);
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
                "CAD and CAS, " + std::to_string(size) + " values a call: " + velocities + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

const meshes::Mesh& grid() {
    static const meshes::Mesh mesh = meshes::mesh({.nx = 4, .ny = 3, .seed = 81});
    return mesh;
}

// No velocities.
TEST(SwanPropvelS, Off) {
    Turning o;
    EXPECT_EQ(compare("off", grid(), o), "");
    o.itfre = 1;
    EXPECT_EQ(compare("steady", grid(), o), "");
}

// The frequency shift: from a changing depth, from a current, and from both
// with diffraction, without and with Courant numbers that cut few and many
// of the velocities.
TEST(SwanPropvelS, FrequencyShift) {
    Turning o;
    o.itfre = 1;
    o.dyndep = true;
    EXPECT_EQ(compare("dyndep", grid(), o), "");
    o.dyndep = false;
    o.icur = 1;
    o.cfl_cas = 0.9F;
    EXPECT_EQ(compare("current", grid(), o), "");
    o.dyndep = true;
    o.idiffr = 1;
    o.cfl_cas = 0.01F;
    EXPECT_EQ(compare("both", grid(), o), "");
}

// Refraction from the depth and from the wave numbers, with diffraction, the
// current's shear, and the limiters.
TEST(SwanPropvelS, Refraction) {
    Turning o;
    o.irefr = 1;
    o.pnums32 = 0.F;
    EXPECT_EQ(compare("depth", grid(), o), "");
    o.irefr = -1;
    o.pnums32 = 1.F;
    o.icur = 1;
    o.idiffr = 1;
    EXPECT_EQ(compare("wnum", grid(), o), "");
    o.frlim = true;
    o.cfl_cad = 0.5F;
    EXPECT_EQ(compare("limited", grid(), o), "");
    o.pnums32 = 0.F;
    o.idiffr = 0;
    o.cfl_cad = 0.02F;
    EXPECT_EQ(compare("depth-limited", grid(), o), "");
}

// Both, everything on, in Cartesian and spherical coordinates, and on few
// frequencies and directions.
TEST(SwanPropvelS, Both) {
    Turning o;
    o.itfre = 1;
    o.dyndep = true;
    o.icur = 1;
    o.irefr = 1;
    o.idiffr = 1;
    o.frlim = true;
    o.cfl_cas = 0.2F;
    o.cfl_cad = 0.2F;
    EXPECT_EQ(compare("cartesian", grid(), o), "");
    o.mdc = 12;
    o.msc = 10;
    EXPECT_EQ(compare("few", grid(), o), "");
    const meshes::Mesh degrees = meshes::mesh({.nx = 4, .ny = 3, .spacing = 0.001F, .seed = 82});
    o.spherical = true;
    o.mdc = 36;
    o.msc = 24;
    EXPECT_EQ(compare("spherical", degrees, o), "");
    o.pnums32 = 0.F;
    o.icur = 0;
    EXPECT_EQ(compare("spherical-depth", degrees, o), "");
}

TEST(SwanPropvelS, Trace) {
    Turning o;
    o.itfre = 1;
    o.icur = 1;
    o.irefr = 1;
    o.mdc = 12;
    o.msc = 10;
    o.dry = 0;
    o.itrace = 1;
    EXPECT_EQ(compare("trace", meshes::mesh({.nx = 2, .ny = 2, .seed = 83}), o), "");
}

}  // namespace
}  // namespace barracuda::swan
