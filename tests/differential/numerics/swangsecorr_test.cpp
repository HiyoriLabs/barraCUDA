// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGSECorr against the reference, at every vertex of random unstructured
// grids: Cartesian grids with an island and numbered at random, one from
// each grid generator, a grid whose cells run clockwise (where the area of
// the dual cell is negative and nothing is added), and a spherical grid in
// degrees; spectra of 12 to 36 directions and 12 to 36 frequencies whose
// densities vary from vertex to vertex, wave ages of half a day and four
// days, the selections SwanSweepSel makes (sectors that wrap round the
// circle, every direction, none), up to the first, the second, a middle or
// the last frequency, so that each of the three spreads of the group
// velocity is taken; boundary vertices, where nothing is added; zeros or
// garbage in the right-hand side and TRAC0, which SwanGSECorr adds to; and
// the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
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
#include "numerics/swangsecorr.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swangsecorr_(float* rhs, const float* ac2, const float* cgo, const float* spcdir,
                             const int* idcmin, const int* idcmax, const int* isslow,
                             const int* isstop, float* trac0);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

constexpr float pi = std::numbers::pi_v<float>;
// SwanCompUnstruc's stencil: the vertex and its two upwave vertices.
constexpr int icmax = 3;
constexpr int mtrnp = model::Swcomm3::mtrnp;

// A grid, and the spectral space and settings of a run on it.
struct Setting {
    meshes::Spec spec{};
    int mdc = 36;
    int msc = 24;
    int kspher = 0;
    // The latitude of the grid's origin, on spherical coordinates (degrees).
    float yoffs = 0.F;
    float wavage = 43200.F;
    int itrace = 0;
    // Calls at each vertex.
    int calls = 2;
};

// A call at vertex ivert.
struct Trial {
    int ivert = 0;
    std::vector<int> idcmin{};
    std::vector<int> idcmax{};
    int isslow = 1;
    int isstop = 0;
    // What the right-hand side and TRAC0 hold before the call.
    std::vector<float> rhs{};
    std::vector<float> trac0{};
};

// The spectral arrays of a run, which every call reads.
struct Spectra {
    std::vector<float> ac2{};  // (mdc, msc, nverts)
    std::vector<float> cgo{};  // (msc, icmax)
    std::vector<float> spcdir{};  // (mdc, 6)
};

// A JONSWAP spectrum's shape at sig, peaked at sigp, with a cos^2 spread
// about dir, as action density.
float jonswap(float sig, float sigp, float theta, float dir) {
    const auto s = static_cast<double>(sig);
    const auto p = static_cast<double>(sigp);
    const double width = s <= p ? 0.07 : 0.09;
    const double r = std::exp(-((s - p) * (s - p)) / (2. * width * width * p * p));
    const double shape =
        std::pow(s / p, -5.) * std::exp(-1.25 * std::pow(p / s, 4.)) * std::pow(3.3, r);
    const double spread =
        std::max(0., std::cos(static_cast<double>(theta) - static_cast<double>(dir)));
    return static_cast<float>((shape * spread * spread) / s);
}

// The group velocities at the frequencies sig in water d deep.
std::vector<float> group_velocities(const std::vector<float>& sig, float d) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;
    std::vector<float> k(sig.size());
    std::vector<float> cg(sig.size());
    std::vector<float> n(sig.size());
    std::vector<float> dnd(sig.size());
    kscip1(m, io, static_cast<int>(sig.size()), sig.data(), d, k.data(), cg.data(), n.data(),
           dnd.data());
    return cg;
}

// Frequencies on SWAN's logarithmic grid from 0.04 to 1 Hz and a full circle
// of directions; at each vertex a noisy JONSWAP spectrum whose size and mean
// direction change across the grid; and the group velocities of the
// stencil's vertices, in water 8 to 12 m deep.
Spectra spectra(const Setting& st, const meshes::Mesh& mesh, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto ns = static_cast<std::size_t>(st.msc);
    const auto ndir = static_cast<std::size_t>(st.mdc);
    const std::size_t nv = mesh.xy.size();
    std::vector<float> sig(ns);
    const float frintf = math::log(1.F / 0.04F) / static_cast<float>(st.msc - 1);
    for (std::size_t is = 0; is < ns; ++is) {
        sig[is] = ((2.F * pi) * 0.04F) * math::exp(frintf * static_cast<float>(is));
    }
    const float ddir = (2.F * pi) / static_cast<float>(st.mdc);
    Spectra sp;
    sp.spcdir.assign(ndir * 6, 0.F);
    for (std::size_t id = 0; id < ndir; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * ddir;
        const float cs = math::cos(theta);
        const float sn = math::sin(theta);
        sp.spcdir[id] = theta;
        sp.spcdir[id + ndir] = cs;
        sp.spcdir[id + (2 * ndir)] = sn;
        sp.spcdir[id + (3 * ndir)] = cs * cs;
        sp.spcdir[id + (4 * ndir)] = cs * sn;
        sp.spcdir[id + (5 * ndir)] = sn * sn;
    }

    float xmin = mesh.xy[0][0];
    float xmax = xmin;
    float ymin = mesh.xy[0][1];
    float ymax = ymin;
    for (const auto& p : mesh.xy) {
        xmin = std::min(xmin, p[0]);
        xmax = std::max(xmax, p[0]);
        ymin = std::min(ymin, p[1]);
        ymax = std::max(ymax, p[1]);
    }
    const float sigp = (2.F * pi) / (5.F + (6.F * unit(rng)));
    sp.ac2.assign(ndir * ns * nv, 0.F);
    for (std::size_t v = 0; v < nv; ++v) {
        const float fx = (mesh.xy[v][0] - xmin) / (xmax - xmin);
        const float fy = (mesh.xy[v][1] - ymin) / (ymax - ymin);
        const float size = 0.2F + fx + (0.5F * fy);
        const float dir = (1.F + fx) - fy;
        for (std::size_t is = 0; is < ns; ++is) {
            for (std::size_t id = 0; id < ndir; ++id) {
                const float noise = 0.9F + (0.2F * unit(rng));
                sp.ac2[id + (ndir * is) + (ndir * ns * v)] =
                    (size * jonswap(sig[is], sigp, sp.spcdir[id], dir)) * noise;
            }
        }
    }

    sp.cgo.assign(ns * icmax, 0.F);
    for (std::size_t ic = 0; ic < static_cast<std::size_t>(icmax); ++ic) {
        const std::vector<float> cg = group_velocities(sig, 8.F + (2.F * static_cast<float>(ic)));
        std::copy(cg.begin(), cg.end(), sp.cgo.begin() + static_cast<std::ptrdiff_t>(ns * ic));
    }
    return sp;
}

// The directions of each frequency, as SwanSweepSel sets them: none (9 to
// -9), all, or a sector, which may wrap below the first direction.
void sectors(Trial& t, int mdc, int msc, std::mt19937& rng) {
    std::uniform_int_distribution<int> kind(0, 7);
    t.idcmin.assign(static_cast<std::size_t>(msc), 0);
    t.idcmax.assign(static_cast<std::size_t>(msc), 0);
    for (std::size_t is = 0; is < t.idcmin.size(); ++is) {
        const int k = kind(rng);
        if (k == 0) {
            t.idcmin[is] = 9;
            t.idcmax[is] = -9;
        } else if (k == 1) {
            t.idcmin[is] = 1;
            t.idcmax[is] = mdc;
        } else {
            const int lo = std::uniform_int_distribution<int>(2 - mdc, mdc)(rng);
            const int hi = std::uniform_int_distribution<int>(std::max(lo, 1),
                                                              std::min(lo + mdc - 1, mdc))(rng);
            t.idcmin[is] = lo;
            t.idcmax[is] = hi;
        }
    }
}

// The calls at every vertex: up to the first, the second, a middle or the
// last frequency in turn, onto zeros or small garbage.
std::vector<Trial> trials(const Setting& st, std::size_t nverts, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(-1.E-4F, 1.E-4F);
    const std::array<int, 4> stops{1, 2, st.msc / 2, st.msc};
    const std::size_t n = static_cast<std::size_t>(st.mdc) * static_cast<std::size_t>(st.msc);
    std::vector<Trial> all;
    for (std::size_t v = 1; v <= nverts; ++v) {
        for (int call = 0; call < st.calls; ++call) {
            Trial t;
            t.ivert = static_cast<int>(v);
            sectors(t, st.mdc, st.msc, rng);
            t.isslow = 1;
            t.isstop = stops.at((v + static_cast<std::size_t>(call)) % stops.size());
            t.rhs.assign(n, 0.F);
            t.trac0.assign(n * mtrnp, 0.F);
            if (call % 2 == 1) {
                for (float& x : t.rhs) {
                    x = value(rng);
                }
                for (float& x : t.trac0) {
                    x = value(rng);
                }
            }
            all.push_back(t);
        }
    }
    return all;
}

void set_modules(model::Modules& m, const Setting& st, int nverts) {
    auto& c3 = m.swcomm3;
    c3.mdc = st.mdc;
    c3.msc = st.msc;
    c3.icmax = icmax;
    c3.mcgrd = nverts;
    c3.ddir = (2.F * pi) / static_cast<float>(st.mdc);
    m.swcomm2.yoffs = st.yoffs;
    m.swcomm4.kspher = st.kspher;
    m.swcomm4.wavage = st.wavage;
    m.ocpcomm4.itrace = st.itrace;
    m.ocpcomm4.ltrace = st.itrace > 0;
}

// The stencil SwanCompUnstruc sets before the call: the vertex, and here two
// others, which SwanGSECorr does not read.
void set_vertex(model::Modules& m, int ivert) {
    const int nverts = m.swangriddata.nverts;
    m.swancompdata.vs(1) = ivert;
    m.swancompdata.vs(2) = (ivert % nverts) + 1;
    m.swancompdata.vs(3) = ((ivert + 1) % nverts) + 1;
    for (int ic = 1; ic <= 3; ++ic) {
        m.swcomm3.kcgrd(ic) = m.swancompdata.vs(ic);
    }
}

std::string compare(const std::string& name, const Setting& st) {
    // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::mt19937 rng(st.spec.seed + 500);
    const meshes::Mesh mesh = meshes::mesh(st.spec);
    const std::size_t nverts = mesh.xy.size();
    const Spectra sp = spectra(st, mesh, rng);
    const std::vector<Trial> all = trials(st, nverts, rng);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    // The right-hand side and TRAC0 after each call.
    std::vector<std::vector<float>> port_out(2 * all.size());
    std::vector<std::vector<float>> ref_out(2 * all.size());
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, mesh, st.spec.generator);
        meshes::reference_topology(m);
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        set_modules(m, st, static_cast<int>(nverts));
    };
    c.reference = [&] {
        model::Modules ref_m = m;
        for (std::size_t k = 0; k < all.size(); ++k) {
            const Trial& t = all[k];
            set_vertex(ref_m, t.ivert);
            differential::store(ref_m);
            std::vector<float> rhs = t.rhs;
            std::vector<float> trac0 = t.trac0;
            swangsecorr_(rhs.data(), sp.ac2.data(), sp.cgo.data(), sp.spcdir.data(),
                         t.idcmin.data(), t.idcmax.data(), &t.isslow, &t.isstop, trac0.data());
            ref_out[2 * k] = rhs;
            ref_out[(2 * k) + 1] = trac0;
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t k = 0; k < all.size(); ++k) {
            const Trial& t = all[k];
            set_vertex(port_after, t.ivert);
            std::vector<float> rhs = t.rhs;
            std::vector<float> trac0 = t.trac0;
            swangsecorr(port_after, io, rhs.data(), sp.ac2.data(), sp.cgo.data(), sp.spcdir.data(),
                        t.idcmin.data(), t.idcmax.data(), t.isslow, t.isstop, trac0.data());
            port_out[2 * k] = rhs;
            port_out[(2 * k) + 1] = trac0;
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        for (std::size_t k = 0; k < all.size(); ++k) {
            const std::string rhs =
                differential::mismatches<float>(port_out[2 * k], ref_out[2 * k]);
            const std::string trac0 =
                differential::mismatches<float>(port_out[(2 * k) + 1], ref_out[(2 * k) + 1]);
            if (!rhs.empty() || !trac0.empty()) {
                out += "vertex " + std::to_string(all[k].ivert);
                out += ", ISSTOP " + std::to_string(all[k].isstop);
                out += ": RHS" + rhs;
                out += " TRAC0" + trac0 + "\n";
                break;
            }
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

TEST(SwanGSECorr, CartesianGrids) {
    const std::array<Setting, 3> settings{{
        {.spec = {.nx = 7, .ny = 6, .spacing = 150.F, .seed = 31}, .mdc = 36, .msc = 32},
        {.spec = {.nx = 8,
                  .ny = 6,
                  .jitter = 0.3F,
                  .seed = 32,
                  .holes = {{3, 5, 2, 4}},
                  .shuffled = true},
         .mdc = 24,
         .msc = 20,
         .wavage = 345600.F},
        {.spec = {.nx = 6,
                  .ny = 5,
                  .spacing = 2000.F,
                  .seed = 33,
                  .generator = model::SwanGriddata::meth_adcirc},
         .mdc = 12,
         .msc = 36},
    }};
    for (std::size_t k = 0; k < settings.size(); ++k) {
        EXPECT_EQ(compare("grid-" + std::to_string(k), settings.at(k)), "") << k;
    }
}

TEST(SwanGSECorr, ClockwiseCells) {
    // Every dual cell's area is negative: nothing is added.
    const Setting st{
        .spec = {.nx = 6, .ny = 5, .seed = 34, .mirrored = true}, .mdc = 18, .msc = 12};
    EXPECT_EQ(compare("clockwise", st), "");
}

TEST(SwanGSECorr, SphericalGrid) {
    // A grid of 0.01 degrees at 52 degrees north.
    const Setting st{.spec = {.nx = 7, .ny = 5, .spacing = 0.01F, .seed = 35},
                     .mdc = 36,
                     .msc = 30,
                     .kspher = 1,
                     .yoffs = 52.F};
    EXPECT_EQ(compare("spherical", st), "");
}

TEST(SwanGSECorr, Trace) {
    // ITRACE 1 traces the first two calls.
    const Setting st{
        .spec = {.nx = 3, .ny = 3, .seed = 36}, .mdc = 12, .msc = 12, .itrace = 1, .calls = 1};
    EXPECT_EQ(compare("trace", st), "");
}

}  // namespace
}  // namespace barracuda::swan
