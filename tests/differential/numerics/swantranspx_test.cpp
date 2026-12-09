// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanTranspX against the reference, at a vertex of an unstructured grid and
// the two upwave vertices of one of its cells: spectra of 12 to 36
// directions and 10 to 36 frequencies, velocities of either sign up to about
// 30 m/s, the selections SwanSweepSel makes (sectors that wrap round the
// circle, every direction, none), frequencies from the first or above it,
// obstacles that let none, some or all of the waves through, Cartesian and
// spherical coordinates, stationary and nonstationary runs that take the
// old action density from AC2 (ITERMX 1) or from AC1, and garbage in the
// matrix, the right-hand side and the transports, which SwanTranspX adds
// to; and the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swantranspx.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swantranspx_(float* amat, float* rhs, const float* ac2, const float* ac1,
                             const float* cax, const float* cay, const float* rdx, const float* rdy,
                             const float* obredf, const int* idcmin, const int* idcmax,
                             const int* isslow, const int* isstop, float* trac0, float* trac1);

namespace barracuda::swan {
namespace {

constexpr float pi = std::numbers::pi_v<float>;
constexpr float degree = pi / 180.F;
// SwanCompUnstruc's stencil: the vertex and its two upwave vertices.
constexpr int icmax = 3;
constexpr int mtrnp = model::Swcomm3::mtrnp;
constexpr int nverts = 9;

struct Trial {
    int mdc = 0;
    int msc = 0;
    int kspher = 0;
    int nstatc = 0;
    int itermx = 1;
    double rdtim = 0.;
    std::array<float, 3> coslat{};
    // The stencil, VS(1:3).
    std::array<int, 3> vs{};
    std::vector<float> ac2{};  // (mdc, msc, nverts)
    std::vector<float> ac1{};
    std::vector<float> cax{};  // (mdc, msc, icmax)
    std::vector<float> cay{};
    std::array<float, 2> rdx{};
    std::array<float, 2> rdy{};
    std::vector<float> obredf{};  // (mdc, msc, 2)
    std::vector<int> idcmin{};
    std::vector<int> idcmax{};
    int isslow = 1;
    int isstop = 0;
};

// What SwanTranspX adds to.
struct System {
    std::vector<float> amat{};  // (mdc, msc, 5)
    std::vector<float> rhs{};  // (mdc, msc)
    std::vector<float> trac0{};  // (mdc, msc, mtrnp)
    std::vector<float> trac1{};
};

std::size_t bins(const Trial& t) {
    return static_cast<std::size_t>(t.mdc) * static_cast<std::size_t>(t.msc);
}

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

// The contravariant base vectors at a vertex of a cell with an angle of 10
// to 150 degrees there, in any orientation, as SwanGridCell computes them.
void random_cell(Trial& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float a1 = (2.F * pi) * unit(rng);
    const float a2 = a1 + ((10.F + (140.F * unit(rng))) * degree);
    const float l1 = 20.F + (1980.F * unit(rng));
    const float l2 = 20.F + (1980.F * unit(rng));
    const float dx1 = -(l1 * math::cos(a1));
    const float dy1 = -(l1 * math::sin(a1));
    const float dx2 = -(l2 * math::cos(a2));
    const float dy2 = -(l2 * math::sin(a2));
    const float rdet = 1.F / ((dy2 * dx1) - (dy1 * dx2));
    t.rdx = {dy2 * rdet, -(dy1 * rdet)};
    t.rdy = {-(dx2 * rdet), dx1 * rdet};
}

// The directions of each frequency, as SwanSweepSel sets them: none (9 to
// -9), all, or a sector, which may wrap below the first direction.
void sectors(Trial& t, std::mt19937& rng) {
    std::uniform_int_distribution<int> kind(0, 7);
    t.idcmin.assign(static_cast<std::size_t>(t.msc), 0);
    t.idcmax.assign(static_cast<std::size_t>(t.msc), 0);
    for (std::size_t is = 0; is < t.idcmin.size(); ++is) {
        const int k = kind(rng);
        if (k == 0) {
            t.idcmin[is] = 9;
            t.idcmax[is] = -9;
        } else if (k == 1) {
            t.idcmin[is] = 1;
            t.idcmax[is] = t.mdc;
        } else {
            const int lo = std::uniform_int_distribution<int>(2 - t.mdc, t.mdc)(rng);
            const int hi = std::uniform_int_distribution<int>(std::max(lo, 1),
                                                              std::min(lo + t.mdc - 1, t.mdc))(rng);
            t.idcmin[is] = lo;
            t.idcmax[is] = hi;
        }
    }
}

Trial make_trial(std::mt19937& rng, int kspher, int nstatc, int itermx) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    Trial t;
    t.mdc = std::uniform_int_distribution<int>(12, 36)(rng);
    t.msc = std::uniform_int_distribution<int>(10, 36)(rng);
    t.kspher = kspher;
    t.nstatc = nstatc;
    t.itermx = itermx;
    const std::array<double, 3> steps{60., 600., 3600.};
    const int step = std::uniform_int_distribution<int>(0, 2)(rng);
    t.rdtim = 1. / steps.at(static_cast<std::size_t>(step));
    const float lat = 70.F * unit(rng);
    for (float& c : t.coslat) {
        const float offset = 0.05F * unit(rng);
        c = math::cos((lat + offset) * degree);
    }
    std::vector<int> order(nverts);
    std::iota(order.begin(), order.end(), 1);
    std::shuffle(order.begin(), order.end(), rng);
    t.vs = {order[0], order[1], order[2]};

    // Frequencies on SWAN's logarithmic grid from 0.04 to 1 Hz, and a full
    // circle of directions.
    const auto ns = static_cast<std::size_t>(t.msc);
    const auto ndir = static_cast<std::size_t>(t.mdc);
    std::vector<float> sig(ns);
    const float frintf = math::log(1.F / 0.04F) / static_cast<float>(t.msc - 1);
    for (std::size_t is = 0; is < ns; ++is) {
        sig[is] = ((2.F * pi) * 0.04F) * math::exp(frintf * static_cast<float>(is));
    }
    const float ddir = (2.F * pi) / static_cast<float>(t.mdc);
    std::vector<float> theta(ndir);
    for (std::size_t id = 0; id < ndir; ++id) {
        theta[id] = (static_cast<float>(id) + 0.5F) * ddir;
    }

    // Noisy JONSWAP action densities at every vertex, and the last time
    // step's near them.
    const std::size_t n = bins(t);
    t.ac2.assign(n * nverts, 0.F);
    t.ac1.assign(n * nverts, 0.F);
    for (std::size_t v = 0; v < static_cast<std::size_t>(nverts); ++v) {
        const float tp = 4.F + (8.F * unit(rng));
        const float sigp = (2.F * pi) / tp;
        const float dir = (2.F * pi) * unit(rng);
        const float size = 0.01F + (2.F * unit(rng));
        for (std::size_t is = 0; is < ns; ++is) {
            for (std::size_t id = 0; id < ndir; ++id) {
                const std::size_t i = id + (ndir * is) + (n * v);
                const float noise = 0.8F + (0.4F * unit(rng));
                t.ac2[i] = (size * jonswap(sig[is], sigp, theta[id], dir)) * noise;
                const float change = 0.9F + (0.2F * unit(rng));
                t.ac1[i] = t.ac2[i] * change;
            }
        }
    }

    // The velocities at the stencil's vertices, in water 2 to 100 m deep
    // with currents up to 2 m/s each way.
    t.cax.assign(n * icmax, 0.F);
    t.cay.assign(n * icmax, 0.F);
    for (std::size_t ic = 0; ic < static_cast<std::size_t>(icmax); ++ic) {
        const float depth = 2.F + (98.F * unit(rng));
        const float ux = (4.F * unit(rng)) - 2.F;
        const float uy = (4.F * unit(rng)) - 2.F;
        const std::vector<float> cg = group_velocities(sig, depth);
        for (std::size_t is = 0; is < ns; ++is) {
            for (std::size_t id = 0; id < ndir; ++id) {
                const std::size_t i = id + (ndir * is) + (n * ic);
                t.cax[i] = (cg[is] * math::cos(theta[id])) + ux;
                t.cay[i] = (cg[is] * math::sin(theta[id])) + uy;
            }
        }
    }

    random_cell(t, rng);

    // No obstacle, one that lets a third through, or one whose transmission
    // varies from bin to bin, between none and all.
    t.obredf.assign(n * 2, 1.F);
    const int obstacle = std::uniform_int_distribution<int>(0, 2)(rng);
    for (float& f : t.obredf) {
        if (obstacle == 1) {
            f = 0.3F;
        } else if (obstacle == 2) {
            const float u = unit(rng);
            f = u < 0.2F ? 0.F : (u < 0.4F ? 1.F : unit(rng));
        }
    }

    sectors(t, rng);
    t.isslow = unit(rng) < 0.8F ? 1 : std::uniform_int_distribution<int>(2, 3)(rng);
    t.isstop = std::uniform_int_distribution<int>(t.isslow - 1, t.msc)(rng);
    return t;
}

// Garbage in what SwanTranspX adds to: zeros, which leave its terms as they
// are, or values smaller than them or about as large.
System garbage(const Trial& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(-1.F, 1.F);
    const std::array<float, 3> scales{0.F, 1.E-3F, 1.F};
    const int pick = std::uniform_int_distribution<int>(0, 2)(rng);
    const float scale = scales.at(static_cast<std::size_t>(pick));
    const std::size_t n = bins(t);
    System s;
    s.amat.resize(n * 5);
    s.rhs.resize(n);
    s.trac0.resize(n * mtrnp);
    s.trac1.resize(n * mtrnp);
    for (std::vector<float>* a : {&s.amat, &s.rhs, &s.trac0, &s.trac1}) {
        for (float& x : *a) {
            x = scale * value(rng);
        }
    }
    return s;
}

void set_modules(model::Modules& m, const Trial& t) {
    auto& c3 = m.swcomm3;
    c3.mdc = t.mdc;
    c3.msc = t.msc;
    c3.icmax = icmax;
    c3.mcgrd = nverts;
    c3.nstatc = t.nstatc;
    c3.itermx = t.itermx;
    for (int ic = 1; ic <= 3; ++ic) {
        const auto k = static_cast<std::size_t>(ic - 1);
        c3.coslat(ic) = t.coslat.at(k);
        c3.kcgrd(ic) = t.vs.at(k);
        m.swancompdata.vs(ic) = t.vs.at(k);
    }
    m.swcomm4.kspher = t.kspher;
    m.swcomm2.rdtim = t.rdtim;
    m.swangriddata.nverts = nverts;
}

void reference(const Trial& t, System& s) {
    swantranspx_(s.amat.data(), s.rhs.data(), t.ac2.data(), t.ac1.data(), t.cax.data(),
                 t.cay.data(), t.rdx.data(), t.rdy.data(), t.obredf.data(), t.idcmin.data(),
                 t.idcmax.data(), &t.isslow, &t.isstop, s.trac0.data(), s.trac1.data());
}

void port(model::Modules& m, fortran::Io& io, const Trial& t, System& s) {
    swantranspx(m, io, s.amat.data(), s.rhs.data(), t.ac2.data(), t.ac1.data(), t.cax.data(),
                t.cay.data(), t.rdx.data(), t.rdy.data(), t.obredf.data(), t.idcmin.data(),
                t.idcmax.data(), t.isslow, t.isstop, s.trac0.data(), s.trac1.data());
}

std::string differences(const System& port_system, const System& ref_system) {
    std::string out;
    const auto check = [&out](const char* name, const std::vector<float>& p,
                              const std::vector<float>& r) {
        const std::string diff = differential::mismatches<float>(p, r);
        if (!diff.empty()) {
            out += std::string(name) + ":" + diff + "\n";
        }
    };
    check("AMAT", port_system.amat, ref_system.amat);
    check("RHS", port_system.rhs, ref_system.rhs);
    check("TRAC0", port_system.trac0, ref_system.trac0);
    check("TRAC1", port_system.trac1, ref_system.trac1);
    return out;
}

// Runs both sides on a trial in this process: empty when they agree.
std::string compare(const Trial& t, const System& start) {
    model::Modules m{};
    set_modules(m, t);
    differential::store(m);
    fortran::Io io;
    System port_system = start;
    System ref_system = start;
    port(m, io, t, port_system);
    reference(t, ref_system);
    model::Modules after{};
    differential::load(after);
    return differences(port_system, ref_system) +
           differential::sides::joined(differential::differences(m, after));
}

std::string describe(const Trial& t) {
    std::ostringstream text;
    text << "MDC " << t.mdc << ", MSC " << t.msc << ", KSPHER " << t.kspher << ", NSTATC "
         << t.nstatc << ", ITERMX " << t.itermx << ", ISSLOW " << t.isslow << ", ISSTOP "
         << t.isstop;
    return text.str();
}

TEST(SwanTranspX, MatchesReference) {
    std::mt19937 rng(4080);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int updated = 0;
    for (int kspher = 0; kspher <= 1; ++kspher) {
        for (int nstatc = 0; nstatc <= 1; ++nstatc) {
            for (const int itermx : {1, 2}) {
                for (int trial = 0; trial < 30; ++trial) {
                    const Trial t = make_trial(rng, kspher, nstatc, itermx);
                    const System start = garbage(t, rng);
                    EXPECT_EQ(compare(t, start), "") << describe(t) << ", trial " << trial;
                    for (int is = t.isslow; is <= t.isstop; ++is) {
                        const auto k = static_cast<std::size_t>(is - 1);
                        updated += std::max(0, (t.idcmax[k] - t.idcmin[k]) + 1);
                    }
                }
            }
        }
    }
    EXPECT_GT(updated, 10000);
}

TEST(SwanTranspX, Trace) {
    // ITRACE 1 traces the first two of three calls, which add to the same
    // system.
    std::mt19937 rng(77);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const Trial t = make_trial(rng, 0, 1, 2);
    const System start = garbage(t, rng);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    System port_system = start;
    System ref_system = start;
    differential::sides::Case s;
    s.setup = [&] {
        m = differential::sides::swan_defaults();
        set_modules(m, t);
        m.ocpcomm4.itrace = 1;
        m.ocpcomm4.ltrace = true;
    };
    s.reference = [&] {
        differential::store(m);
        for (int call = 0; call < 3; ++call) {
            reference(t, ref_system);
        }
        differential::load(ref_after);
    };
    s.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < 3; ++call) {
            port(port_after, io, t, port_system);
        }
    };
    s.differences = [&] {
        return differences(port_system, ref_system) +
               differential::sides::joined(differential::differences(port_after, ref_after));
    };
    EXPECT_EQ(differential::sides::compare("trace", s), "");
}

}  // namespace
}  // namespace barracuda::swan
