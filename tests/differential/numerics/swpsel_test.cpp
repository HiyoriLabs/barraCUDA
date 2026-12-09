// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPSEL against the reference, for the propagation velocities of a
// spectrum at one point:
// - the study's full circle of 36 directions and 35 frequencies on its
//   rotated grid, in all four sweeps, without and with currents strong
//   enough to block or turn the high frequencies;
// - directional sectors, including ones that lie wholly inside or outside a
//   sweep, and sectors of one or two bins, which are widened with currents;
// - velocities of random sign, which split a frequency into several
//   direction sectors, wrap them around the circle and widen the direction
//   range beyond the circle;
// - velocities that are exactly zero, of either sign.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "numerics/swpsel.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swpsel_(const int* swpdir, int* idcmin, int* idcmax, const float* cax,
                        const float* cay, int* anybin, int* iscmin, int* iscmax, int* idtot,
                        int* istot, int* iddlow, int* iddtop, int* isstop, const float* dep2,
                        const float* ux2, const float* uy2, const float* spcdir, const float* rdx,
                        const float* rdy, const int* kgrpnt);

namespace barracuda::swan {
namespace {

constexpr int micmax = model::Swcomm3::micmax;
constexpr float pi = std::numbers::pi_v<float>;
constexpr int mxc = 3;
constexpr int myc = 3;
constexpr int mcgrd = (mxc * myc) + 1;
constexpr std::size_t maxbins = std::size_t{36} * 35;

struct Case {
    int mdc = 0;
    int msc = 0;
    bool fulcir = true;
    int icur = 0;
    int swpdir = 1;
    std::vector<float> cax;  // CAX(:,:,1)
    std::vector<float> cay;
    std::array<float, 2> rdx{};
    std::array<float, 2> rdy{};
};

Case make(int mdc, int msc, bool fulcir, int icur, int swpdir) {
    Case c;
    c.mdc = mdc;
    c.msc = msc;
    c.fulcir = fulcir;
    c.icur = icur;
    c.swpdir = swpdir;
    return c;
}

// The derivative coefficients SWGEOM gives on a regular grid turned by
// alpc, with meshes dx by dy.
void geometry(Case& c, float alpc, float dx, float dy) {
    const float cospc = math::cos(alpc);
    const float sinpc = math::sin(alpc);
    const float sx = c.swpdir == 1 || c.swpdir == 4 ? 1.F : -1.F;
    const float sy = c.swpdir <= 2 ? 1.F : -1.F;
    const float dx1 = sx * (dx * cospc);
    const float dy1 = sx * (dx * sinpc);
    const float dx2 = -(sy * (dy * sinpc));
    const float dy2 = sy * (dy * cospc);
    const float det = (dy2 * dx1) - (dy1 * dx2);
    c.rdx = {dy2 / det, -(dy1 / det)};
    c.rdy = {-(dx2 / det), dx1 / det};
}

// Velocities of a spectrum with mdc directions from dir1, spaced ddir, and
// msc frequencies from 0.035 Hz, in water of depth d with current (ux, uy).
void spectrum(Case& c, float dir1, float ddir, float d, float ux, float uy) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;
    std::vector<float> sig(static_cast<std::size_t>(c.msc));
    const float frintf = math::log(1.F / 0.035F) / static_cast<float>(c.msc - 1);
    for (int is = 1; is <= c.msc; ++is) {
        sig[is - 1] = (2.F * pi) * 0.035F * math::exp(frintf * static_cast<float>(is - 1));
    }
    std::vector<float> k(sig.size());
    std::vector<float> cg(sig.size());
    std::vector<float> n(sig.size());
    std::vector<float> nd(sig.size());
    kscip1(m, io, c.msc, sig.data(), d, k.data(), cg.data(), n.data(), nd.data());
    c.cax.assign(static_cast<std::size_t>(c.mdc) * c.msc, 0.F);
    c.cay = c.cax;
    for (int is = 1; is <= c.msc; ++is) {
        for (int id = 1; id <= c.mdc; ++id) {
            const float dir = dir1 + (static_cast<float>(id - 1) * ddir);
            const std::size_t i = (id - 1) + (static_cast<std::size_t>(c.mdc) * (is - 1));
            c.cax[i] = (cg[is - 1] * math::cos(dir)) + ux;
            c.cay[i] = (cg[is - 1] * math::sin(dir)) + uy;
        }
    }
}

// Runs port and reference on a case and returns the first difference.
std::string compare(const Case& c) {
    const int mdc = c.mdc;
    const int msc = c.msc;
    model::Modules m{};
    m.swcomm3.mdc = mdc;
    m.swcomm3.msc = msc;
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.icur = c.icur;
    m.swcomm3.fulcir = c.fulcir;
    m.swcomm3.grav = 9.81F;
    m.swcomm3.pi = pi;
    m.swcomm3.ixcgrd(1) = 2;
    m.swcomm3.iycgrd(1) = 2;
    m.swcomm3.kcgrd(1) = 6;
    differential::store(m);
    fortran::Io io;

    const auto bins = static_cast<std::size_t>(mdc) * msc;
    if (bins > maxbins) {
        return "too many bins";
    }
    std::vector<float> cax(bins * micmax, 0.F);
    std::vector<float> cay(bins * micmax, 0.F);
    for (std::size_t i = 0; i < bins; ++i) {
        cax[i] = c.cax[i];
        cay[i] = c.cay[i];
        cax[bins + i] = 99.F;  // the neighbours, which SWPSEL ignores
        cay[bins + i] = -99.F;
    }
    std::array<float, micmax> rdx{};
    std::array<float, micmax> rdy{};
    rdx.fill(5.F);
    rdy.fill(-5.F);
    rdx[0] = c.rdx[0];
    rdx[1] = c.rdx[1];
    rdy[0] = c.rdy[0];
    rdy[1] = c.rdy[1];
    const std::vector<float> dep2(mcgrd, 10.F);
    const std::vector<float> ux2(mcgrd, 0.F);
    const std::vector<float> uy2(mcgrd, 0.F);
    std::vector<float> spcdir(static_cast<std::size_t>(mdc) * 6, 0.F);
    std::vector<int> kgrpnt(static_cast<std::size_t>(mxc) * myc);
    for (std::size_t i = 0; i < kgrpnt.size(); ++i) {
        kgrpnt[i] = static_cast<int>(i) + 2;
    }

    std::vector<int> idcmin(msc, -77);
    std::vector<int> idcmax(msc, -77);
    std::vector<int> iscmin(mdc, -77);
    std::vector<int> iscmax(mdc, -77);
    std::array<bool, maxbins> anybin{};
    anybin.fill(true);
    std::vector<int> anybin_ref(bins, 1);
    std::vector<int> idcmin_ref = idcmin;
    std::vector<int> idcmax_ref = idcmax;
    std::vector<int> iscmin_ref = iscmin;
    std::vector<int> iscmax_ref = iscmax;
    std::array<int, 5> scalars{-55, -55, -55, -55, -55};
    std::array<int, 5> scalars_ref = scalars;

    swpsel(m, io, c.swpdir, idcmin.data(), idcmax.data(), cax.data(), cay.data(), anybin.data(),
           iscmin.data(), iscmax.data(), scalars[0], scalars[1], scalars[2], scalars[3], scalars[4],
           dep2.data(), ux2.data(), uy2.data(), spcdir.data(), rdx.data(), rdy.data(),
           kgrpnt.data());
    swpsel_(&c.swpdir, idcmin_ref.data(), idcmax_ref.data(), cax.data(), cay.data(),
            anybin_ref.data(), iscmin_ref.data(), iscmax_ref.data(), &scalars_ref[0],
            &scalars_ref[1], &scalars_ref[2], &scalars_ref[3], &scalars_ref[4], dep2.data(),
            ux2.data(), uy2.data(), spcdir.data(), rdx.data(), rdy.data(), kgrpnt.data());

    std::vector<int> anybin_port(bins);
    for (std::size_t i = 0; i < bins; ++i) {
        anybin_port[i] = anybin[i] ? 1 : 0;
    }
    std::ostringstream report;
    const auto check = [&report](const char* name, const auto& port, const auto& ref) {
        const std::string diff = differential::mismatches<int>(port, ref);
        if (!diff.empty() && report.str().empty()) {
            report << name << ": " << diff;
        }
    };
    check("ANYBIN", anybin_port, anybin_ref);
    check("IDCMIN", idcmin, idcmin_ref);
    check("IDCMAX", idcmax, idcmax_ref);
    check("ISCMIN", iscmin, iscmin_ref);
    check("ISCMAX", iscmax, iscmax_ref);
    check("IDTOT ISTOT IDDLOW IDDTOP ISSTOP", scalars, scalars_ref);
    model::Modules after{};
    differential::load(after);
    const auto state = differential::differences(m, after);
    if (!state.empty() && report.str().empty()) {
        report << "module state: " << state.front();
    }
    return report.str();
}

std::string describe(const Case& c) {
    std::ostringstream text;
    text << "MDC " << c.mdc << " MSC " << c.msc << " FULCIR " << c.fulcir << " ICUR " << c.icur
         << " sweep " << c.swpdir;
    return text.str();
}

TEST(Swpsel, StudySpectrum) {
    // CIRCLE 36 0.035 1.0 34 on the rotated grids, with currents up to
    // 3 m/s in water 2 to 30 m deep.
    std::mt19937 rng(229);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float alpc = -100.5223F * (pi / 180.F);
    const float ddir = (2.F * pi) / 36.F;
    for (int trial = 0; trial < 60; ++trial) {
        const int icur = trial < 10 ? 0 : 1;
        const float speed = icur == 0 ? 0.F : 3.F * unit(rng);
        const float towards = (2.F * pi) * unit(rng);
        const float depth = 2.F + (28.F * unit(rng));
        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            Case c = make(36, 35, true, icur, swpdir);
            geometry(c, alpc, 250.F, 250.F);
            spectrum(c, 0.5F * ddir, ddir, depth, speed * math::cos(towards),
                     speed * math::sin(towards));
            EXPECT_EQ(compare(c), "") << describe(c) << " trial " << trial;
        }
    }
}

TEST(Swpsel, Sectors) {
    // Sectors of 1 to 24 bins of 5 degrees, anywhere on the circle, on grids
    // turned at random.
    std::mt19937 rng(851);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> width(1, 24);
    const float ddir = 5.F * (pi / 180.F);
    for (int trial = 0; trial < 200; ++trial) {
        const int icur = trial % 2;
        const float speed = icur == 0 ? 0.F : 1.5F * unit(rng);
        const float towards = (2.F * pi) * unit(rng);
        const float alpc = (2.F * pi) * unit(rng);
        const float dir1 = (2.F * pi) * unit(rng);
        const int mdc = width(rng);
        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            Case c = make(mdc, 12, false, icur, swpdir);
            geometry(c, alpc, 50.F, 80.F);
            spectrum(c, dir1, ddir, 15.F, speed * math::cos(towards), speed * math::sin(towards));
            EXPECT_EQ(compare(c), "") << describe(c) << " trial " << trial;
        }
    }
}

TEST(Swpsel, NarrowSectors) {
    // On a grid along the axes, sweep 1 takes the directions from 0 to 90
    // degrees: these sectors have one, two or all of their bins inside it,
    // or none.
    const float degree = pi / 180.F;
    const std::array<std::array<float, 3>, 5> sectors = {{{60.F, 120.F, 150.F},
                                                          {30.F, 60.F, 120.F},
                                                          {20.F, 45.F, 70.F},
                                                          {100.F, 135.F, 170.F},
                                                          {-60.F, 45.F, 150.F}}};
    for (const auto& sector : sectors) {
        for (int icur = 0; icur <= 1; ++icur) {
            for (int swpdir = 1; swpdir <= 4; ++swpdir) {
                Case c = make(3, 6, false, icur, swpdir);
                geometry(c, 0.F, 100.F, 100.F);
                c.cax.clear();
                c.cay.clear();
                for (int is = 1; is <= c.msc; ++is) {
                    const float cg = 10.F / static_cast<float>(is);
                    for (const float dir : sector) {
                        c.cax.push_back(cg * math::cos(dir * degree));
                        c.cay.push_back(cg * math::sin(dir * degree));
                    }
                }
                EXPECT_EQ(compare(c), "") << describe(c);
            }
        }
    }
}

TEST(Swpsel, RandomVelocities) {
    // Velocities of random sign split each frequency into several sectors,
    // which wrap around a full circle; the union of the sectors can then be
    // wider than the circle.
    std::mt19937 rng(5);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> velocity(-1.F, 1.F);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> directions(1, 12);
    for (int trial = 0; trial < 300; ++trial) {
        Case c = make(directions(rng), 1 + (trial % 7), trial % 3 != 0, (trial / 3) % 2,
                      1 + (trial % 4));
        geometry(c, (2.F * pi) * unit(rng), 30.F, 30.F);
        const float positive = 0.2F + (0.6F * unit(rng));
        for (int i = 0; i < c.mdc * c.msc; ++i) {
            c.cax.push_back(velocity(rng) + (unit(rng) < positive ? 1.F : -1.F));
            c.cay.push_back(velocity(rng) + (unit(rng) < positive ? 1.F : -1.F));
        }
        EXPECT_EQ(compare(c), "") << describe(c) << " trial " << trial;
    }
}

TEST(Swpsel, ZeroVelocities) {
    // Velocities of +0 and -0 make CAXMID and CAYMID zero, which counts as
    // propagating into the sweep.
    for (int icur = 0; icur <= 1; ++icur) {
        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            Case c = make(8, 3, true, icur, swpdir);
            geometry(c, 0.F, 100.F, 100.F);
            for (int i = 0; i < c.mdc * c.msc; ++i) {
                c.cax.push_back(i % 2 == 0 ? 0.F : -0.F);
                c.cay.push_back(i % 3 == 0 ? -0.F : (i % 3 == 1 ? 0.F : -1.F));
            }
            EXPECT_EQ(compare(c), "") << describe(c);
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
