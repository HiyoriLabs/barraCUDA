// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROSD against the reference: every combination of the current (ICUR,
// IQCM), diffraction, a changing depth (NSTATC, DYNDEP), the Ctheta method
// (PNUMS(32)), ITFRE and IREFR; then every combination of the three
// limiters, with each way the Csigma limiter picks its frequency step
// (LSRFB, NTF, SFLOG). Each case gets a wet stencil and a sweep whose
// directions may wrap around the circle. Stencils next to dummy or dry
// points come last.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <tuple>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/sprosd.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void sprosd_(const float* spcsig, const float* kwave, float* cas, float* cad,
                        const float* cgo, const float* dep2, const float* dep1, const float* ecos,
                        const float* esin, const float* ux2, const float* uy2, const float* coscos,
                        const float* sinsin, const float* sincos, const float* rdx,
                        const float* rdy, const float* cax, const float* cay, const float* xcgrid,
                        const float* ycgrid, const int* iddlow, const int* iddtop);

namespace barracuda::swan {
namespace {

TEST(Sprosd, MatchesReference) {
    model::Modules m{};
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mxc = 6;
    c3.myc = 5;
    c3.mcgrd = 30;
    c3.depmin = 0.05F;
    c3.pi = 3.1415927F;
    c3.pi2 = 6.2831855F;
    c3.ddir = c3.pi2 / static_cast<float>(c3.mdc);
    c3.frintf = 0.1F;
    c3.pnums(26) = 0.06F;
    c3.pnums(27) = 1.5F;
    c3.ixcgrd(1) = 3;
    c3.iycgrd(1) = 2;
    c2.rdtim = 1.0 / 600.0;
    m.swaniem.dfiem = 0.01F;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    const auto log_uniform = [&](float lo, float hi) { return math::pow(10.F, uniform(lo, hi)); };
    // Grid points 2 and 3 are dry, 4 onwards wet.
    std::uniform_int_distribution<int> wet_point(4, c3.mcgrd);
    std::uniform_int_distribution<int> first_direction(-9, c3.mdc);
    std::uniform_int_distribution<int> span(0, 20);

    constexpr int micmax = model::Swcomm3::micmax;
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.2F * math::pow(1.1F, static_cast<float>(is));
    }
    std::vector<float> ecos(mdc), esin(mdc), coscos(mdc), sinsin(mdc), sincos(mdc);
    for (std::size_t id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * c3.ddir;
        ecos[id] = math::cos(theta);
        esin[id] = math::sin(theta);
        coscos[id] = ecos[id] * ecos[id];
        sinsin[id] = esin[id] * esin[id];
        sincos[id] = esin[id] * ecos[id];
    }
    std::vector<float> dep1(mcgrd), dep2(mcgrd), ux2(mcgrd), uy2(mcgrd);
    m.m_diffr.difparam.allocate({c3.mcgrd});
    m.m_diffr.difpardx.allocate({c3.mcgrd});
    m.m_diffr.difpardy.allocate({c3.mcgrd});
    for (std::size_t i = 0; i < mcgrd; ++i) {
        dep1[i] = log_uniform(-1.F, 2.3F);
        dep2[i] = dep1[i] + uniform(-0.5F, 0.5F);
        ux2[i] = uniform(-2.F, 2.F);
        uy2[i] = uniform(-2.F, 2.F);
        const int ip = static_cast<int>(i) + 1;
        m.m_diffr.difparam(ip) = uniform(0.3F, 1.5F);
        m.m_diffr.difpardx(ip) = uniform(-0.01F, 0.01F);
        m.m_diffr.difpardy(ip) = uniform(-0.01F, 0.01F);
    }
    dep1[1] = c3.depmin;
    dep1[2] = -1.F;
    std::vector<float> xcgrid(static_cast<std::size_t>(c3.mxc * c3.myc));
    std::vector<float> ycgrid(xcgrid.size());
    for (std::size_t i = 0; i < xcgrid.size(); ++i) {
        xcgrid[i] = uniform(0.F, 5000.F);
        ycgrid[i] = uniform(0.F, 5000.F);
    }

    const auto stencil_size = msc * static_cast<std::size_t>(micmax);
    const auto size = mdc * stencil_size;
    std::vector<float> kwave(stencil_size), cgo(stencil_size), rdx(micmax), rdy(micmax);
    for (std::size_t i = 0; i < stencil_size; ++i) {
        kwave[i] = log_uniform(-2.F, -0.3F);
        cgo[i] = uniform(0.5F, 20.F);
    }
    // The last point puts the lowest frequency just past the cap on kd.
    dep2[mcgrd - 1] = 30.5F / kwave[0];
    dep1[mcgrd - 1] = dep2[mcgrd - 1];
    std::vector<float> cax(size), cay(size);
    for (std::size_t i = 0; i < size; ++i) {
        cax[i] = uniform(-15.F, 15.F);
        cay[i] = uniform(-15.F, 15.F);
    }
    // The grid points of the stencil and their spacing; the depths and
    // currents at the points vary with them.
    const auto draw_stencil = [&](bool wet) {
        for (int ic = 1; ic <= micmax; ++ic) {
            c3.kcgrd(ic) = wet_point(rng);
        }
        if (!wet) {
            // A dummy point, or a point dry at DEPMIN or below it.
            const int point = static_cast<int>(rng() % 3) + 1;
            c3.kcgrd(static_cast<int>(rng() % 5) + 1) = point;
        }
        for (std::size_t ic = 0; ic < static_cast<std::size_t>(micmax); ++ic) {
            const float sx = unit(rng) < 0.5F ? -1.F : 1.F;
            const float sy = unit(rng) < 0.5F ? -1.F : 1.F;
            rdx[ic] = sx * uniform(0.002F, 0.02F);
            rdy[ic] = sy * uniform(0.002F, 0.02F);
        }
    };
    const auto run = [&](int iddlow, int iddtop, const char* label) {
        differential::store(m);
        std::vector<float> cas(size, 7.F), cad(size, 7.F);
        std::vector<float> cas_ref = cas, cad_ref = cad;
        sprosd(m, io, spcsig.data(), kwave.data(), cas.data(), cad.data(), cgo.data(), dep2.data(),
               dep1.data(), ecos.data(), esin.data(), ux2.data(), uy2.data(), coscos.data(),
               sinsin.data(), sincos.data(), rdx.data(), rdy.data(), cax.data(), cay.data(),
               xcgrid.data(), ycgrid.data(), iddlow, iddtop);
        sprosd_(spcsig.data(), kwave.data(), cas_ref.data(), cad_ref.data(), cgo.data(),
                dep2.data(), dep1.data(), ecos.data(), esin.data(), ux2.data(), uy2.data(),
                coscos.data(), sinsin.data(), sincos.data(), rdx.data(), rdy.data(), cax.data(),
                cay.data(), xcgrid.data(), ycgrid.data(), &iddlow, &iddtop);
        EXPECT_EQ(differential::mismatches<float>(cas, cas_ref), "") << "CAS, " << label;
        EXPECT_EQ(differential::mismatches<float>(cad, cad_ref), "") << "CAD, " << label;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << label;
        return std::vector<std::vector<float>>{cas, cad};
    };

    // Whether a limiter changed anything: the same call with it off.
    const auto changed_by = [&](int pnum, int iddlow, int iddtop,
                                const std::vector<std::vector<float>>& with) {
        c3.pnums(pnum) = 0.F;
        std::vector<float> cas(size, 7.F), cad(size, 7.F);
        sprosd(m, io, spcsig.data(), kwave.data(), cas.data(), cad.data(), cgo.data(), dep2.data(),
               dep1.data(), ecos.data(), esin.data(), ux2.data(), uy2.data(), coscos.data(),
               sinsin.data(), sincos.data(), rdx.data(), rdy.data(), cax.data(), cay.data(),
               xcgrid.data(), ycgrid.data(), iddlow, iddtop);
        c3.pnums(pnum) = 1.F;
        return cas != with[0] || cad != with[1];
    };

    int capped = 0;
    int just_capped = 0;
    const auto wet_case = [&](const char* label) {
        draw_stencil(true);
        for (std::size_t is = 0; is < msc; ++is) {
            const float kd = kwave[is] * dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)];
            if (kd > 30.F) {
                ++capped;
                if (kd <= 31.F) {
                    ++just_capped;
                }
            }
        }
        const int iddlow = first_direction(rng);
        const int iddtop = iddlow + span(rng);
        const auto with = run(iddlow, iddtop, label);
        return std::tuple{iddlow, iddtop, with};
    };

    // Every combination of the switches before the limiters.
    for (int mask = 0; mask < (1 << 8); ++mask) {
        const auto bit = [mask](int b) { return ((mask >> b) & 1) != 0; };
        c3.icur = bit(0) ? 1 : 0;
        c3.iqcm = bit(1) ? 1 : 0;
        c3.idiffr = bit(2) ? 1 : 0;
        c3.nstatc = bit(3) ? 1 : 0;
        c2.dyndep = bit(4);
        c3.pnums(32) = bit(5) ? 1.F : 0.F;
        c3.itfre = bit(6) ? 1 : 0;
        c3.irefr = bit(7) ? 1 : 0;
        wet_case("switches");
    }

    // Every combination of the limiters, eight times, on a current that
    // shifts frequencies, with the other switches drawn at random.
    c3.icur = 1;
    c3.iqcm = 0;
    c3.itfre = 1;
    c3.irefr = 1;
    int limited_cas = 0;
    int limited_cas_by_dfiem = 0;
    int limited_cad = 0;
    for (int config = 0; config < 8 * (1 << 5); ++config) {
        const auto bit = [config](int b) { return ((config >> b) & 1) != 0; };
        c3.pnums(29) = bit(0) ? 1.F : 0.F;
        // A NaN power of the Ctheta limit in some configurations, which
        // MIN(1.,(SPCSIG(IS)/FRLIM)**PP) drops.
        c3.pnums(27) = config % 16 == 1 ? differential::kNaN : 1.5F;
        c3.pnums(33) = bit(1) ? 1.F : 0.F;
        c3.pnums(35) = bit(2) ? 1.F : 0.F;
        // Only the last of these uses DFIEM for the frequency step.
        const int surf_beat = (config >> 3) & 3;
        c3.lsrfb = surf_beat != 0;
        m.swaniem.ntf = surf_beat == 1 ? -9 : 5;
        m.swaniem.sflog = surf_beat == 2;
        c3.pnums(34) = log_uniform(-3.F, 1.F);
        c3.pnums(36) = log_uniform(-3.F, 1.F);
        c3.idiffr = static_cast<int>(rng() % 2);
        c3.nstatc = static_cast<int>(rng() % 2);
        c2.dyndep = rng() % 2 == 0;
        c3.pnums(32) = static_cast<float>(rng() % 2);
        const auto [iddlow, iddtop, with] = wet_case("limiters");
        if (bit(1) && !bit(2) && changed_by(33, iddlow, iddtop, with)) {
            ++limited_cas;
            if (surf_beat == 3) {
                ++limited_cas_by_dfiem;
            }
        }
        if (bit(2) && !bit(1) && changed_by(35, iddlow, iddtop, with)) {
            ++limited_cad;
        }
    }
    EXPECT_GT(capped, 0) << "no kd above 30";
    EXPECT_GT(just_capped, 0) << "no kd just above 30";
    EXPECT_GT(limited_cas, 0) << "the Csigma limiter never acted";
    EXPECT_GT(limited_cas_by_dfiem, 0) << "the Csigma limiter never acted with DFIEM";
    EXPECT_GT(limited_cad, 0) << "the Ctheta limiter never acted";

    for (int stencil = 0; stencil < 30; ++stencil) {
        draw_stencil(false);
        const int iddlow = first_direction(rng);
        run(iddlow, iddlow + span(rng), "dry stencil");
    }
}

}  // namespace
}  // namespace barracuda::swan
