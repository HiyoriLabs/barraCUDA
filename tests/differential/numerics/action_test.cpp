// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ACTION against the reference, with each scheme in geographical space
// (BSBT, SORDUP and S&L), each in frequency space (implicit, explicit or
// none) under every combination of a time-dependent depth, a current and
// frequency shifting, and each in direction space (no refraction, the
// upwind-central scheme, the flux limiter or none). Every matrix, LEAKC1,
// TRAC0, TRAC1 and ANYBLK start from garbage, which ACTION clears or adds
// to. The Courant number of S&L stays well below 10, the limit of its
// warning, and the frequency-space CFL numbers spread about CFLMAX, so
// STRSSB blocks some bins and leaves others open.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/action.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void action_(const int* idcmin, const int* idcmax, const float* spcsig, const float* ac2,
                        const float* cax, const float* cay, const float* cas, const float* cad,
                        float* imatla, float* imatda, float* imatua, float* imatra, float* imat5l,
                        float* imat6u, const int* iscmin, const int* iscmax, const int* iddlow,
                        const int* iddtop, const int* isstop, int* anyblk, const int* anybin,
                        float* leakc1, const float* ac1, const int* dyndep, const float* rdx,
                        const float* rdy, const int* swpdir, const int* ix, const int* iy,
                        const int* ksx, const int* ksy, const float* xcgrid, const float* ycgrid,
                        const int* iter, const int* kgrpnt, const float* obredf, const float* cax1,
                        const float* cay1, const float* spcdir, const float* cgo, float* trac0,
                        float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatla, imatda, imatua, imatra, imat5l, imat6u, leakc1, trac0, trac1;
};

TEST(Action, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.mdc = 36;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 16;
    c3.mxc = 3;
    c3.myc = 2;
    c3.ddir = 6.2831855F / 36.F;
    c3.fulcir = true;
    // The old action density from AC1, and obstacles, for BSBT and S&L.
    c3.itermx = 2;
    c3.numobs = 2;
    c3.pnums(6) = 0.5F;
    c3.pnums(7) = 0.5F;
    c3.pnums(19) = 1.F;
    c4.wavage = 345600.F;
    m.timecomm.dt = 100.;
    m.swcomm2.rdtim = 1. / m.timecomm.dt;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    // The inverse of a spacing between 1 and 10 km.
    const auto inverse_spacing = [&] { return uniform(1.E-4F, 1.E-3F); };
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    const auto velocities = bins * micmax;
    const auto densities = bins * static_cast<std::size_t>(c3.mcgrd);
    const auto points = static_cast<std::size_t>(c3.mxc) * static_cast<std::size_t>(c3.myc);
    // Frequencies from 0.04 Hz, 10% apart.
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    for (std::size_t is = 0; is < spcsig.size(); ++is) {
        spcsig[is] = 6.2831855F * 0.04F * std::pow(1.1F, static_cast<float>(is));
    }
    // The direction, its cosine and sine, and their products.
    std::vector<float> spcdir(static_cast<std::size_t>(mdc) * 6);
    for (std::size_t id = 0; id < static_cast<std::size_t>(mdc); ++id) {
        const float theta = static_cast<float>(id) * c3.ddir;
        const float cs = std::cos(theta);
        const float sn = std::sin(theta);
        const std::array<float, 6> values{theta, cs, sn, cs * cs, sn * cs, sn * sn};
        for (std::size_t j = 0; j < 6; ++j) {
            spcdir[id + (j * static_cast<std::size_t>(mdc))] = values.at(j);
        }
    }
    std::vector<float> cax(velocities), cay(velocities), cas(velocities), cad(velocities);
    std::vector<float> cax1(velocities), cay1(velocities);
    std::vector<float> ac2(densities), ac1(densities);
    std::vector<float> cgo(static_cast<std::size_t>(msc) * micmax);
    std::vector<float> rdx(micmax), rdy(micmax), obredf(bins * 2);
    constexpr std::size_t max_bins = std::size_t{36} * 12;
    std::array<bool, max_bins> anybin{};
    std::array<bool, max_bins> anyblk{};
    std::vector<int> anybin_ref(bins), anyblk_ref(bins);
    std::vector<int> idcmin(static_cast<std::size_t>(msc)), idcmax(static_cast<std::size_t>(msc));
    std::vector<int> iscmin(static_cast<std::size_t>(mdc)), iscmax(static_cast<std::size_t>(mdc));
    // Not used.
    const std::vector<float> xcgrid(points, 1.F), ycgrid(points, 2.F);
    const std::vector<int> kgrpnt(points, 1);
    const int swpdir = 2;
    const int ix = 2;
    const int iy = 1;
    const int ksx = -1;
    const int ksy = 1;
    const int iter = 1;
    // Bins that STRSSB blocks, and those it leaves open.
    int blocked = 0;
    int open = 0;

    for (const int propsl : {1, 2, 3}) {
        c4.propsl = propsl;
        // SORDUP is for stationary runs only.
        c3.nstatc = propsl == 2 ? 0 : 1;
        for (int shift = 0; shift < 8; ++shift) {
            const bool dyndep = (shift & 1) != 0;
            const int dyndep_ref = dyndep ? 1 : 0;
            c3.icur = (shift >> 1) & 1;
            c3.itfre = (shift >> 2) & 1;
            // The velocities and the action densities, shared by the runs below.
            for (std::size_t i = 0; i < velocities; ++i) {
                cax[i] = uniform(-15.F, 15.F);
                cay[i] = uniform(-15.F, 15.F);
                cax1[i] = uniform(-15.F, 15.F);
                cay1[i] = uniform(-15.F, 15.F);
                // CFL numbers in frequency space about 1.
                cas[i] = uniform(-1.5E-3F, 1.5E-3F);
                cad[i] = uniform(-0.1F, 0.1F);
            }
            for (std::size_t i = 0; i < densities; ++i) {
                ac2[i] = fraction();
                ac1[i] = fraction();
            }
            for (const float pnums8 : {1.F, 2.F, 0.F}) {
                c3.pnums(8) = pnums8;
                for (int refraction = 0; refraction < 4; ++refraction) {
                    c3.irefr = refraction == 0 ? 0 : 1;
                    c4.propfl = refraction == 0 ? 0 : refraction - 1;

                    for (int ic = 1; ic <= micmax; ++ic) {
                        c3.kcgrd(ic) = point(rng);
                        c3.coslat(ic) = uniform(0.2F, 1.F);
                    }
                    // Group velocities up to 20 m/s.
                    for (float& c : cgo) {
                        c = uniform(1.F, 20.F);
                    }
                    for (std::size_t ic = 0; ic < micmax; ++ic) {
                        rdx[ic] = inverse_spacing();
                        rdy[ic] = inverse_spacing();
                    }
                    for (float& f : obredf) {
                        f = fraction();
                    }
                    for (std::size_t i = 0; i < bins; ++i) {
                        anybin.at(i) = unit(rng) < 0.7F;
                        anybin_ref[i] = anybin.at(i) ? 1 : 0;
                        anyblk.at(i) = unit(rng) < 0.5F;
                        anyblk_ref[i] = anyblk.at(i) ? 1 : 0;
                    }
                    // Directions that may wrap around the circle or be empty.
                    for (std::size_t is = 0; is < idcmin.size(); ++is) {
                        idcmin[is] =
                            static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                        idcmax[is] = idcmin[is] - 1 +
                                     static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                    }
                    // No frequencies, or from ISCMIN to ISCMAX, which may be
                    // empty.
                    for (std::size_t id = 0; id < iscmin.size(); ++id) {
                        const int lo = static_cast<int>(rng() % static_cast<unsigned>(msc + 1));
                        iscmin[id] = lo;
                        iscmax[id] =
                            lo == 0
                                ? 0
                                : lo - 1 +
                                      static_cast<int>(rng() % static_cast<unsigned>(msc - lo + 2));
                    }
                    const int iddlow =
                        static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                    const int iddtop =
                        iddlow - 1 + static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                    const int isstop = 1 + static_cast<int>(rng() % static_cast<unsigned>(msc));
                    const auto garbage = [&](std::size_t size) {
                        std::vector<float> a(size);
                        for (float& x : a) {
                            x = uniform(-1.F, 1.F);
                        }
                        return a;
                    };
                    const auto tracs = bins * static_cast<std::size_t>(mtrnp);
                    Matrices port{garbage(bins), garbage(bins),  garbage(bins),
                                  garbage(bins), garbage(bins),  garbage(bins),
                                  garbage(bins), garbage(tracs), garbage(tracs)};
                    Matrices ref = port;

                    differential::store(m);
                    action(m, io, idcmin.data(), idcmax.data(), spcsig.data(), ac2.data(),
                           cax.data(), cay.data(), cas.data(), cad.data(), port.imatla.data(),
                           port.imatda.data(), port.imatua.data(), port.imatra.data(),
                           port.imat5l.data(), port.imat6u.data(), iscmin.data(), iscmax.data(),
                           iddlow, iddtop, isstop, anyblk.data(), anybin.data(), port.leakc1.data(),
                           ac1.data(), dyndep, rdx.data(), rdy.data(), swpdir, ix, iy, ksx, ksy,
                           xcgrid.data(), ycgrid.data(), iter, kgrpnt.data(), obredf.data(),
                           cax1.data(), cay1.data(), spcdir.data(), cgo.data(), port.trac0.data(),
                           port.trac1.data());
                    action_(idcmin.data(), idcmax.data(), spcsig.data(), ac2.data(), cax.data(),
                            cay.data(), cas.data(), cad.data(), ref.imatla.data(),
                            ref.imatda.data(), ref.imatua.data(), ref.imatra.data(),
                            ref.imat5l.data(), ref.imat6u.data(), iscmin.data(), iscmax.data(),
                            &iddlow, &iddtop, &isstop, anyblk_ref.data(), anybin_ref.data(),
                            ref.leakc1.data(), ac1.data(), &dyndep_ref, rdx.data(), rdy.data(),
                            &swpdir, &ix, &iy, &ksx, &ksy, xcgrid.data(), ycgrid.data(), &iter,
                            kgrpnt.data(), obredf.data(), cax1.data(), cay1.data(), spcdir.data(),
                            cgo.data(), ref.trac0.data(), ref.trac1.data());

                    std::vector<int> anyblk_port(bins);
                    for (std::size_t i = 0; i < bins; ++i) {
                        anyblk_port[i] = anyblk.at(i) ? 1 : 0;
                    }
                    if (pnums8 == 2.F && (dyndep || c3.icur == 1) && c3.itfre != 0) {
                        for (int is = 1; is <= isstop; ++is) {
                            const auto i = static_cast<std::size_t>(is - 1);
                            for (int iddum = idcmin[i]; iddum <= idcmax[i]; ++iddum) {
                                const auto id = static_cast<std::size_t>((iddum - 1 + mdc) % mdc);
                                if (anyblk_ref[id + (static_cast<std::size_t>(mdc) * i)] != 0) {
                                    ++blocked;
                                } else {
                                    ++open;
                                }
                            }
                        }
                    }
                    const auto label = ::testing::Message()
                                       << "PROPSL " << propsl << ", DYNDEP " << dyndep << ", ICUR "
                                       << c3.icur << ", ITFRE " << c3.itfre << ", PNUMS(8) "
                                       << pnums8 << ", IREFR " << c3.irefr << ", PROPFL "
                                       << c4.propfl;
                    EXPECT_EQ(differential::mismatches<float>(port.imatla, ref.imatla), "")
                        << "IMATLA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                        << "IMATDA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatua, ref.imatua), "")
                        << "IMATUA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                        << "IMATRA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imat5l, ref.imat5l), "")
                        << "IMAT5L, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imat6u, ref.imat6u), "")
                        << "IMAT6U, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.leakc1, ref.leakc1), "")
                        << "LEAKC1, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                        << "TRAC0, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
                        << "TRAC1, " << label;
                    EXPECT_EQ(differential::mismatches<int>(anyblk_port, anyblk_ref), "")
                        << "ANYBLK, " << label;
                    // No warning on either side.
                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << label;
                    EXPECT_EQ(m.ocpcomm4.leverr, 0) << label;
                }
            }
        }
    }
    EXPECT_GT(blocked, 1000);
    EXPECT_GT(open, 800);
}

}  // namespace
}  // namespace barracuda::swan
