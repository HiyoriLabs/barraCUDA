// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// QCSOURCE against the reference: the QC source terms at a point of a
// regular grid (or, without QC surf breaking, at the centre of an
// unstructured mesh), with QC surf breaking (IGEN 4, with or without ISURF)
// in the first iteration and later ones, and QC scattering by depth (IQCM 1),
// by current only (IQCM 2), with or without ICUR, or none; in each sweep, at
// points that the sweep computes the QC terms of and points it does not; with
// each PROPSL, and the test output of ITEST 51.

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/qc_point.hpp"
#include "physics/qcm_test.hpp"
#include "physics/qcsource.hpp"
#include "physics/spectral_inputs.hpp"
#include "service/cfft2.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 55;
constexpr int kMicmax = model::Swcomm3::micmax;

// The arrays QCSOURCE sets or adds to.
struct Outputs {
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> sigft;
    std::vector<float> cgft;
    std::vector<std::complex<float>> uxft;
    std::vector<std::complex<float>> uyft;
    std::vector<float> memqcm;
    std::vector<float> memqcb;
    std::vector<float> plqcs;
    std::vector<float> plwbrk;
    std::vector<float> dissc0;
    std::vector<float> dissc1;
    std::vector<float> genc0;
    std::vector<float> genc1;
    std::vector<float> redc0;
    std::vector<float> redc1;
    std::vector<std::complex<double>> cft;
    std::vector<double> rft;
    std::vector<double> sft;
    std::vector<double> wft;
    std::vector<double> wsave;
    std::vector<std::complex<double>> cfd;
    std::vector<double> wfd;
    std::vector<double> wsavd;
};

std::string mismatches(const Outputs& port, const Outputs& reference) {
    std::string text;
    const auto add = [&text](const char* name, const std::string& found) {
        if (!found.empty()) {
            text += std::string(name) + ": " + found + "\n";
        }
    };
    add("IMATRA", differential::mismatches<float>(port.imatra, reference.imatra));
    add("IMATDA", differential::mismatches<float>(port.imatda, reference.imatda));
    add("SIGFT", differential::mismatches<float>(port.sigft, reference.sigft));
    add("CGFT", differential::mismatches<float>(port.cgft, reference.cgft));
    add("UXFT",
        differential::mismatches<float>(test::parts(port.uxft), test::parts(reference.uxft)));
    add("UYFT",
        differential::mismatches<float>(test::parts(port.uyft), test::parts(reference.uyft)));
    add("MEMQCM", differential::mismatches<float>(port.memqcm, reference.memqcm));
    add("MEMQCB", differential::mismatches<float>(port.memqcb, reference.memqcb));
    add("PLQCS", differential::mismatches<float>(port.plqcs, reference.plqcs));
    add("PLWBRK", differential::mismatches<float>(port.plwbrk, reference.plwbrk));
    add("DISSC0", differential::mismatches<float>(port.dissc0, reference.dissc0));
    add("DISSC1", differential::mismatches<float>(port.dissc1, reference.dissc1));
    add("GENC0", differential::mismatches<float>(port.genc0, reference.genc0));
    add("GENC1", differential::mismatches<float>(port.genc1, reference.genc1));
    add("REDC0", differential::mismatches<float>(port.redc0, reference.redc0));
    add("REDC1", differential::mismatches<float>(port.redc1, reference.redc1));
    add("CFT", differential::mismatches<double>(test::parts(port.cft), test::parts(reference.cft)));
    add("RFT", differential::mismatches<double>(port.rft, reference.rft));
    add("SFT", differential::mismatches<double>(port.sft, reference.sft));
    add("WFT", differential::mismatches<double>(port.wft, reference.wft));
    add("CFD", differential::mismatches<double>(test::parts(port.cfd), test::parts(reference.cfd)));
    add("WFD", differential::mismatches<double>(port.wfd, reference.wfd));
    return text;
}

// Neighbour (ix + dx, iy + dy) of a point in KGRPGL, or 1 outside the grid.
int neighbour(const model::Modules& m, int ix, int iy, int dx, int dy) {
    const int jx = ix + dx;
    const int jy = iy + dy;
    if (jx < 1 || jx > m.m_parall.mxcgl || jy < 1 || jy > m.m_parall.mycgl) {
        return 1;
    }
    return m.m_parall.kgrpgl(jx, jy);
}

TEST(Qcsource, MatchesReference) {
    std::mt19937 rng(4181);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    differential::PrintUnit print(kPrintUnit, "qcsource_test", "print");
    fortran::Io& io = print.io();
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> points(7, 11);
    // Points (ix, iy) of the 8 by 7 grid: the first column and row, the
    // corner (MXC, 1), and inner points.
    const std::vector<std::pair<int, int>> locations{{1, 4}, {4, 1}, {8, 1},
                                                     {5, 4}, {1, 1}, {8, 7}};
    int computed = 0;
    int skipped = 0;
    int surf = 0;
    for (int sample = 0; sample < 48; ++sample) {
        model::Modules m{};
        const bool sector = sample % 5 == 4;
        const test::SpectralGrid grid = sector
                                            ? test::sector_grid(m, 12, 10, -50.F, 50.F, 0.05F, 0.5F)
                                            : test::spectral_grid(m, 16, 10, 0.05F, 0.5F);
        auto& c2 = m.swcomm2;
        auto& c3 = m.swcomm3;
        auto& c4 = m.swcomm4;
        auto& g = m.m_genarr;
        auto& q = m.swanqcm;
        auto& par = m.m_parall;
        c3.depmin = 0.05F;
        g.spcsig.allocate({grid.msc});
        for (int is = 1; is <= grid.msc; ++is) {
            g.spcsig(is) = grid.sigma(is);
        }
        m.ocpcomm4.printf = kPrintUnit;
        m.ocpcomm4.prtest = kPrintUnit;
        m.ocpcomm4.itest = sample % 3 == 0 ? 51 : 0;

        c3.igen = sample % 2 == 0 ? 4 : 3;
        c3.isurf = (sample / 2) % 2 == 0 ? 1 : 0;
        c3.iqcm = std::vector<int>{1, 2, 1, 0}[static_cast<std::size_t>((sample / 4) % 4)];
        c3.icur = (sample / 3) % 2;
        const int iter = 1 + ((sample / 5) % 2);
        const int swpdir = 1 + ((sample / 7) % 4);
        c4.propsl = 1 + (sample % 3);
        const bool breaking = c3.igen == 4 && c3.isurf > 0 && iter > 1;
        const bool unstructured = !breaking && sample % 6 == 5;

        // The grid and the point.
        test::regular_grid(m, 8, 7, 25.F, 25.F, 500.F, 300.F, 0.2F * (unit(rng) - 0.5F));
        const auto [ix, iy] = locations[static_cast<std::size_t>(sample % 6)];
        c3.ixcgrd(1) = ix;
        c3.iycgrd(1) = iy;
        c3.kcgrd(1) = par.kgrpgl(ix, iy);
        c3.kcgrd(2) = neighbour(m, ix, iy, -1, 0);
        c3.kcgrd(3) = neighbour(m, ix, iy, 0, -1);
        c3.kcgrd(4) = neighbour(m, ix, iy, 0, 1);
        c3.kcgrd(5) = neighbour(m, ix, iy, 1, 0);
        if (unstructured) {
            c2.optg = 5;
            test::ring_mesh(m, 30.F, true, 0);
            c3.mcgrd = m.swangriddata.nverts;
            c3.kcgrd(1) = 1;
        }
        const int mcgrd = c3.mcgrd;
        const auto points_size = static_cast<std::size_t>(mcgrd);
        const auto kc = static_cast<std::size_t>(c3.kcgrd(1) - 1);

        std::vector<float> dep2 = test::uniform(rng, points_size, 1.F, 8.F);
        if (sample % 11 == 10) {
            dep2[kc] = 0.02F;
        }
        const std::vector<float> ux2 = test::uniform(rng, points_size, -0.5F, 0.5F);
        const std::vector<float> uy2 = test::uniform(rng, points_size, -0.5F, 0.5F);
        const std::vector<float> ac2 = test::spectra(m, grid, mcgrd, rng);
        std::vector<float> depths = test::uniform(rng, kMicmax, 1.F, 8.F);
        depths[0] = dep2[kc] > c3.depmin ? dep2[kc] : 1.F;
        const test::Dispersion waves = test::dispersion(m, io, grid, depths);

        // The wave number grid, coherent region and lag grids, as SWQCINIT
        // sets them up.
        const float kmax = waves.kwave[static_cast<std::size_t>(grid.msc - 1)];
        const int mkxc = points(rng);
        const int mkyc = points(rng);
        const float dkx = 2.F * kmax / static_cast<float>(mkxc - 1);
        const float dky = 2.F * kmax / static_cast<float>(mkyc - 1);
        test::wave_number_grid(m, mkxc, mkyc, -kmax, -kmax, dkx, dky);
        const int ncoz = 4 + (2 * (sample % 3));
        test::coherent_region(m, ncoz, c3.pi2 / std::max(dkx, dky));
        test::lag_grids(m, mkxc / 2, mkyc / 2, dkx, dky);
        q.disbk0.allocate({par.mcgrdgl});
        q.disbk1.allocate({mcgrd});
        for (int i = 2; i <= par.mcgrdgl; ++i) {
            q.disbk0(i) = -unit(rng);
        }
        for (int i = 1; i <= mcgrd; ++i) {
            q.disbk1(i) = unit(rng);
        }

        // The input grids of depth and current around the grid.
        constexpr int mxg = 14;
        constexpr int myg = 12;
        test::input_grid(m, 1, mxg, myg, 25.F, 420.F, 220.F, 0.1F);
        test::input_grid(m, 2, mxg, myg, 25.F, 430.F, 210.F, 0.F);
        test::input_grid(m, 3, mxg, myg, 25.F, 430.F, 210.F, 0.F);
        g.depth.allocate({fortran::Index{mxg} * myg});
        g.uxb.allocate({fortran::Index{mxg} * myg});
        g.uyb.allocate({fortran::Index{mxg} * myg});
        for (int i = 1; i <= mxg * myg; ++i) {
            g.depth(i) = 1.F + (0.03F * static_cast<float>((i - 1) % mxg)) + (0.5F * unit(rng));
            g.uxb(i) = 0.8F * (unit(rng) - 0.3F);
            g.uyb(i) = 0.8F * (unit(rng) - 0.5F);
        }
        c3.pnums(18) = 0.8F;
        c2.cosvc = math::cos(0.1F);
        c2.sinvc = math::sin(0.1F);

        // Surf breaking after Battjes and Janssen.
        for (int i = 1; i <= model::Swcomm3::msurf; ++i) {
            c3.psurf(i) = 0.5F;
        }
        c3.psurf(1) = 1.F;
        c3.psurf(2) = 0.73F;
        const float etot = 0.01F + (0.2F * unit(rng));
        const float hm = 0.73F * (dep2[kc] > c3.depmin ? dep2[kc] : 1.F);
        const float qb = unit(rng);
        const float smebrk = 0.6F + unit(rng);
        const float kteta = 1.F;
        const float kmespc = 0.1F + unit(rng);

        // The sweep and the test points.
        const test::Sweep sweep = test::sweep(c3.mdc, c3.msc, rng);
        const int isstop = 1 + static_cast<int>(unit(rng) * static_cast<float>(c3.msc - 1));
        c4.nptst = 2;
        c4.iptst = 1 + (sample % 2);
        c4.testfl = sample % 4 == 1;

        const auto mdc = static_cast<std::size_t>(c3.mdc);
        const auto msc = static_cast<std::size_t>(c3.msc);
        const std::size_t spectrum = mdc * msc;
        const auto region = static_cast<std::size_t>(ncoz) * static_cast<std::size_t>(ncoz);
        const auto lag = static_cast<std::size_t>(q.mxd) * static_cast<std::size_t>(q.myd);
        Outputs port;
        port.imatra = test::uniform(rng, spectrum, -1.F, 1.F);
        port.imatda = test::uniform(rng, spectrum, -1.F, 1.F);
        port.sigft = test::uniform(rng, region * msc, -1.F, 1.F);
        port.cgft = test::uniform(rng, region * msc, -1.F, 1.F);
        port.uxft.assign(region, {0.25F, -0.5F});
        port.uyft.assign(region, {-0.125F, 0.75F});
        port.memqcm = test::uniform(rng, spectrum * points_size, -1.F, 1.F);
        port.memqcb = test::uniform(rng, spectrum * points_size, -1.F, 1.F);
        port.plqcs = test::uniform(rng, spectrum * 2, -1.F, 1.F);
        port.plwbrk = test::uniform(rng, spectrum * 2, -1.F, 1.F);
        port.dissc0 = test::uniform(rng, spectrum * model::Swcomm3::mdisp, -1.F, 1.F);
        port.dissc1 = test::uniform(rng, spectrum * model::Swcomm3::mdisp, -1.F, 1.F);
        port.genc0 = test::uniform(rng, spectrum * model::Swcomm3::mgenr, -1.F, 1.F);
        port.genc1 = test::uniform(rng, spectrum * model::Swcomm3::mgenr, -1.F, 1.F);
        port.redc0 = test::uniform(rng, spectrum * model::Swcomm3::mreds, -1.F, 1.F);
        port.redc1 = test::uniform(rng, spectrum * model::Swcomm3::mreds, -1.F, 1.F);
        port.cft = test::random_complex(rng, region);
        port.rft = test::random_doubles(rng, region);
        port.sft = test::random_doubles(rng, region);
        port.wft = test::random_doubles(rng, static_cast<std::size_t>(q.lenwft));
        port.wsave.resize(static_cast<std::size_t>(q.lensav));
        int ier = 0;
        cfft2i(io, ncoz, ncoz, port.wsave.data(), q.lensav, ier);
        ASSERT_EQ(ier, 0);
        port.cfd = test::random_complex(rng, lag);
        port.wfd = test::random_doubles(rng, static_cast<std::size_t>(q.lenwfd));
        port.wsavd.resize(static_cast<std::size_t>(q.lensvd));
        cfft2i(io, q.myd, q.mxd, port.wsavd.data(), q.lensvd, ier);
        ASSERT_EQ(ier, 0);
        Outputs reference = port;
        const std::vector<float> rdx = test::uniform(rng, 2, -0.04F, 0.04F);
        const std::vector<float> rdy = test::uniform(rng, 2, -0.04F, 0.04F);
        std::vector<float> ecos(mdc);
        std::vector<float> esin(mdc);
        for (int id = 1; id <= c3.mdc; ++id) {
            ecos[static_cast<std::size_t>(id - 1)] = grid.dir(id, 2);
            esin[static_cast<std::size_t>(id - 1)] = grid.dir(id, 3);
        }

        differential::store(m);
        qcsource(m, io, port.imatra.data(), port.imatda.data(), iter, ac2.data(), dep2.data(),
                 ux2.data(), uy2.data(), swpdir, ix, iy, rdx.data(), rdy.data(), waves.kwave.data(),
                 waves.cgo.data(), port.sigft.data(), port.cgft.data(), port.uxft.data(),
                 port.uyft.data(), port.memqcm.data(), port.memqcb.data(), port.plqcs.data(),
                 port.plwbrk.data(), port.dissc0.data(), port.dissc1.data(), port.genc0.data(),
                 port.genc1.data(), port.redc0.data(), port.redc1.data(), grid.spcsig.data(),
                 grid.spcdir.data(), sweep.idcmin.data(), sweep.idcmax.data(), isstop, ecos.data(),
                 esin.data(), etot, hm, qb, smebrk, kteta, kmespc, port.cft.data(), port.rft.data(),
                 port.sft.data(), port.wft.data(), port.wsave.data(), port.cfd.data(),
                 port.wfd.data(), port.wsavd.data());
        __swanqcm_MOD_qcsource(
            reference.imatra.data(), reference.imatda.data(), &iter, ac2.data(), dep2.data(),
            ux2.data(), uy2.data(), &swpdir, &ix, &iy, rdx.data(), rdy.data(), waves.kwave.data(),
            waves.cgo.data(), reference.sigft.data(), reference.cgft.data(), reference.uxft.data(),
            reference.uyft.data(), reference.memqcm.data(), reference.memqcb.data(),
            reference.plqcs.data(), reference.plwbrk.data(), reference.dissc0.data(),
            reference.dissc1.data(), reference.genc0.data(), reference.genc1.data(),
            reference.redc0.data(), reference.redc1.data(), grid.spcsig.data(), grid.spcdir.data(),
            sweep.idcmin.data(), sweep.idcmax.data(), &isstop, ecos.data(), esin.data(), &etot, &hm,
            &qb, &smebrk, &kteta, &kmespc, reference.cft.data(), reference.rft.data(),
            reference.sft.data(), reference.wft.data(), reference.wsave.data(),
            reference.cfd.data(), reference.wfd.data(), reference.wsavd.data());

        const auto where = testing::Message()
                           << "sample " << sample << ", IGEN " << c3.igen << ", ISURF " << c3.isurf
                           << ", IQCM " << c3.iqcm << ", ICUR " << c3.icur << ", ITER " << iter
                           << ", SWPDIR " << swpdir << ", point (" << ix << "," << iy << "), OPTG "
                           << c2.optg;
        EXPECT_EQ(mismatches(port, reference), "") << where;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << where;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;

        const bool first = swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
                           (swpdir == 4 && ix == c3.mxc && iy == 1);
        if (c3.iqcm > 0) {
            ++(first ? computed : skipped);
        }
        surf += breaking && first ? 1 : 0;
    }
    EXPECT_GT(computed, 5);
    EXPECT_GT(skipped, 5);
    EXPECT_GT(surf, 2);
}

// What QCSOURCE writes at a point of QC scattering, after its work arrays
// started as fill: CFT, RFT, SFT and WFT, and SIGFT and CGFT where SWQCDFT
// writes them (IQCM 1), and UXFT and UYFT where SWQCUFT does (a current);
// SWCOMP's zeros elsewhere.
Outputs qcsource_from(const test::QcPoint& p, double fill) {
    model::Modules m = *p.m;
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const std::size_t spectrum = mdc * msc;
    const auto region = static_cast<std::size_t>(q.ncoz) * static_cast<std::size_t>(q.ncoz);
    const auto start = static_cast<float>(fill);
    const float transform = c3.iqcm == 1 ? start : 0.F;
    const std::complex<float> current = c3.icur == 1 ? std::complex<float>{start, start} : 0.F;
    Outputs o;
    o.imatra.assign(spectrum, 0.5F);
    o.imatda.assign(spectrum, 0.25F);
    o.sigft.assign(region * msc, transform);
    o.cgft.assign(region * msc, transform);
    o.uxft.assign(region, current);
    o.uyft.assign(region, current);
    o.memqcm.assign(spectrum * static_cast<std::size_t>(c3.mcgrd), 0.F);
    o.plqcs.assign(spectrum, 0.F);
    o.plwbrk.assign(spectrum, 0.F);
    o.dissc0.assign(spectrum * model::Swcomm3::mdisp, 0.F);
    o.dissc1.assign(spectrum * model::Swcomm3::mdisp, 0.F);
    o.genc0.assign(spectrum * model::Swcomm3::mgenr, 0.F);
    o.genc1.assign(spectrum * model::Swcomm3::mgenr, 0.F);
    o.redc0.assign(spectrum * model::Swcomm3::mreds, 0.F);
    o.redc1.assign(spectrum * model::Swcomm3::mreds, 0.F);
    o.cft.assign(region, {fill, fill});
    o.rft.assign(region, fill);
    o.sft.assign(region, fill);
    o.wft.assign(static_cast<std::size_t>(q.lenwft), fill);
    std::vector<double> wsave = p.wsave;
    fortran::Io io;
    qcsource(m, io, o.imatra.data(), o.imatda.data(), p.iter, p.ac2.data(), p.dep2.data(),
             p.ux2.data(), p.uy2.data(), p.swpdir, p.ix, p.iy, p.rdx.data(), p.rdy.data(),
             p.waves.kwave.data(), p.waves.cgo.data(), o.sigft.data(), o.cgft.data(), o.uxft.data(),
             o.uyft.data(), o.memqcm.data(), nullptr, o.plqcs.data(), o.plwbrk.data(),
             o.dissc0.data(), o.dissc1.data(), o.genc0.data(), o.genc1.data(), o.redc0.data(),
             o.redc1.data(), p.grid.spcsig.data(), p.grid.spcdir.data(), p.sweep.idcmin.data(),
             p.sweep.idcmax.data(), p.isstop, p.ecos.data(), p.esin.data(), p.etot, p.hm, p.qb,
             p.smebrk, p.kteta, p.kmespc, o.cft.data(), o.rft.data(), o.sft.data(), o.wft.data(),
             wsave.data(), nullptr, nullptr, nullptr);
    // The work arrays themselves may differ, where QCSOURCE didn't need them.
    o.cft.clear();
    o.rft.clear();
    o.sft.clear();
    o.wft.clear();
    return o;
}

// QCSOURCE writes each of its work arrays before it reads it, so that the
// CUDA backend can give each warp arrays of its own, holding whatever its last
// point left: started as NaNs, then as zeros, they give the same bits, by
// depth and by current, at a wet point and a dry one.
TEST(Qcsource, WritesItsWorkArraysBeforeItReadsThem) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    int cases = 0;
    for (const auto& [iqcm, current] :
         {std::pair{1, false}, std::pair{1, true}, std::pair{2, true}}) {
        for (const bool dry : {false, true}) {
            fortran::Io io;
            const test::QcPoint p =
                test::qc_point(io, {.iqcm = iqcm,
                                    .current = current,
                                    .propsl = 1 + (cases % 2),
                                    .dry = dry,
                                    .varwlv = !current,
                                    .seed = static_cast<std::uint32_t>(4201 + cases)});
            const Outputs from_nans = qcsource_from(p, nan);
            const Outputs from_zeros = qcsource_from(p, 0.);
            EXPECT_EQ(mismatches(from_nans, from_zeros), "")
                << "IQCM " << iqcm << ", current " << current << ", dry " << dry;
            // The scattering is there to compare.
            EXPECT_EQ(std::any_of(from_zeros.memqcm.begin(), from_zeros.memqcm.end(),
                                  [](float x) { return x != 0.F; }),
                      !dry);
            ++cases;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
