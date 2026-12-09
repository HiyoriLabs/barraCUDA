// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWTABP against the reference: every table type, with its heading when the
// unit is the print file and without it otherwise, scalar quantities,
// vectors of two components and the spectral densities that head two
// columns but fill one, the time, both kinds of coordinates, the
// time-dependent heading, and only this node's points in a parallel run,
// written to fort.<nref>.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "output/swtabp.hpp"
#include "quantity_names.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

#ifdef BARRACUDA_NETCDF
// SWAN built with -netcdf passes SWTABP the request's times too.
extern "C" void swtabp_(const char* rtype, int* oqi, const double* oqr, const int* ivtyp,
                        const char* psname, const int* mip, const int* voqr, const float* voq,
                        const int* ionod, std::size_t rtype_len, std::size_t psname_len);
#else
extern "C" void swtabp_(const char* rtype, int* oqi, const int* ivtyp, const char* psname,
                        const int* mip, const int* voqr, const float* voq, const int* ionod,
                        std::size_t rtype_len, std::size_t psname_len);
#endif

namespace barracuda::swan {
namespace {

// The reference's SWTABP, with the times of a request that has none.
void reference_swtabp(const std::string& rtype, int* oqi, const int* ivtyp,
                      const std::string& psname, int mip, const int* voqr, const float* voq,
                      const int* ionod) {
#ifdef BARRACUDA_NETCDF
    const std::array<double, 2> oqr{-1., -1.};
    swtabp_(rtype.data(), oqi, oqr.data(), ivtyp, psname.data(), &mip, voqr, voq, ionod,
            rtype.size(), psname.size());
#else
    swtabp_(rtype.data(), oqi, ivtyp, psname.data(), &mip, voqr, voq, ionod, rtype.size(),
            psname.size());
#endif
}

struct Case {
    const char* rtype;
    std::vector<int> ivtyp;
    int mip;
    bool heading;  // whether the unit is the print file
    int nstatm;
    int kspher;
    bool parll;
    bool trace;
    const char* flt_table;
    int fld_table;
};

TEST(Swtabp, MatchesReference) {
    std::mt19937 rng(1172);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<int> scalars = {10, 11, 13, 4, 41, 83};
    const std::vector<Case> cases = {
        {"TABP", scalars, 7, true, 0, 0, false, true, "(E11.4)", 12},
        {"TABP", {40, 10, 5, 26, 21, 13}, 5, true, 1, 0, false, false, "(E11.4)", 12},
        {"TABI", {10, 19, 40, 20, 29}, 6, true, 1, 0, false, false, "(E11.4)", 12},
        {"TABI", scalars, 4, false, 0, 0, false, false, "(E11.4)", 12},
        {"TABP", {10, 5, 13}, 9, false, 0, 0, true, false, "(E11.4)", 12},
        {"TABD", {10, 5, 40, 11}, 6, true, 1, 0, false, false, "(E11.4)", 12},
        {"TABD", {10, 26, 13}, 5, false, 0, 0, false, false, "(F9.3)", 10},
        {"TABD", {4, 20}, 4, false, 0, 0, false, false, "(1PE15.7)", 16},
        {"TABS", {10, 11, 13, 5}, 6, true, 1, 0, false, true, "(E11.4)", 12},
        {"TABS", {10, 26, 21, 40}, 5, true, 0, 1, false, false, "(E11.4)", 12},
        {"TABS", {10, 13}, 4, false, 1, 0, false, false, "(E11.4)", 12},
        {"TABT", {1, 2, 10, 19}, 5, true, 0, 0, false, false, "(E11.4)", 12},
        {"TABT", {10, 11}, 3, false, 1, 1, true, false, "(E11.4)", 12},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        testing::set_quantity_names(m);
        m.ocpcomm2.projid = "BarraCUDA";
        m.ocpcomm2.projnr = "T7";
        m.ocpcomm2.vertxt = "41.51";
        m.ocpcomm4.itmopt = 1;
        m.swcomm1.chtime = "19990421.064500";
        m.swcomm3.nstatm = c.nstatm;
        m.swcomm4.kspher = c.kspher;
        m.outp_data.flt_table = c.flt_table;
        m.outp_data.fld_table = c.fld_table;
        m.ocpcomm4.printf = c.heading ? 31 : 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.m_parall.iammaster = true;
        m.m_parall.parll = c.parll;
        m.m_parall.inode = 2;

        // The coordinates first, then the quantities' columns, two for a
        // vector.
        std::vector<int> voqr(171, 0);
        voqr[0] = 1;
        voqr[1] = 2;
        int ncol = 2;
        for (const int ivtype : c.ivtyp) {
            if (ivtype > 2) {
                voqr[static_cast<std::size_t>(ivtype - 1)] = ncol + 1;
                ncol += m.swcomm1.ovsvty(ivtype) == 3 ? 2 : 1;
            }
        }
        std::vector<float> voq(static_cast<std::size_t>(c.mip) * static_cast<std::size_t>(ncol));
        for (int ip = 1; ip <= c.mip; ++ip) {
            const auto at = [&](int col) -> float& {
                return voq[static_cast<std::size_t>(((col - 1) * c.mip) + ip - 1)];
            };
            if (c.kspher == 0) {
                at(1) = -2500.F + (25000.F * unit(rng));
                at(2) = 1.E5F * unit(rng);
            } else {
                at(1) = -180.F + (360.F * unit(rng));
                at(2) = -90.F + (180.F * unit(rng));
            }
            for (const int ivtype : c.ivtyp) {
                if (ivtype <= 2) {
                    continue;
                }
                const int ncomp = m.swcomm1.ovsvty(ivtype) == 3 ? 2 : 1;
                for (int k = 0; k < ncomp; ++k) {
                    float& value = at(voqr[static_cast<std::size_t>(ivtype - 1)] + k);
                    if (unit(rng) < 0.2F) {
                        value = m.swcomm1.ovexcv(ivtype);
                    } else {
                        const float low = m.swcomm1.ovlexp(ivtype);
                        const float high = m.swcomm1.ovhexp(ivtype);
                        value = low + ((high - low) * unit(rng));
                    }
                }
            }
        }
        std::vector<int> ionod(static_cast<std::size_t>(c.mip));
        for (int& node : ionod) {
            node = unit(rng) < 0.5F ? 1 : 2;
        }

        std::vector<int> oqi = {31, 7, static_cast<int>(c.ivtyp.size()), 0};
        std::vector<int> oqi_ref = oqi;
        const std::string rtype = c.rtype;
        const std::string psname = "BUOYS   ";  // CHARACTER*8
        const int mip = c.mip;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                reference_swtabp(rtype, oqi_ref.data(), c.ivtyp.data(), psname, mip, voqr.data(),
                                 voq.data(), ionod.data());
                differential::load(after);
            },
            [&](fortran::Io& io) {
                swtabp(m, io, rtype, oqi.data(), c.ivtyp.data(), psname, mip, voqr.data(),
                       voq.data(), ionod.data());
            },
            [&] {
                std::string text = testing::joined(differential::differences(m, after));
                if (oqi != oqi_ref) {
                    text += "OQI differs\n";
                }
                return text;
            });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_TRUE(written.files.contains("fort.31")) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
