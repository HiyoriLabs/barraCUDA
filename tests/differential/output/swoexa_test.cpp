// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXA against the reference: every output quantity it computes
// (integrals over [0,inf], and through SwanIntgratSpc over bands of
// frequencies below, within and above the grid's; the bound infragravity
// wave height from SwanIEM's energies, with and without LSRFB; the
// partitions, through SWPART), with and without currents and QCM, with BKC 1
// and 2, at output locations over small regular grids with land, dry and
// calm points, on and off the grids' edges and at grid points, and at the
// points of an unstructured grid (LCOMPGRD); exception values for dry and
// off-grid locations, also for the partition quantities.
//
// Where the wind outruns the waves of the lowest frequency, SWPART's PTMEAN
// reads SPCSIG(0), outside the array, so the cases that ask for partitions
// have winds weak enough to keep it from that at every depth.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "output/swoexa.hpp"
#include "quantities.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swoexa_(const int* oqproc, const int* bkc, const int* mip, const float* xc,
                        const float* yc, const int* voqr, float* voq, const float* ac2,
                        float* acloc, const float* spcsig, float* wk, float* cg,
                        const float* spcdir, float* ne, float* ned, const int* kgrpnt,
                        const float* depxy, const int* cross);

namespace barracuda::swan {
namespace {

// The quantities SWOEXA computes on every grid: all but the bound
// infragravity wave height, which needs LSRFB and a regular grid, and the
// partitions, which the cases that ask for them count apart.
constexpr std::array kComputed{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 28,
                               32, 33, 42, 43, 44, 47, 48, 53, 58, 59, 71};

// The quantities integrated over [0,inf] or, when OUTPAR(outpar) is not
// zero, over the frequencies OUTPAR(outpar+15) to OUTPAR(outpar+30) (Hz).
struct Band {
    int ivtype;
    int outpar;
};
constexpr std::array<Band, 15> kBands{{{10, 6},
                                       {11, 7},
                                       {13, 8},
                                       {15, 9},
                                       {16, 10},
                                       {17, 11},
                                       {18, 12},
                                       {19, 13},
                                       {28, 14},
                                       {32, 15},
                                       {33, 16},
                                       {42, 17},
                                       {43, 18},
                                       {47, 19},
                                       {48, 20}}};

constexpr std::size_t kMaxPoints = 10;

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
    int optg;
    int mdc;
    int msc;
    float pwtail;
    float depth_excv;
};

TEST(Swoexa, MatchesReference) {
    std::mt19937 rng(3196);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    std::array<int, 172> computed{};
    int exceptions = 0;
    int empty = 0;
    int low_peak = 0;
    int high_peak = 0;
    int no_bfi = 0;
    std::array<std::array<int, 2>, 21> band{};
    std::array<int, 21> band_tail{};
    int infragravity = 0;
    int infragravity_zero = 0;
    int partitioned = 0;
    for (const auto& grid :
         {Grid{3, 3, 0, false, 1, 24, 20, 4.F, -99.F}, Grid{4, 2, 1, false, 1, 36, 31, 5.F, -99.F},
          Grid{2, 2, 0, false, 1, 12, 3, 4.F, 9999.F}, Grid{5, 1, 0, true, 1, 18, 24, 4.F, -99.F},
          Grid{7, 1, 0, false, 5, 16, 12, 4.F, -99.F}}) {
        model::Modules m{};
        testing::set_quantities(m);
        auto& c1 = m.swcomm1;
        c1.ovexcv(4) = grid.depth_excv;
        const float frlow = 0.03F + 0.02F * unit(rng);
        const float frhig = 0.6F + 0.4F * unit(rng);
        const auto g = testing::spectral_grid(m, grid.mdc, grid.msc, frlow, frhig, 0.F);
        auto& c3 = m.swcomm3;
        const bool unstructured = grid.optg == 5;
        c3.mxc = grid.mxc;
        c3.myc = grid.myc;
        c3.mcgrd = grid.mxc * grid.myc + (unstructured ? 0 : 1);
        c3.depmin = 0.05F;
        c3.grav = 9.81F;
        c3.rho = 1025.F;
        c3.oned = grid.oned;
        c3.pwtail(1) = grid.pwtail;
        m.swcomm4.kreptx = grid.kreptx;
        m.swcomm2.optg = grid.optg;
        m.outp_data.lcompgrd = unstructured;

        // On regular grids point 1 is SWAN's dummy point, of depth 0, and
        // some points are land. Spectra are JONSWAP-like, some peaking below
        // or above the grid's frequencies, a few calm; for QCM the same with
        // a small signed floor, negative at the calm points. A few points
        // are dry, some below the water (never the last one, whose wave
        // numbers KSCIP1 may leave in WK).
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
        const std::size_t first = unstructured ? 0 : 1;
        std::vector<float> ac2(nspec * mcgrd, 0.F);
        std::vector<float> ac2_qcm(nspec * mcgrd, 0.F);
        std::vector<float> depxy(mcgrd, 0.F);
        for (std::size_t ip = first; ip < mcgrd; ++ip) {
            const bool calm = unit(rng) < 0.12F;
            const int peak = pick(0, 9);
            const float tp = peak == 0   ? 0.8F / frhig
                             : peak == 1 ? 1.5F / frlow
                                         : 4.F + 12.F * unit(rng);
            const auto spectrum =
                testing::jonswap(g, 0.5F + 4.F * unit(rng), tp, 6.3F * unit(rng), rng);
            for (std::size_t k = 0; k < nspec; ++k) {
                ac2[ip * nspec + k] = calm ? 0.F : spectrum[k];
                ac2_qcm[ip * nspec + k] =
                    calm ? 1.E-6F * (unit(rng) - 0.7F) : spectrum[k] + 1.E-6F * (unit(rng) - 0.3F);
            }
            const bool dry = ip + 1 < mcgrd && unit(rng) < 0.06F;
            depxy[ip] = !dry           ? 0.5F + 60.F * unit(rng)
                        : unstructured ? 0.03F
                                       : 0.05F - 0.5F * unit(rng);
        }
        std::vector<int> kgrpnt(static_cast<std::size_t>(grid.mxc * grid.myc));
        for (std::size_t k = 0; k < kgrpnt.size(); ++k) {
            kgrpnt[k] = unit(rng) < 0.08F ? 1 : static_cast<int>(k) + 2;
        }

        // On regular grids, SwanIEM's bound infragravity energies over NTF
        // frequencies; negative at some points, as SWAN never has them, for
        // the zero wave height.
        if (!unstructured) {
            auto& iem = m.swaniem;
            iem.ntf = pick(2, 8);
            iem.ebig.allocate({grid.mdc, iem.ntf, c3.mcgrd});
            for (int ip = 1; ip <= c3.mcgrd; ++ip) {
                const float scale = unit(rng) < 0.25F ? -0.01F : 0.01F;
                for (int is = 1; is <= iem.ntf; ++is) {
                    for (int id = 1; id <= grid.mdc; ++id) {
                        iem.ebig(id, is, ip) = scale * unit(rng);
                    }
                }
            }
        }

        // VOQR: XP, YP, XC and YC in columns 1 to 4, as SWOUTP has them, then
        // a column (two for vectors) for every other quantity.
        std::vector<int> voqr(171, 0);
        voqr[0] = 1;
        voqr[1] = 2;
        voqr[23] = 3;
        voqr[24] = 4;
        int ncol = 4;
        for (const auto& q : testing::kQuantities) {
            auto& column = voqr[static_cast<std::size_t>(q.ivtype - 1)];
            if (column == 0) {
                column = ncol + 1;
                ncol += q.ovsvty == 3 ? 2 : 1;
            }
        }
        const int mip = unstructured ? c3.mcgrd : static_cast<int>(kMaxPoints);
        const auto nip = static_cast<std::size_t>(mip);
        const auto at = [&](std::vector<float>& voq, std::size_t ip, int ivtype,
                            int offset = 0) -> float& {
            const auto column = voqr[static_cast<std::size_t>(ivtype - 1)] + offset;
            return voq[static_cast<std::size_t>(column - 1) * nip + ip];
        };

        // Locations over the grid, past its edges in x where it repeats,
        // just inside and just outside the 0.01 margin around it, and at its
        // points.
        const float xlow = grid.kreptx == 0 ? -0.1F : -1.F;
        const float xhigh = static_cast<float>(grid.mxc) - (grid.kreptx == 0 ? 0.9F : 0.F);
        std::uniform_real_distribution<float> xs(xlow, xhigh);
        std::uniform_real_distribution<float> ys(-0.1F, static_cast<float>(grid.myc) - 0.9F);
        const std::array edges{-0.0101F, -0.0099F, 0.0099F, 0.0101F};
        for (int icase = 0; icase < 200; ++icase) {
            // A few cases ask for the partitions.
            const bool partitions = icase % 20 == 7;
            c3.icur = pick(0, 1);
            c3.iqcm = pick(0, 3) == 0 ? 1 : 0;
            c3.bnaut = pick(0, 1) == 1;
            c3.dnorth = c3.bnaut ? 90.F : 0.F;
            c1.alcq = pick(0, 1) == 0 ? 0.F : 0.6F * unit(rng) - 0.3F;
            c1.coscq = std::cos(c1.alcq);
            c1.sincq = std::sin(c1.alcq);
            c1.inrhog = pick(0, 1);
            c1.outpar.fill(0.F);
            c1.outpar(2) = pick(0, 1) == 0 ? 1.F : 0.5F + 1.5F * unit(rng);
            c1.outpar(3) = pick(0, 1) == 0 ? 1.F : 0.5F + 0.9F * unit(rng);
            c1.outpar(5) = pick(0, 3) == 0 ? 2.F : 0.05F + 0.25F * unit(rng);
            c1.outpar(51) = 3.F;
            // Integrals over [0,inf] or over [fmin,fmax] (Hz): from below the
            // grid's frequencies, to above them, to above 100 rad/s, or
            // within them.
            std::array<int, 21> limits{};
            for (const auto& b : kBands) {
                const auto k = static_cast<std::size_t>(b.outpar);
                c1.outpar(b.outpar) = static_cast<float>(pick(0, 1));
                limits[k] = pick(0, 3);
                const float f1 = frlow + (frhig - frlow) * unit(rng);
                const float f2 = frlow + (frhig - frlow) * unit(rng);
                c1.outpar(b.outpar + 15) = limits[k] == 0 ? 0.5F * frlow : std::min(f1, f2);
                c1.outpar(b.outpar + 30) = limits[k] == 1   ? 2.F * frhig
                                           : limits[k] == 2 ? 20.F
                                                            : std::max(f1, f2);
            }
            c3.lsrfb = !unstructured && pick(0, 3) != 0;
            const int bkc = pick(1, 2);

            // Hs always, to tell the locations that get exception values.
            std::array<bool, 171> oqproc{};
            for (const int ivtype : {1, 2, 4, 5, 24, 25, 26}) {
                oqproc[static_cast<std::size_t>(ivtype - 1)] = pick(0, 1) == 1;
            }
            for (const int ivtype : kComputed) {
                oqproc[static_cast<std::size_t>(ivtype - 1)] = ivtype == 10 || pick(0, 3) != 0;
            }
            // Without LSRFB, SWAN leaves the infragravity energies undefined.
            oqproc[80] = c3.lsrfb && pick(0, 3) != 0;
            for (int ivtype = 100; ivtype <= 171; ++ivtype) {
                const bool first_partition = ivtype % 10 == 0 && ivtype <= 160;
                oqproc[static_cast<std::size_t>(ivtype - 1)] =
                    partitions ? ivtype == 100 || pick(0, 2) != 0
                               : !first_partition && pick(0, 9) == 0;
            }

            // Depths, some dry, some the exception value; currents and winds;
            // Tm02, steepness and Qp as given when not computed, at times
            // exception values.
            std::vector<float> voq(nip * static_cast<std::size_t>(ncol));
            for (float& value : voq) {
                value = 10.F * unit(rng) - 1.F;
            }
            for (std::size_t ip = 0; ip < nip; ++ip) {
                float xc = static_cast<float>(ip);
                float yc = 0.F;
                if (!unstructured) {
                    xc = xs(rng);
                    yc = grid.oned ? 0.F : ys(rng);
                    const int where = pick(0, 9);
                    if (where == 0) {
                        xc = static_cast<float>(pick(0, grid.mxc - 1));
                        yc = grid.oned ? 0.F : static_cast<float>(pick(0, grid.myc - 1));
                    } else if (where == 1) {
                        const float e = edges[static_cast<std::size_t>(pick(0, 3))];
                        if (pick(0, 1) == 0 && grid.kreptx == 0) {
                            xc = pick(0, 1) == 0 ? e : static_cast<float>(grid.mxc - 1) - e;
                        } else if (!grid.oned) {
                            yc = pick(0, 1) == 0 ? e : static_cast<float>(grid.myc - 1) - e;
                        }
                    }
                }
                at(voq, ip, 1) = 100.F * xc + 5.F;
                at(voq, ip, 2) = 100.F * yc + 7.F;
                at(voq, ip, 24) = xc;
                at(voq, ip, 25) = yc;
                const float u = unit(rng);
                float dep = unstructured ? depxy[ip] : 0.5F + 60.F * unit(rng) * unit(rng);
                if (partitions || u < 0.08F) {
                    dep = pick(0, 1) == 0 ? -2.F * unit(rng) : grid.depth_excv;
                }
                // The cases that ask for partitions are wet where the others
                // are, at depths that take no samples, so that every other
                // case keeps its samples.
                if (partitions && u >= 0.08F) {
                    dep = unstructured ? depxy[ip] : 5.F + static_cast<float>(ip);
                }
                at(voq, ip, 4) = dep;
                at(voq, ip, 5) = 1.6F * unit(rng) - 0.8F;
                at(voq, ip, 5, 1) = 1.6F * unit(rng) - 0.8F;
                // Where partitioned, winds whose 1.7 times stays below the
                // waves' speed at the lowest frequency, 2.2 m/s at depth 0.5 m.
                const float wind = partitions ? 0.7F : 10.F;
                at(voq, ip, 26) = 2.F * wind * unit(rng) - wind;
                at(voq, ip, 26, 1) = 2.F * wind * unit(rng) - wind;
                at(voq, ip, 32) = 2.F + 10.F * unit(rng);
                at(voq, ip, 18) = pick(0, 9) == 0 ? c1.ovexcv(18) : 0.01F + 0.05F * unit(rng);
                at(voq, ip, 58) = pick(0, 9) == 0 ? c1.ovexcv(58) : 1.F + 4.F * unit(rng);
            }

            std::array<int, 171> oqproc_ref{};
            std::transform(oqproc.begin(), oqproc.end(), oqproc_ref.begin(),
                           [](bool b) { return static_cast<int>(b); });
            std::array<bool, 4 * kMaxPoints> cross{};
            std::array<int, 4 * kMaxPoints> cross_ref{};
            for (std::size_t k = 0; k < cross.size(); ++k) {
                cross[k] = unit(rng) < 0.04F;
                cross_ref[k] = static_cast<int>(cross[k]);
            }
            const auto& spectra = c3.iqcm != 0 ? ac2_qcm : ac2;
            const auto msc = static_cast<std::size_t>(g.msc);
            std::vector<float> acloc(nspec);
            std::vector<float> wk(msc);
            std::vector<float> cg(msc);
            std::vector<float> ne(msc);
            std::vector<float> ned(msc);
            for (auto* values : {&acloc, &wk, &cg, &ne, &ned}) {
                for (float& value : *values) {
                    value = unit(rng);
                }
            }
            auto voq_ref = voq;
            auto acloc_ref = acloc;
            auto wk_ref = wk;
            auto cg_ref = cg;
            auto ne_ref = ne;
            auto ned_ref = ned;
            auto voq_in = voq;
            differential::store(m);
            fortran::Io io;

            swoexa(m, io, oqproc.data(), bkc, mip, &voq[2 * nip], &voq[3 * nip], voqr.data(),
                   voq.data(), spectra.data(), acloc.data(), g.spcsig.data(), wk.data(), cg.data(),
                   g.spcdir.data(), ne.data(), ned.data(), kgrpnt.data(), depxy.data(),
                   cross.data());
            swoexa_(oqproc_ref.data(), &bkc, &mip, &voq_ref[2 * nip], &voq_ref[3 * nip],
                    voqr.data(), voq_ref.data(), spectra.data(), acloc_ref.data(), g.spcsig.data(),
                    wk_ref.data(), cg_ref.data(), g.spcdir.data(), ne_ref.data(), ned_ref.data(),
                    kgrpnt.data(), depxy.data(), cross_ref.data());

            EXPECT_EQ(differential::mismatches<float>(voq, voq_ref), "") << icase;
            EXPECT_EQ(differential::mismatches<float>(acloc, acloc_ref), "") << icase;
            EXPECT_EQ(differential::mismatches<float>(wk, wk_ref), "") << icase;
            EXPECT_EQ(differential::mismatches<float>(cg, cg_ref), "") << icase;
            EXPECT_EQ(differential::mismatches<float>(ne, ne_ref), "") << icase;
            EXPECT_EQ(differential::mismatches<float>(ned, ned_ref), "") << icase;
            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty()) << icase;

            for (std::size_t ip = 0; ip < nip; ++ip) {
                if (at(voq_ref, ip, 10) == c1.ovexcv(10)) {
                    ++exceptions;
                    continue;
                }
                for (const int ivtype : kComputed) {
                    const float value = at(voq_ref, ip, ivtype);
                    if (oqproc[static_cast<std::size_t>(ivtype - 1)] &&
                        value != at(voq_in, ip, ivtype) && value != c1.ovexcv(ivtype)) {
                        ++computed[static_cast<std::size_t>(ivtype)];
                    }
                }
                const bool calm = at(voq_ref, ip, 12) == c1.ovexcv(12);
                empty += static_cast<int>(oqproc[11] && calm);
                if (oqproc[52] && !calm) {
                    const float tp = at(voq_ref, ip, 53);
                    low_peak += static_cast<int>(tp == (2.F * c3.pi) / g.spcsig[0]);
                    high_peak += static_cast<int>(oqproc[11] && tp == c1.ovexcv(53));
                }
                no_bfi += static_cast<int>(oqproc[58] && bkc == 2 &&
                                           at(voq_ref, ip, 59) == c1.ovexcv(59));
                for (const auto& b : kBands) {
                    const float value = at(voq_ref, ip, b.ivtype);
                    if (oqproc[static_cast<std::size_t>(b.ivtype - 1)] &&
                        c1.outpar(b.outpar) != 0.F && value != at(voq_in, ip, b.ivtype) &&
                        value != c1.ovexcv(b.ivtype)) {
                        const auto k = static_cast<std::size_t>(b.outpar);
                        ++band[k][static_cast<std::size_t>(c3.icur)];
                        band_tail[k] += static_cast<int>(limits[k] == 1 || limits[k] == 2);
                    }
                }
                partitioned += static_cast<int>(oqproc[170] && at(voq_ref, ip, 171) >= 1.F &&
                                                at(voq_ref, ip, 171) != at(voq_in, ip, 171));
                if (oqproc[80]) {
                    const float hig = at(voq_ref, ip, 81);
                    infragravity += static_cast<int>(hig > 0.F);
                    infragravity_zero += static_cast<int>(hig == 0.F);
                }
            }
        }
    }
    for (const int ivtype : kComputed) {
        EXPECT_GT(computed[static_cast<std::size_t>(ivtype)], 200) << ivtype;
    }
    EXPECT_GT(exceptions, 500);
    EXPECT_GT(empty, 10);
    EXPECT_GT(low_peak, 10);
    EXPECT_GT(high_peak, 10);
    EXPECT_GT(no_bfi, 10);
    for (const auto& b : kBands) {
        const auto k = static_cast<std::size_t>(b.outpar);
        EXPECT_GT(band[k][0], 300) << b.ivtype;
        EXPECT_GT(band[k][1], 300) << b.ivtype;
        EXPECT_GT(band_tail[k], 300) << b.ivtype;
    }
    EXPECT_GT(infragravity, 1200);
    EXPECT_GT(infragravity_zero, 400);
    EXPECT_GT(partitioned, 20);
}

}  // namespace
}  // namespace barracuda::swan
