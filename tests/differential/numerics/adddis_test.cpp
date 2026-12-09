// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ADDDIS against the reference, accumulating the budgets of one point over
// the four sweeps of an iteration:
// - the study's full circle of 36 directions and 35 frequencies, with the
//   bins of each sweep a quarter of the circle that turns with frequency,
//   as currents make it, and processes that are off;
// - a directional sector, whose end bins have no neighbours outside it;
// - bins chosen at random, on spectra of one to three frequencies and
//   directions.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/adddis.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void adddis_(float* dissxy, float* leakxy, const float* ac2, const int* anybin,
                        const float* disc0, const float* disc1, const float* genc0,
                        const float* genc1, const float* redc0, const float* redc1,
                        const float* trac0, const float* trac1, float* imatla, float* imatua,
                        float* imat5l, float* imat6u, float* dsxbot, float* dsxsrf, float* dsxwcp,
                        float* dsxveg, float* dsxtur, float* dsxmud, float* dsxice, float* dsxswl,
                        float* gsxwnd, float* genrxy, float* rsxqua, float* rsxtri, float* rsxbra,
                        float* rsxsqc, float* redsxy, float* tsxgeo, float* tsxspt, float* tsxsps,
                        float* tranxy, const float* leakc1, float* radsxy, const float* spcsig);

namespace barracuda::swan {
namespace {

constexpr int mcgrd = 10;
constexpr int point = 7;
constexpr std::size_t mdisp = model::Swcomm3::mdisp;
constexpr std::size_t mgenr = model::Swcomm3::mgenr;
constexpr std::size_t mreds = model::Swcomm3::mreds;
constexpr std::size_t mtrnp = model::Swcomm3::mtrnp;
constexpr std::size_t maxbins = std::size_t{36} * 35;
constexpr float pi = std::numbers::pi_v<float>;

// The budgets, DISSXY to RADSXY in argument order.
constexpr std::array<const char*, 22> names = {
    "DISSXY", "LEAKXY", "DSXBOT", "DSXSRF", "DSXWCP", "DSXVEG", "DSXTUR", "DSXMUD",
    "DSXICE", "DSXSWL", "GSXWND", "GENRXY", "RSXQUA", "RSXTRI", "RSXBRA", "RSXSQC",
    "REDSXY", "TSXGEO", "TSXSPT", "TSXSPS", "TRANXY", "RADSXY"};
using Budgets = std::array<std::vector<float>, names.size()>;

// A spectrum, the coefficients of a sweep and the budgets of port and
// reference.
class Point {
public:
    Point(int mdc, int msc, bool fulcir, unsigned seed) : rng_(seed) {
        bins_ = static_cast<std::size_t>(mdc) * msc;
        m_.swcomm3.mdc = mdc;
        m_.swcomm3.msc = msc;
        m_.swcomm3.mcgrd = mcgrd;
        m_.swcomm3.fulcir = fulcir;
        m_.swcomm3.ddir = (2.F * pi) / static_cast<float>(fulcir ? mdc : 4 * mdc);
        m_.swcomm3.frintf = msc == 1 ? 0.1F : std::log(1.F / 0.035F) / static_cast<float>(msc - 1);
        m_.swcomm3.kcgrd(1) = point;
        for (int is = 1; is <= msc; ++is) {
            spcsig_.push_back((2.F * pi) * 0.035F *
                              std::exp(m_.swcomm3.frintf * static_cast<float>(is - 1)));
        }
        std::uniform_real_distribution<float> decade(-3.F, 0.F);
        ac2_.resize(bins_ * mcgrd);
        for (auto& ac : ac2_) {
            ac = std::pow(10.F, decade(rng_));
        }
        for (auto& budget : port_) {
            budget = values(mcgrd, 0.F);
        }
        reference_ = port_;
    }

    // The coefficients of a sweep, with the dissipation processes from off
    // onwards off.
    void coefficients(std::size_t off) {
        disc0_ = values(bins_ * mdisp, 0.3F);
        disc1_ = values(bins_ * mdisp, 0.1F);
        for (std::size_t i = bins_ * (off - 1); i < disc0_.size(); ++i) {
            disc0_[i] = 0.F;
            disc1_[i] = 0.F;
        }
        genc0_ = values(bins_ * mgenr, 0.F);
        genc1_ = values(bins_ * mgenr, 0.F);
        redc0_ = values(bins_ * mreds, 0.F);
        redc1_ = values(bins_ * mreds, 0.F);
        trac0_ = values(bins_ * mtrnp, 0.F);
        trac1_ = values(bins_ * mtrnp, 0.F);
        for (auto& imat : imat_) {
            imat = values(bins_, 0.F);
        }
        leakc1_ = values(bins_, 0.5F);
    }

    // Runs port and reference on the bins anybin, 0 or 1, and returns the
    // first difference.
    std::string sweep(const std::vector<int>& anybin) {
        if (bins_ > maxbins) {
            return "too many bins";
        }
        differential::store(m_);
        fortran::Io io;
        std::array<bool, maxbins> bins{};
        for (std::size_t i = 0; i < bins_; ++i) {
            bins.at(i) = anybin[i] != 0;
        }
        auto imat = imat_;
        auto& p = port_;
        adddis(m_, io, p[0].data(), p[1].data(), ac2_.data(), bins.data(), disc0_.data(),
               disc1_.data(), genc0_.data(), genc1_.data(), redc0_.data(), redc1_.data(),
               trac0_.data(), trac1_.data(), imat[0].data(), imat[1].data(), imat[2].data(),
               imat[3].data(), p[2].data(), p[3].data(), p[4].data(), p[5].data(), p[6].data(),
               p[7].data(), p[8].data(), p[9].data(), p[10].data(), p[11].data(), p[12].data(),
               p[13].data(), p[14].data(), p[15].data(), p[16].data(), p[17].data(), p[18].data(),
               p[19].data(), p[20].data(), leakc1_.data(), p[21].data(), spcsig_.data());
        auto imat_ref = imat_;
        auto& r = reference_;
        adddis_(r[0].data(), r[1].data(), ac2_.data(), anybin.data(), disc0_.data(), disc1_.data(),
                genc0_.data(), genc1_.data(), redc0_.data(), redc1_.data(), trac0_.data(),
                trac1_.data(), imat_ref[0].data(), imat_ref[1].data(), imat_ref[2].data(),
                imat_ref[3].data(), r[2].data(), r[3].data(), r[4].data(), r[5].data(), r[6].data(),
                r[7].data(), r[8].data(), r[9].data(), r[10].data(), r[11].data(), r[12].data(),
                r[13].data(), r[14].data(), r[15].data(), r[16].data(), r[17].data(), r[18].data(),
                r[19].data(), r[20].data(), leakc1_.data(), r[21].data(), spcsig_.data());

        std::ostringstream report;
        for (std::size_t i = 0; i < names.size() && report.str().empty(); ++i) {
            const std::string diff = differential::mismatches<float>(p.at(i), r.at(i));
            if (!diff.empty()) {
                report << names.at(i) << ": " << diff;
            }
        }
        for (std::size_t i = 0; i < imat.size() && report.str().empty(); ++i) {
            const std::string diff = differential::mismatches<float>(imat.at(i), imat_ref.at(i));
            if (!diff.empty()) {
                report << "IMAT " << i + 1 << ": " << diff;
            }
        }
        model::Modules after{};
        differential::load(after);
        const auto state = differential::differences(m_, after);
        if (!state.empty() && report.str().empty()) {
            report << "module state: " << state.front();
        }
        return report.str();
    }

    // Clears the budgets, as SWCOMP does at the start of an iteration.
    void clear() {
        for (auto& budget : port_) {
            budget.assign(budget.size(), 0.F);
        }
        reference_ = port_;
    }

    [[nodiscard]] std::size_t bins() const { return bins_; }
    [[nodiscard]] std::mt19937& rng() { return rng_; }

private:
    // Values of random sign and magnitude, a fraction zero of them zero.
    std::vector<float> values(std::size_t n, float zero) {
        std::uniform_real_distribution<float> unit(0.F, 1.F);
        std::uniform_real_distribution<float> decade(-5.F, -3.F);
        std::vector<float> v(n);
        for (auto& x : v) {
            const float magnitude = std::pow(10.F, decade(rng_));
            x = unit(rng_) < zero ? 0.F : (unit(rng_) < 0.5F ? magnitude : -magnitude);
        }
        return v;
    }

    std::mt19937 rng_;
    std::size_t bins_ = 0;
    model::Modules m_{};
    std::vector<float> spcsig_;
    std::vector<float> ac2_;
    std::vector<float> disc0_;
    std::vector<float> disc1_;
    std::vector<float> genc0_;
    std::vector<float> genc1_;
    std::vector<float> redc0_;
    std::vector<float> redc1_;
    std::vector<float> trac0_;
    std::vector<float> trac1_;
    std::vector<float> leakc1_;
    std::array<std::vector<float>, 4> imat_;
    Budgets port_;
    Budgets reference_;
};

TEST(Adddis, StudySpectrum) {
    // The study has whitecapping, surf breaking and bottom friction, so
    // the dissipation processes from 4 onwards are off.
    for (unsigned trial = 0; trial < 5; ++trial) {
        Point p(36, 35, true, 4838 + trial);
        p.clear();
        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            p.coefficients(4);
            std::vector<int> anybin(p.bins());
            for (int is = 1; is <= 35; ++is) {
                const int first = (9 * (swpdir - 1)) + (static_cast<int>(trial) * is / 7);
                for (int id = 1; id <= 36; ++id) {
                    const int offset = (id - 1 - first + 360) % 36;
                    anybin.at((id - 1) + (36 * (is - 1))) = offset < 10 ? 1 : 0;
                }
            }
            EXPECT_EQ(p.sweep(anybin), "") << "trial " << trial << " sweep " << swpdir;
        }
    }
}

TEST(Adddis, Sector) {
    // All bins, the lower and upper halves of the sector, and none.
    Point p(12, 20, false, 5158);
    p.clear();
    for (int sweep = 1; sweep <= 4; ++sweep) {
        p.coefficients(mdisp + 1);
        std::vector<int> anybin(p.bins());
        for (std::size_t i = 0; i < anybin.size(); ++i) {
            const auto id = 1 + static_cast<int>(i % 12);
            const bool on = sweep == 1 || (sweep == 2 && id <= 6) || (sweep == 3 && id > 6);
            anybin[i] = on ? 1 : 0;
        }
        EXPECT_EQ(p.sweep(anybin), "") << "sweep " << sweep;
    }
}

TEST(Adddis, RandomBins) {
    for (unsigned trial = 0; trial < 36; ++trial) {
        const auto mdc = static_cast<int>(1 + (trial % 3));
        const auto msc = static_cast<int>(1 + ((trial / 3) % 3));
        Point p(mdc, msc, trial % 2 == 0, 5466 + trial);
        std::uniform_real_distribution<float> unit(0.F, 1.F);
        for (int sweep = 1; sweep <= 4; ++sweep) {
            p.coefficients(1 + (trial % (mdisp + 1)));
            std::vector<int> anybin(p.bins());
            for (auto& on : anybin) {
                on = unit(p.rng()) < 0.6F ? 1 : 0;
            }
            EXPECT_EQ(p.sweep(anybin), "")
                << "MDC " << mdc << " MSC " << msc << " trial " << trial << " sweep " << sweep;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
