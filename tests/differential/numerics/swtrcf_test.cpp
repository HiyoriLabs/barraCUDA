// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWTRCF against the reference, at a grid point of regular, rotated and
// curvilinear grids, with its neighbours on either side as in the four
// sweeps, on full-circle and sector spectral grids. Obstacles transmit
// with a constant coefficient below and above one, after Goda and Seelig
// with the relative freeboard clipped at either end or not, per frequency,
// per frequency and direction, or not at all for an unknown type, and the
// freeboard may scale the constant coefficients, at a quay that is deeper
// or shallower than the grid point. Their sides cross the links at many
// angles, both ways round, after and before sides that do not; others miss
// the link, have a single corner, or meet land. Reflection takes the action
// density or the bound infragravity spectrum, and the infragravity energy
// radiated seaward takes wave height, period and direction from fields or
// from the obstacle, with a uniform, broad or narrow directional spread, in
// both direction conventions. LINK names no obstacle, one, or one beyond
// the end of the list. The test compares OBREDF, REFLSO and the module
// state.
//
// Dams after d'Angremond and Van der Meer, above and below the water, with
// crests of every width class, slopes gentle and steep, waves that clip the
// coefficient at either end, and a calm side of the link without a peak,
// compare the report SWTRCF prints for each, on regular and unstructured
// grids. TESTFL adds the test output of the freeboard, the quay and each
// formula. On an unstructured grid, an obstacle of a single corner that
// reflects crosses no link, and walls that reflect cross links 1 and 2 with
// their second side.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/swtrcf.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swtrcf_(const float* dep2, const float* wlev2, const float* chs, const int* link,
                        float* obredf, const float* ac2, float* reflso, const int* kgrpnt,
                        const float* xcgrid, const float* ycgrid, const float* cax,
                        const float* cay, const float* rdx, const float* rdy, const int* anybin,
                        const float* spcsig, const float* spcdir, const float* cgo,
                        const float* kwave, const float* hss2, const float* tss2,
                        const float* dss2);

namespace barracuda::swan {
namespace {

constexpr int micmax = model::Swcomm3::micmax;
constexpr std::size_t maxbins = 1024;
constexpr int mxc = 9;
constexpr int myc = 7;
constexpr double deg = std::numbers::pi / 180.;

// The computational grid and grid point 1 on it.
struct Layout {
    int ix = 5;
    int iy = 4;
    // The neighbours across links 1 and 2 are at ix+sx and iy+sy.
    int sx = -1;
    int sy = -1;
    int optg = 1;
    double alpha = 0.;
    bool curvilinear = false;
    bool land1 = false;
    std::array<bool, 2> land{};
};

// An obstacle side across a link, through the link's middle when shift is
// zero, at phi degrees from the link and length times as long. Extra adds
// a corner before and after it, on sides that turn away by bend degrees.
// Offset moves the obstacle sideways off the link, by that many link
// lengths.
struct Wall {
    double phi = 90.;
    double shift = 0.;
    bool reversed = false;
    bool extra = false;
    double bend = 0.;
    double length = 1.5;
    double offset = 0.;
};

struct Fig {
    float alpha = 0.012F;
    float hss = 1.5F;
    float tss = 9.F;
    float dss = 250.F;
    float ms = 6.F;
};

struct Outcome {
    std::string mismatches;
    bool reflected = false;
    std::array<bool, 2> reduced{};
};

model::Obstdat obstacle(const std::vector<std::array<float, 2>>& corners) {
    model::Obstdat node{};
    node.ncrpts = static_cast<int>(corners.size());
    node.xcrp.allocate({node.ncrpts});
    node.ycrp.allocate({node.ncrpts});
    for (int k = 1; k <= node.ncrpts; ++k) {
        node.xcrp(k) = corners.at(static_cast<std::size_t>(k - 1))[0];
        node.ycrp(k) = corners.at(static_cast<std::size_t>(k - 1))[1];
    }
    return node;
}

void constant(model::Obstdat& o, float kt) {
    o.trtype = 0;
    o.trcoef(1) = kt;
}

void goda(model::Obstdat& o, float hgt, float ogam, float obet) {
    o.trtype = 1;
    o.trcoef(1) = hgt;
    o.trcoef(2) = ogam;
    o.trcoef(3) = obet;
}

void dangremond(model::Obstdat& o, float hgt, float slope, float bk) {
    o.trtype = 2;
    o.trcoef(1) = hgt;
    o.trcoef(2) = slope;
    o.trcoef(3) = bk;
}

void freeboard(model::Obstdat& o, float hgt, float gamt, float gamr, bool quay) {
    o.fbtyp1 = 1;
    o.fbtyp2 = quay ? 1 : 0;
    o.fbcoef(1) = hgt;
    o.fbcoef(2) = gamt;
    o.fbcoef(3) = gamr;
}

void reflection(model::Obstdat& o, float kr, int lrefdiff = 0, float pown = 2.F, int lrfrd = 0,
                const std::array<float, 4>& fd = {0.3F, 0.4F, 2.F, 1.F}) {
    o.rftyp1 = 1;
    o.rftyp2 = lrefdiff;
    o.rftyp3 = lrfrd;
    o.rfcoef(1) = kr;
    o.rfcoef(2) = pown;
    for (int k = 0; k < 4; ++k) {
        o.rfcoef(3 + k) = fd.at(static_cast<std::size_t>(k));
    }
}

// The fields at a grid point and its neighbours, the spectral grid and the
// propagation velocities, and the obstacles.
class Point {
public:
    // A full circle when sector is zero, else a sector of that many degrees.
    Point(int mdc, int msc, std::uint32_t seed, const Layout& layout = Layout{}, float sector = 0.F)
        : rng_(seed) {
        EXPECT_LE(static_cast<std::size_t>(mdc) * msc, maxbins);
        auto& c3 = m_.swcomm3;
        c3.mdc = mdc;
        c3.msc = msc;
        c3.mxc = mxc;
        c3.myc = myc;
        c3.pi = std::numbers::pi_v<float>;
        c3.grav = 9.81F;
        c3.wlev = 0.35F;
        c3.dnorth = 90.F;
        c3.fulcir = sector == 0.F;
        m_.swcomm2.optg = layout.optg;
        const float rad = std::numbers::pi_v<float> / 180.F;
        c3.ddir = c3.fulcir ? (2.F * std::numbers::pi_v<float>) / static_cast<float>(mdc)
                            : (sector * rad) / static_cast<float>(mdc);
        const float first = c3.fulcir ? 0.5F * c3.ddir : (40.F * rad) + (0.5F * c3.ddir);

        // The grid, with land at grid point 1 or its neighbours as asked,
        // and in one corner.
        const std::array<int, 3> ix{layout.ix, layout.ix + layout.sx, layout.ix};
        const std::array<int, 3> iy{layout.iy, layout.iy, layout.iy + layout.sy};
        const std::array<bool, 3> land{layout.land1, layout.land[0], layout.land[1]};
        const double ca = std::cos(layout.alpha);
        const double sa = std::sin(layout.alpha);
        int mcgrd = 1;
        for (int j = 1; j <= myc; ++j) {
            for (int i = 1; i <= mxc; ++i) {
                double u = (i - 1) * 100.;
                double v = (j - 1) * 80.;
                if (layout.curvilinear) {
                    u += (30. * std::sin(0.4 * (j - 1))) + (2. * (i - 1) * (j - 1));
                    v += (20. * std::cos(0.3 * (i - 1))) + (0.8 * (i - 1) * (i - 1));
                }
                xcgrid_.push_back(static_cast<float>(2500. + (ca * u) - (sa * v)));
                ycgrid_.push_back(static_cast<float>(-1200. + (sa * u) + (ca * v)));
                bool dry = i == mxc && j == myc;
                for (std::size_t k = 0; k < 3; ++k) {
                    if (i == ix.at(k) && j == iy.at(k)) {
                        dry = land.at(k);
                    }
                }
                kgrpnt_.push_back(dry ? 1 : ++mcgrd);
            }
        }
        c3.mcgrd = mcgrd;
        for (int k = 1; k <= 3; ++k) {
            const auto at = static_cast<std::size_t>(k - 1);
            c3.ixcgrd(k) = ix.at(at);
            c3.iycgrd(k) = iy.at(at);
            c3.kcgrd(k) = kgrpnt_.at(grid(ix.at(at), iy.at(at)));
        }

        const auto n = static_cast<std::size_t>(mdc);
        spcdir_.resize(6 * n);
        for (std::size_t id = 0; id < n; ++id) {
            const float dir = first + (static_cast<float>(id) * c3.ddir);
            spcdir_[id] = dir;
            spcdir_[id + n] = std::cos(dir);
            spcdir_[id + (2 * n)] = std::sin(dir);
            spcdir_[id + (3 * n)] = std::cos(dir) * std::cos(dir);
            spcdir_[id + (4 * n)] = std::sin(dir) * std::cos(dir);
            spcdir_[id + (5 * n)] = std::sin(dir) * std::sin(dir);
        }
        for (int is = 0; is < msc; ++is) {
            const double f = 0.04 * std::pow(1.1, is);
            spcsig_.push_back(static_cast<float>(2. * std::numbers::pi * f));
        }

        const auto points = static_cast<std::size_t>(mcgrd);
        fill(dep2_, points, 2.F, 15.F);
        fill(wlev2_, points, -0.5F, 0.5F);
        fill(chs_, points, 0.2F, 2.5F);
        fill(hss2_, points, 0.5F, 3.F);
        fill(tss2_, points, 4.F, 14.F);
        fill(dss2_, points, 0.F, 360.F);
        const std::size_t bins = n * static_cast<std::size_t>(msc);
        fill(ac2_, bins * points, 0.F, 2.F);
        fill(cax_, bins * micmax, -12.F, 12.F);
        fill(cay_, bins * micmax, -12.F, 12.F);
        fill(rdx_, micmax, -0.05F, 0.05F);
        fill(rdy_, micmax, -0.05F, 0.05F);
        fill(reflso_, bins, -1.E-3F, 1.E-3F);
        fill(cgo_, static_cast<std::size_t>(msc) * micmax, 1.F, 15.F);
        fill(kwave_, static_cast<std::size_t>(msc) * micmax, 0.01F, 1.F);
        std::uniform_real_distribution<float> bound(0.F, 0.5F);
        m_.swaniem.ebig.allocate({mdc, msc, mcgrd});
        for (int k = 1; k <= mcgrd; ++k) {
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    m_.swaniem.ebig(id, is, k) = bound(rng_);
                }
            }
        }
    }

    [[nodiscard]] int mdc() const { return m_.swcomm3.mdc; }
    [[nodiscard]] int msc() const { return m_.swcomm3.msc; }
    [[nodiscard]] std::size_t bins() const {
        return static_cast<std::size_t>(mdc()) * static_cast<std::size_t>(msc());
    }
    model::Modules& m() { return m_; }
    std::mt19937& rng() { return rng_; }
    std::vector<model::Obstdat>& obstacles() { return m_.m_obsta.fobstac; }

    // The fields at grid point 1 and at its neighbours across links 1 and
    // 2, for k 1, 2 and 3.
    float& dep2(int k) { return at(dep2_, k); }
    float& wlev2(int k) { return at(wlev2_, k); }
    float& chs(int k) { return at(chs_, k); }
    float& hss2(int k) { return at(hss2_, k); }
    float& tss2(int k) { return at(tss2_, k); }
    float& dss2(int k) { return at(dss2_, k); }

    [[nodiscard]] std::array<double, 2> position(int k) const {
        const std::size_t g = grid(m_.swcomm3.ixcgrd(k), m_.swcomm3.iycgrd(k));
        return {static_cast<double>(xcgrid_.at(g)), static_cast<double>(ycgrid_.at(g))};
    }

    [[nodiscard]] std::vector<std::array<float, 2>> wall(int ilink, const Wall& w) const {
        const auto p1 = position(1);
        const auto p2 = position(ilink + 1);
        const double lx = p2[0] - p1[0];
        const double ly = p2[1] - p1[1];
        const double theta = std::atan2(ly, lx) + (w.phi * deg);
        const double len = w.length * std::hypot(lx, ly);
        const double ux = std::cos(theta);
        const double uy = std::sin(theta);
        const double xm = (0.5 * (p1[0] + p2[0])) + (w.shift * len * ux) - (w.offset * ly);
        const double ym = (0.5 * (p1[1] + p2[1])) + (w.shift * len * uy) + (w.offset * lx);
        const double x3 = xm - (0.5 * len * ux);
        const double y3 = ym - (0.5 * len * uy);
        const double x4 = xm + (0.5 * len * ux);
        const double y4 = ym + (0.5 * len * uy);
        std::vector<std::array<double, 2>> corners;
        if (w.extra) {
            corners.push_back({x3 - (len * std::cos(theta + (w.bend * deg))),
                               y3 - (len * std::sin(theta + (w.bend * deg)))});
        }
        corners.push_back({x3, y3});
        corners.push_back({x4, y4});
        if (w.extra) {
            corners.push_back({x4 + (len * std::cos(theta - (w.bend * deg))),
                               y4 + (len * std::sin(theta - (w.bend * deg)))});
        }
        if (w.reversed) {
            std::reverse(corners.begin(), corners.end());
        }
        std::vector<std::array<float, 2>> result;
        result.reserve(corners.size());
        for (const auto& c : corners) {
            result.push_back({static_cast<float>(c[0]), static_cast<float>(c[1])});
        }
        return result;
    }

    // Coefficients per frequency, or per frequency and direction, from 0 to
    // largest.
    void per_frequency(model::Obstdat& o, float largest) {
        std::uniform_real_distribution<float> kt(0.F, largest);
        o.trtype = 11;
        o.trcf1d.allocate({msc()});
        for (int is = 1; is <= msc(); ++is) {
            o.trcf1d(is) = kt(rng_);
        }
    }
    void per_bin(model::Obstdat& o, float largest) {
        std::uniform_real_distribution<float> kt(0.F, largest);
        o.trtype = 12;
        o.trcf2d.allocate({mdc(), msc()});
        for (int is = 1; is <= msc(); ++is) {
            for (int id = 1; id <= mdc(); ++id) {
                o.trcf2d(id, is) = kt(rng_);
            }
        }
    }

    void fig(model::Obstdat& o, const Fig& f) {
        o.igtyp = 1;
        o.igcoef(1) = f.alpha;
        o.igcoef(2) = f.hss;
        o.igcoef(3) = f.tss;
        o.igcoef(4) = f.dss;
        o.igcoef(5) = f.ms;
        o.igcoef(6) = 0.1F;
        o.igcoef(7) = 0.5F;
        std::uniform_real_distribution<float> share(0.F, 1.F);
        o.igfrqd.allocate({msc()});
        for (int is = 1; is <= msc(); ++is) {
            o.igfrqd(is) = share(rng_);
        }
    }

    // No waves at point k.
    void calm(int k) {
        const auto start = static_cast<std::size_t>(m_.swcomm3.kcgrd(k) - 1) * bins();
        std::fill_n(ac2_.begin() + static_cast<std::ptrdiff_t>(start), bins(), 0.F);
    }

    // The port's units are io's, if given.
    Outcome run(const std::array<int, 2>& link, const std::vector<int>& anybin,
                fortran::Io* given = nullptr) {
        Outcome out;
        std::array<bool, maxbins> on{};
        for (std::size_t k = 0; k < bins(); ++k) {
            on.at(k) = anybin.at(k) != 0;
        }
        std::vector<float> obredf;
        fill(obredf, 2 * bins(), -3.F, 3.F);
        std::vector<float> obredf_ref = obredf;
        std::vector<float> reflso = reflso_;
        std::vector<float> reflso_ref = reflso_;

        differential::store(m_);
        fortran::Io local;
        fortran::Io& io = given != nullptr ? *given : local;
        swtrcf(m_, io, dep2_.data(), wlev2_.data(), chs_.data(), link.data(), obredf.data(),
               ac2_.data(), reflso.data(), kgrpnt_.data(), xcgrid_.data(), ycgrid_.data(),
               cax_.data(), cay_.data(), rdx_.data(), rdy_.data(), on.data(), spcsig_.data(),
               spcdir_.data(), cgo_.data(), kwave_.data(), hss2_.data(), tss2_.data(),
               dss2_.data());
        swtrcf_(dep2_.data(), wlev2_.data(), chs_.data(), link.data(), obredf_ref.data(),
                ac2_.data(), reflso_ref.data(), kgrpnt_.data(), xcgrid_.data(), ycgrid_.data(),
                cax_.data(), cay_.data(), rdx_.data(), rdy_.data(), anybin.data(), spcsig_.data(),
                spcdir_.data(), cgo_.data(), kwave_.data(), hss2_.data(), tss2_.data(),
                dss2_.data());
        model::Modules after{};
        differential::load(after);

        std::string report = differential::mismatches<float>(obredf, obredf_ref);
        if (!report.empty()) {
            out.mismatches += " OBREDF: " + report;
        }
        report = differential::mismatches<float>(reflso, reflso_ref);
        if (!report.empty()) {
            out.mismatches += " REFLSO: " + report;
        }
        const auto state = differential::differences(m_, after);
        if (!state.empty()) {
            out.mismatches += " module state: " + state.front();
        }
        out.reflected = reflso != reflso_;
        for (std::size_t l = 0; l < 2; ++l) {
            for (std::size_t k = 0; k < bins(); ++k) {
                out.reduced.at(l) = out.reduced.at(l) || obredf.at((l * bins()) + k) < 1.F;
            }
        }
        return out;
    }

    Outcome run(const std::array<int, 2>& link, fortran::Io* given = nullptr) {
        return run(link, all(), given);
    }

    [[nodiscard]] std::vector<int> all() const { return std::vector<int>(bins(), 1); }

private:
    static std::size_t grid(int ix, int iy) {
        return static_cast<std::size_t>(ix - 1) + (static_cast<std::size_t>(mxc) * (iy - 1));
    }
    float& at(std::vector<float>& field, int k) {
        return field.at(static_cast<std::size_t>(m_.swcomm3.kcgrd(k) - 1));
    }
    void fill(std::vector<float>& field, std::size_t size, float lower, float upper) {
        std::uniform_real_distribution<float> value(lower, upper);
        field.resize(size);
        for (float& v : field) {
            v = value(rng_);
        }
    }

    model::Modules m_{};
    std::mt19937 rng_;
    std::vector<float> xcgrid_;
    std::vector<float> ycgrid_;
    std::vector<int> kgrpnt_;
    std::vector<float> spcdir_;
    std::vector<float> spcsig_;
    std::vector<float> dep2_;
    std::vector<float> wlev2_;
    std::vector<float> chs_;
    std::vector<float> hss2_;
    std::vector<float> tss2_;
    std::vector<float> dss2_;
    std::vector<float> ac2_;
    std::vector<float> cax_;
    std::vector<float> cay_;
    std::vector<float> rdx_;
    std::vector<float> rdy_;
    std::vector<float> reflso_;
    std::vector<float> cgo_;
    std::vector<float> kwave_;
};

void expect(const Outcome& out, const char* what, int k) {
    EXPECT_EQ(out.mismatches, "") << what << ", case " << k;
}

TEST(Swtrcf, ConstantTransmission) {
    Point p(36, 10, 1);
    // A quay is shallower than grid point 1 across link 1 and deeper across
    // link 2.
    p.dep2(1) = 5.F;
    p.dep2(2) = 3.F;
    p.dep2(3) = 8.F;
    p.chs(2) = 1.2F;
    int k = 0;
    for (const float chs : {0.8F, 0.F, 0.5E-5F}) {
        p.chs(3) = chs;
        // A NaN constant coefficient too, which MIN(1.,FBT*TRCOEF(1)) drops.
        for (const float kt : {0.F, 0.3F, 0.75F, 1.F, 1.3F, differential::kNaN}) {
            for (int board = 0; board < 6; ++board) {
                model::Obstdat a = obstacle(p.wall(1, Wall{}));
                model::Obstdat b = obstacle(p.wall(2, Wall{}));
                constant(a, kt);
                constant(b, 0.6F * kt);
                const std::array<float, 4> hgt{-2.F, 0.5F, 0.9F, 4.F};
                if (board < 4) {
                    freeboard(a, hgt.at(static_cast<std::size_t>(board)), 1.2F, 0.9F, false);
                    freeboard(b, hgt.at(static_cast<std::size_t>(3 - board)), 0.7F, 2.F, board > 1);
                } else if (board == 4) {
                    freeboard(a, 0.6F, 1.F, 1.F, true);
                    freeboard(b, 0.6F, 1.F, 1.F, true);
                } else {
                    // A freeboard of another type, which SWTRCF ignores.
                    freeboard(a, 0.6F, 1.F, 1.F, true);
                    a.fbtyp1 = 2;
                }
                p.obstacles() = {a, b};
                const Outcome out = p.run({1, 2});
                expect(out, "constant", k++);
                if (board == 5) {
                    EXPECT_EQ(out.reduced[0], kt < 1.F) << "case " << k;
                }
                EXPECT_FALSE(out.reflected);
            }
        }
    }
}

TEST(Swtrcf, GodaSeelig) {
    Point p(24, 8, 2);
    p.wlev2(1) = 0.2F;
    p.chs(2) = 1.5F;
    p.chs(3) = 0.6F;
    int k = 0;
    const std::array<std::array<float, 2>, 3> shapes{{{2.6F, 0.15F}, {2.2F, 0.4F}, {1.8F, -0.2F}}};
    for (const auto& shape : shapes) {
        for (const float hgt : {-8.F, -2.F, -0.5F, 0.3F, 0.55F, 1.2F, 4.F, 9.F}) {
            model::Obstdat a = obstacle(p.wall(1, Wall{}));
            model::Obstdat b = obstacle(p.wall(2, Wall{}));
            goda(a, hgt, shape[0], shape[1]);
            goda(b, hgt + 0.7F, shape[0], shape[1]);
            if (k % 3 == 1) {
                // The freeboard factors do not apply, but FVH is set twice.
                freeboard(a, 2.F, 1.F, 1.F, false);
                freeboard(b, 2.F, 1.F, 1.F, true);
            }
            p.obstacles() = {a, b};
            expect(p.run({1, 2}), "Goda", k++);
        }
    }
    // Waves too low to matter, so that the freeboard is clipped.
    p.chs(2) = 0.F;
    p.chs(3) = 0.2E-5F;
    for (const float hgt : {-1.F, 0.55F, 1.F}) {
        model::Obstdat a = obstacle(p.wall(1, Wall{}));
        goda(a, hgt, 2.6F, 0.15F);
        p.obstacles() = {a};
        expect(p.run({1, 1}), "Goda, no waves", k++);
    }
}

// The report of each side to one unit, PRINTF and PRTEST, compared after
// each run.
constexpr int kPrintUnit = 41;

void expect_printed(differential::PrintUnit& print, const char* what, int k) {
    const auto [port, reference] = print.appended();
    EXPECT_EQ(port, reference) << what << ", case " << k;
}

TEST(Swtrcf, DAngremondVanDerMeer) {
    differential::PrintUnit print(kPrintUnit, "swtrcf_test", "dangremond");
    Point p(24, 8, 21);
    auto& o4 = p.m().ocpcomm4;
    o4.printf = kPrintUnit;
    o4.prtest = kPrintUnit;
    p.chs(2) = 1.5F;
    p.chs(3) = 0.6F;
    int k = 0;
    // BK over Hs of 0, below 8, from 8 to 12 and above 12 on each side.
    const std::array<std::array<float, 2>, 5> crests{
        {{0.F, 0.F}, {3.F, 1.2F}, {15.F, 6.F}, {13.F, 7.F}, {40.F, 20.F}}};
    for (const auto& crest : crests) {
        for (const float slope : {15.F, 40.F, 75.F}) {
            for (const float hgt : {-6.F, -1.5F, -0.3F, 0.4F, 1.5F, 4.F}) {
                model::Obstdat a = obstacle(p.wall(1, Wall{}));
                model::Obstdat b = obstacle(p.wall(2, Wall{}));
                dangremond(a, hgt, slope, crest[0]);
                dangremond(b, hgt - 0.4F, slope + 5.F, crest[1]);
                if (k % 4 == 1) {
                    // The freeboard factors do not apply.
                    freeboard(a, 2.F, 1.F, 1.F, false);
                }
                p.m().swcomm4.testfl = k % 5 == 2;
                o4.itest = k % 10 == 2 ? 140 : 30;
                p.obstacles() = {a, b};
                expect(p.run({1, 2}, &print.io()), "d'Angremond", k);
                expect_printed(print, "d'Angremond", k++);
            }
        }
    }
    // No waves at all across link 1, so no peak: the highest frequency
    // stands in for it. Hs is clipped too.
    p.calm(2);
    p.chs(2) = 0.F;
    for (const float bk : {0.F, 2.E-5F, 1.F}) {
        model::Obstdat a = obstacle(p.wall(1, Wall{}));
        dangremond(a, 0.2F, 30.F, bk);
        p.obstacles() = {a};
        expect(p.run({1, 0}, &print.io()), "d'Angremond, calm", k);
        expect_printed(print, "d'Angremond, calm", k++);
    }
}

// The test output of TESTFL: the freeboard factors, at a quay deeper or
// shallower than grid point 1, and each formula.
TEST(Swtrcf, TestOutput) {
    differential::PrintUnit print(kPrintUnit, "swtrcf_test", "test_output");
    Point p(24, 8, 22);
    auto& o4 = p.m().ocpcomm4;
    o4.printf = kPrintUnit;
    o4.prtest = kPrintUnit;
    p.m().swcomm4.testfl = true;
    p.dep2(1) = 5.F;
    p.dep2(2) = 3.F;
    p.dep2(3) = 8.F;
    int k = 0;
    for (const int itest : {30, 140}) {
        o4.itest = itest;
        for (int type = 0; type < 3; ++type) {
            model::Obstdat a = obstacle(p.wall(1, Wall{}));
            model::Obstdat b = obstacle(p.wall(2, Wall{}));
            if (type == 0) {
                constant(a, 0.5F);
                constant(b, 0.7F);
            } else if (type == 1) {
                goda(a, 0.4F, 2.6F, 0.15F);
                goda(b, -0.6F, 2.2F, 0.4F);
            } else {
                dangremond(a, 0.4F, 30.F, 4.F);
                dangremond(b, -0.6F, 45.F, 20.F);
            }
            freeboard(a, 0.6F, 1.2F, 0.9F, true);
            freeboard(b, 0.3F, 0.8F, 1.4F, type != 1);
            p.obstacles() = {a, b};
            expect(p.run({1, 2}, &print.io()), "test output", k);
            expect_printed(print, "test output", k++);
        }
    }
}

// An unstructured grid, where the corners of the cell give the place of
// the report: an obstacle of a single corner that reflects, and walls that
// reflect where they cross a link.
TEST(Swtrcf, UnstructuredGrid) {
    differential::PrintUnit print(kPrintUnit, "swtrcf_test", "unstructured");
    Layout layout;
    layout.optg = 5;
    Point p(24, 8, 23, layout);
    auto& m = p.m();
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = kPrintUnit;
    m.swangriddata.xcugrd.allocate({6});
    m.swangriddata.ycugrd.allocate({6});
    for (int v = 1; v <= 6; ++v) {
        m.swangriddata.xcugrd(v) = 1000.F + (37.5F * static_cast<float>(v));
        m.swangriddata.ycugrd(v) = -200.F + (12.25F * static_cast<float>(v * v));
    }
    m.swancompdata.vs(1) = 4;
    m.swancompdata.vs(2) = 2;
    m.swancompdata.vs(3) = 6;
    m.swcomm2.xoffs = 250.F;
    m.swcomm2.yoffs = -75.F;
    int k = 0;
    for (const float hgt : {-1.F, 0.5F}) {
        model::Obstdat a = obstacle(p.wall(1, Wall{}));
        model::Obstdat b = obstacle({p.wall(2, Wall{}).front()});
        dangremond(a, hgt, 35.F, 5.F);
        constant(b, 0.4F);
        reflection(b, 0.6F);
        p.obstacles() = {a, b};
        const Outcome out = p.run({1, 2}, &print.io());
        expect(out, "unstructured", k);
        expect_printed(print, "unstructured", k++);
        EXPECT_FALSE(out.reflected);
    }
    // A wall across link ilink at its middle, after a side that stops short
    // of it.
    const auto across = [&m](int ilink) {
        const auto& g = m.swangriddata;
        const int v1 = m.swancompdata.vs(1);
        const int v2 = m.swancompdata.vs(ilink + 1);
        const float mx = 0.5F * (g.xcugrd(v1) + g.xcugrd(v2));
        const float my = 0.5F * (g.ycugrd(v1) + g.ycugrd(v2));
        const float nx = 0.3F * (g.ycugrd(v1) - g.ycugrd(v2));
        const float ny = 0.3F * (g.xcugrd(v2) - g.xcugrd(v1));
        return std::vector<std::array<float, 2>>{
            {mx + (5.F * nx), my + (5.F * ny)}, {mx + nx, my + ny}, {mx - nx, my - ny}};
    };
    for (const int ilink : {1, 2}) {
        model::Obstdat c = obstacle(across(ilink));
        constant(c, 0.4F);
        reflection(c, 0.6F);
        p.obstacles() = {c};
        const Outcome out = p.run({1, 2}, &print.io());
        expect(out, "unstructured crossing", k);
        expect_printed(print, "unstructured crossing", k++);
        EXPECT_TRUE(out.reflected) << ilink;
    }
}

TEST(Swtrcf, UserCoefficients) {
    for (const bool full : {true, false}) {
        Point p = full ? Point(36, 12, 3) : Point(20, 12, 5, Layout{}, 140.F);
        int k = 0;
        for (const int itras : {11, 12, 3, -1, 13}) {
            for (const bool reflect : {false, true}) {
                model::Obstdat a = obstacle(p.wall(1, Wall{}));
                model::Obstdat b = obstacle(p.wall(2, Wall{70.}));
                if (itras == 11) {
                    p.per_frequency(a, 0.7F);
                    p.per_bin(b, 0.7F);
                } else if (itras == 12) {
                    p.per_bin(a, 0.7F);
                    p.per_frequency(b, 0.7F);
                } else {
                    // An unknown type transmits everything, even after a
                    // link with coefficients per bin.
                    if (reflect) {
                        p.per_bin(a, 0.7F);
                    } else {
                        a.trtype = itras;
                    }
                    b.trtype = itras;
                }
                if (reflect && itras >= 11 && itras <= 12) {
                    reflection(a, 0.6F);
                    reflection(b, 0.5F, 1, 4.F);
                }
                p.obstacles() = {a, b};
                const Outcome out = p.run({1, 2});
                expect(out, "user coefficients", k++);
                EXPECT_EQ(out.reduced[0], itras == 11 || itras == 12 || reflect);
                EXPECT_EQ(out.reduced[1], itras == 11 || itras == 12);
            }
        }
    }
}

TEST(Swtrcf, Links) {
    Point p(18, 6, 4);
    std::vector<model::Obstdat> list;
    for (int n = 1; n <= 4; ++n) {
        model::Obstdat o = obstacle(p.wall(n % 2 == 1 ? 1 : 2, Wall{60. + (15. * n)}));
        constant(o, 0.2F * static_cast<float>(n));
        if (n % 2 == 0) {
            reflection(o, 0.5F);
        }
        list.push_back(o);
    }
    int k = 0;
    const std::array<std::array<int, 2>, 10> links{
        {{0, 0}, {0, 2}, {3, 0}, {1, 4}, {4, 1}, {2, 2}, {5, 1}, {9, 7}, {1, 1}, {4, 2}}};
    for (const auto& link : links) {
        p.obstacles() = list;
        expect(p.run(link), "links", k++);
    }
    // A list of a single obstacle.
    p.obstacles() = {list[1]};
    for (const auto& link : links) {
        expect(p.run(link), "one obstacle", k++);
    }
}

TEST(Swtrcf, Reflection) {
    Point p(36, 10, 5);
    std::uniform_real_distribution<double> angle(15., 165.);
    int k = 0;
    int reflected = 0;
    for (int j = 0; j < 40; ++j) {
        const int ilink = 1 + (j % 2);
        Wall w;
        w.phi = j < 16 ? 10. * (j + 1) - 5. : angle(p.rng());
        w.reversed = j % 4 >= 2;
        w.extra = j % 3 != 0;
        w.bend = j % 3 == 2 ? 50. : 0.;
        w.shift = j % 5 == 4 ? 0.1 : 0.;
        model::Obstdat a = obstacle(p.wall(ilink, w));
        constant(a, 0.5F);
        const int lrefdiff = (j / 2) % 2;
        const int lrfrd = (j / 4) % 2;
        reflection(a, j % 3 == 0 ? 0.8F : 0.5F, lrefdiff, j % 2 == 0 ? 2.F : 6.F, lrfrd);
        if (j % 7 == 3) {
            freeboard(a, 0.4F, 1.F, 1.5F, false);
        }
        // Reflection of the bound infragravity spectrum needs both LSRFB
        // and NTF.
        const int mode = (j / 5) % 4;
        p.m().swcomm3.lsrfb = mode == 1 || mode == 2;
        p.m().swaniem.ntf = mode == 1 || mode == 3 ? 3 : (mode == 2 ? 0 : -9);
        p.obstacles() = {a};
        const Outcome out = p.run(ilink == 1 ? std::array<int, 2>{1, 0} : std::array<int, 2>{0, 1});
        expect(out, "reflection", k++);
        reflected += out.reflected ? 1 : 0;
    }
    EXPECT_EQ(reflected, 40);

    // A quay that is shallower than grid point 1 across link 1 does not
    // reflect; across link 2 it is deeper and does. It transmits nothing,
    // so that any reflection at the shallower quay would not exceed one in
    // total.
    p.dep2(1) = 5.F;
    p.dep2(2) = 3.F;
    p.dep2(3) = 8.F;
    for (int ilink = 1; ilink <= 2; ++ilink) {
        model::Obstdat a = obstacle(p.wall(ilink, Wall{}));
        constant(a, 0.F);
        reflection(a, 0.8F);
        freeboard(a, 0.4F, 1.F, 1.5F, true);
        p.obstacles() = {a};
        const Outcome out = p.run(ilink == 1 ? std::array<int, 2>{1, 0} : std::array<int, 2>{0, 1});
        expect(out, "quay", k++);
        EXPECT_EQ(out.reflected, ilink == 2);
    }
}

TEST(Swtrcf, Misses) {
    int k = 0;
    // Land at grid point 1, and at its neighbour across link 1.
    for (int land = 0; land < 2; ++land) {
        Layout layout;
        layout.land1 = land == 0;
        layout.land[0] = land == 1;
        Point p(24, 6, 9, layout);
        model::Obstdat a = obstacle(p.wall(1, Wall{}));
        model::Obstdat b = obstacle(p.wall(2, Wall{}));
        for (model::Obstdat* o : {&a, &b}) {
            constant(*o, 0.4F);
            reflection(*o, 0.6F);
            p.fig(*o, Fig{});
        }
        p.obstacles() = {a, b};
        const Outcome out = p.run({1, 2});
        expect(out, "land", k++);
        EXPECT_EQ(out.reflected, land == 1);
        p.obstacles() = {a};
        const Outcome one = p.run({1, 0});
        expect(one, "land, link 1", k++);
        EXPECT_FALSE(one.reflected);
    }
    // Sides that miss the link, beyond its end or beside it, sides across
    // the other link, and a single corner.
    Point p(24, 6, 11);
    const std::vector<std::vector<std::array<float, 2>>> walls{
        p.wall(1, Wall{90., 0.8}),
        p.wall(1, Wall{30., -0.8, true}),
        p.wall(1, Wall{60., 0., false, true, 0., 1.5, 3.}),
        p.wall(1, Wall{120., 0.2, true, true, 45., 1.5, -3.}),
        p.wall(2, Wall{}),
        {p.wall(1, Wall{}).front()},
    };
    for (const auto& corners : walls) {
        model::Obstdat a = obstacle(corners);
        constant(a, 0.4F);
        reflection(a, 0.6F);
        p.fig(a, Fig{});
        p.obstacles() = {a};
        const Outcome out = p.run({1, 0});
        expect(out, "misses", k++);
        EXPECT_FALSE(out.reflected) << "case " << k;
    }
}

TEST(Swtrcf, InfragravityEnergy) {
    Point p(36, 10, 13);
    std::uniform_real_distribution<double> angle(10., 170.);
    std::uniform_real_distribution<float> direction(0.F, 360.F);
    const std::array<float, 7> spreads{0.F, 1.5F, 6.F, 11.9F, 12.F, 30.F, 3.F};
    int k = 0;
    int radiated = 0;
    for (int j = 0; j < 56; ++j) {
        const int ilink = 1 + (j % 2);
        Wall w;
        w.phi = j < 18 ? 10. * (j % 18 + 1) - 5. : angle(p.rng());
        w.reversed = (j / 2) % 2 == 1;
        w.extra = j % 5 == 0;
        model::Obstdat a = obstacle(p.wall(ilink, w));
        constant(a, 0.3F);
        Fig f;
        f.ms = spreads.at(static_cast<std::size_t>(j % 7));
        f.dss = j % 11 == 5 ? -999.F : direction(p.rng());
        // A NaN sea-swell direction, which the bounds MAX(SSTH,-0.5*PI+BNORM)
        // and MIN(SSTH,0.5*PI+BNORM) replace.
        if (j % 11 == 7) {
            f.dss = differential::kNaN;
        }
        f.hss = 0.5F + (0.1F * static_cast<float>(j % 13));
        f.tss = 6.F + (0.5F * static_cast<float>(j % 9));
        p.fig(a, f);
        if (j % 6 == 1) {
            reflection(a, 0.7F, 1, 3.F);
        } else if (j % 6 == 4) {
            // A reflection coefficient without reflection switched on.
            a.rfcoef(1) = 0.45F;
        }
        auto& c2 = p.m().swcomm2;
        c2.varhss = j % 3 == 1;
        c2.vartss = j % 4 == 2;
        c2.vardss = j % 5 == 3;
        p.dss2(1) = j % 10 == 3 ? -999.F : direction(p.rng());
        p.m().swcomm3.bnaut = j % 8 >= 4;
        p.obstacles() = {a};
        const Outcome out = p.run(ilink == 1 ? std::array<int, 2>{1, 0} : std::array<int, 2>{0, 1});
        expect(out, "infragravity", k++);
        radiated += out.reflected ? 1 : 0;
    }
    EXPECT_GT(radiated, 20);
    EXPECT_LT(radiated, 56);

    // Sides along the grid lines, whose X or Y extent is zero.
    for (const double phi : {90., 270.}) {
        for (int ilink = 1; ilink <= 2; ++ilink) {
            model::Obstdat a = obstacle(p.wall(ilink, Wall{phi}));
            constant(a, 0.3F);
            p.fig(a, Fig{});
            p.obstacles() = {a};
            const Outcome out =
                p.run(ilink == 1 ? std::array<int, 2>{1, 0} : std::array<int, 2>{0, 1});
            expect(out, "grid line", k++);
        }
    }

    // Bins switched on in part, or not at all.
    std::bernoulli_distribution half(0.5);
    for (int sweep = 0; sweep < 2; ++sweep) {
        std::vector<int> anybin(p.bins());
        for (int& on : anybin) {
            on = sweep == 0 && half(p.rng()) ? 1 : 0;
        }
        for (const bool reversed : {false, true}) {
            model::Obstdat a = obstacle(p.wall(1, Wall{65., 0., reversed}));
            constant(a, 0.3F);
            reflection(a, 0.6F);
            p.fig(a, Fig{});
            p.obstacles() = {a};
            const Outcome out = p.run({1, 0}, anybin);
            expect(out, "bins", k++);
            EXPECT_EQ(out.reflected, sweep == 0);
        }
    }
}

TEST(Swtrcf, Grids) {
    std::vector<Layout> layouts;
    for (const std::array<int, 2>& s :
         std::array<std::array<int, 2>, 4>{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}}) {
        Layout l;
        l.sx = s[0];
        l.sy = s[1];
        layouts.push_back(l);
    }
    for (const double alpha : {0.6, -2.1, 3.}) {
        Layout l;
        l.alpha = alpha;
        layouts.push_back(l);
    }
    Layout curvilinear;
    curvilinear.optg = 3;
    curvilinear.curvilinear = true;
    curvilinear.sx = 1;
    layouts.push_back(curvilinear);
    int k = 0;
    int reflected = 0;
    for (std::size_t n = 0; n < layouts.size(); ++n) {
        const auto seed = static_cast<std::uint32_t>(17 + n);
        Point p =
            n % 2 == 0 ? Point(36, 8, seed, layouts[n]) : Point(24, 8, seed, layouts[n], 200.F);
        for (const double phi : {40., 95., 150.}) {
            model::Obstdat a = obstacle(p.wall(1, Wall{phi}));
            model::Obstdat b = obstacle(p.wall(2, Wall{180. - phi, 0., true}));
            for (model::Obstdat* o : {&a, &b}) {
                constant(*o, 0.4F);
                reflection(*o, 0.7F, static_cast<int>(n % 2));
                p.fig(*o, Fig{0.02F, 2.F, 10.F, static_cast<float>(phi) * 2.F, 4.F});
            }
            p.obstacles() = {a, b};
            const Outcome out = p.run({1, 2});
            expect(out, "grids", k++);
            reflected += out.reflected ? 1 : 0;
        }
    }
    EXPECT_EQ(reflected, k);
}

}  // namespace
}  // namespace barracuda::swan
