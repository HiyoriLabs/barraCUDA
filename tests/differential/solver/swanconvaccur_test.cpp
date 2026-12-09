// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanConvAccur against the reference: four iterations from the start that
// SwanCompUnstruc makes (wave heights and periods zero), or from an earlier
// iteration's, near this one's, with NaN or infinite values at some active
// vertices, on random grids with an island or numbered at random; with
// SWAN's ACCUR settings, tighter and looser ones, and a zero DREL or zero
// overall accuracies where NaN reaches the MAX of the accuracies. Dry
// vertices are inactive, boundary vertices keep their spectra and count as
// any other, and the interior ones hold JONSWAP-like spectra whose noise
// halves each iteration, from sizes that let some converge at once and
// others not at all, or that stay empty, turn negative every other
// iteration, or become infinite or NaN. Test points on active and dry
// vertices, one twice and two off the grid, with the trace; and a grid all
// dry, which leaves ACCUR as it was.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "solver/swanconvaccur.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/sides.hpp"

extern "C" void swanconvaccur_(float* accur, float* hscurr, float* tmcurr, float* delhs,
                               float* deltm, const int* xytst, const float* spcsig,
                               const float* ac2);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

constexpr int kMdc = 12;
constexpr int kMsc = 10;
constexpr std::size_t kBins = std::size_t{kMdc} * std::size_t{kMsc};
constexpr std::size_t kIterations = 4;

// How a vertex's spectrum behaves over the iterations.
enum class Kind : std::uint8_t { kOrdinary, kFixed, kEmpty, kFlipping, kInfinite, kNan };

// The state the first iteration starts from: SwanCompUnstruc's, or an
// earlier iteration's, with NaN or infinite values at some active vertices.
enum class Start : std::uint8_t { kFresh, kEarlier, kEarlierNan, kEarlierInf };

struct Accuracy {
    meshes::Spec spec{};
    unsigned seed = 1;
    // DREL, DHOVAL and DTOVAL: PNUMS(1), PNUMS(15) and PNUMS(16).
    float drel = 0.02F;
    float dhoval = 0.02F;
    float dtoval = 0.02F;
    Start start = Start::kFresh;
    // The shares of dry vertices, and of wet interior vertices whose spectra
    // misbehave.
    float dry = 0.2F;
    float odd = 0.3F;
    // The noise starts from 1E-6 up to 10^largest of the spectrum.
    float largest = -1.F;
    bool test_points = false;
    int itrace = 0;
};

// SWAN's spectral grid: kMsc relative frequencies from 0.04 to 1 Hz, spaced
// logarithmically, kMdc directions round the circle, and their FRINTF and
// DDIR.
struct Spectra {
    std::vector<float> spcsig;
    float frintf = 0.F;
    float ddir = 0.F;
};

Spectra spectral_grid() {
    Spectra s;
    const double slow = 2. * std::numbers::pi * 0.04;
    const double shig = 2. * std::numbers::pi * 1.;
    const double frintf = std::log(shig / slow) / static_cast<double>(kMsc - 1);
    s.frintf = static_cast<float>(frintf);
    s.ddir = static_cast<float>((2. * std::numbers::pi) / static_cast<double>(kMdc));
    s.spcsig.resize(static_cast<std::size_t>(kMsc));
    for (std::size_t is = 0; is < s.spcsig.size(); ++is) {
        s.spcsig[is] = static_cast<float>(slow * std::exp(static_cast<double>(is) * frintf));
    }
    return s;
}

// A JONSWAP-like action density, with its significant wave height and mean
// period.
struct Spectrum {
    std::vector<float> ac2;
    double hs = 0.;
    double tm = 0.;
};

// The spectrum of wave height hs peaking at fp Hz, spread as cos² round dir.
Spectrum jonswap(const Spectra& s, double hs, double fp, double dir) {
    std::vector<double> density(kBins);
    double m0 = 0.;
    double m1 = 0.;
    for (std::size_t is = 0; is < static_cast<std::size_t>(kMsc); ++is) {
        const auto sig = static_cast<double>(s.spcsig[is]);
        const double f = sig / (2. * std::numbers::pi);
        const double width = f <= fp ? 0.07 : 0.09;
        const double r = std::exp(-((f - fp) * (f - fp)) / (2. * width * width * fp * fp));
        const double e =
            std::pow(f, -5.) * std::exp(-1.25 * std::pow(fp / f, 4.)) * std::pow(3.3, r);
        for (std::size_t id = 0; id < static_cast<std::size_t>(kMdc); ++id) {
            const double theta = (static_cast<double>(id) + 0.5) * static_cast<double>(s.ddir);
            const double spread = std::cos(theta - dir);
            const double n = spread > 0. ? (e * spread * spread) / sig : 0.;
            density[id + (is * static_cast<std::size_t>(kMdc))] = n;
            m0 += sig * sig * n;
            m1 += sig * sig * sig * n;
        }
    }
    const double scale = ((hs / 4.) * (hs / 4.)) /
                         (m0 * static_cast<double>(s.frintf) * static_cast<double>(s.ddir));
    Spectrum out;
    out.ac2.resize(kBins);
    for (std::size_t b = 0; b < kBins; ++b) {
        out.ac2[b] = static_cast<float>(density[b] * scale);
    }
    out.hs = hs;
    out.tm = (2. * std::numbers::pi * m0) / m1;
    return out;
}

// The vertex's action density at iteration it: base with noise whose size
// halves each iteration, from variation.
void spectrum(std::mt19937& rng, Kind kind, int it, float variation, const std::vector<float>& base,
              float* ac2) {
    std::uniform_real_distribution<float> noise(-1.F, 1.F);
    const float size = kind == Kind::kFixed ? 0.F : variation * std::ldexp(1.F, -it);
    for (std::size_t b = 0; b < kBins; ++b) {
        ac2[b] = base[b] * (1.F + (size * noise(rng)));
    }
    if (kind == Kind::kEmpty) {
        std::fill(ac2, ac2 + kBins, 0.F);
    } else if (kind == Kind::kFlipping && it % 2 == 1) {
        for (std::size_t b = 0; b < kBins; ++b) {
            ac2[b] = -ac2[b];
        }
    } else if (kind == Kind::kInfinite && it >= 1) {
        ac2[40] = std::numeric_limits<float>::infinity();
    } else if (kind == Kind::kNan && it == 2) {
        ac2[41] = differential::kNaN;
    }
}

// The arrays SwanConvAccur updates, and ACCUR.
struct Fields {
    std::vector<float> hscurr;
    std::vector<float> tmcurr;
    std::vector<float> delhs;
    std::vector<float> deltm;
    float accur = 0.F;
};

struct Inputs {
    Fields start;
    std::vector<std::vector<float>> ac2;
    std::vector<float> spcsig;
    std::vector<int> xytst;
};

// The modules and inputs both sides start from.
void prepare(const Accuracy& a, model::Modules& m, Inputs& in) {
    m = differential::sides::swan_defaults();
    const meshes::Mesh mesh = meshes::mesh(a.spec);
    meshes::load(m, mesh, a.spec.generator);
    meshes::reference_topology(m);
    // What the reference wrote while preparing went to init/; the sides
    // write to their own directories.
    (void)differential::io::reference_close(differential::sides::kPrintUnit);

    const Spectra s = spectral_grid();
    auto& c3 = m.swcomm3;
    c3.mdc = kMdc;
    c3.msc = kMsc;
    c3.frintf = s.frintf;
    c3.ddir = s.ddir;
    c3.pnums(1) = a.drel;
    c3.pnums(15) = a.dhoval;
    c3.pnums(16) = a.dtoval;
    c3.pnums(21) = 0.F;
    m.ocpcomm4.itrace = a.itrace;
    m.ocpcomm4.ltrace = a.itrace > 0;
    in.spcsig = s.spcsig;

    const int nverts = m.swangriddata.nverts;
    const auto n = static_cast<std::size_t>(nverts);
    auto& vert = m.swangridobjects.gridobject.vert_grid;
    std::mt19937 rng(a.seed);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> wobble(-1.F, 1.F);
    const std::vector<Kind> odd = {Kind::kEmpty, Kind::kFlipping, Kind::kInfinite, Kind::kNan};
    std::vector<Kind> kind(n);
    std::vector<float> variation(n);
    std::vector<Spectrum> base(n);
    for (std::size_t k = 0; k < n; ++k) {
        // Dry vertices are inactive; the boundary's spectra stay as given.
        vert(static_cast<int>(k) + 1).active = unit(rng) >= a.dry;
        if (mesh.marker[k] != 0) {
            kind[k] = Kind::kFixed;
        } else if (unit(rng) < a.odd) {
            kind[k] = odd[static_cast<std::size_t>(unit(rng) * 3.99F)];
        } else {
            kind[k] = Kind::kOrdinary;
        }
        variation[k] = std::pow(10.F, -6.F + ((a.largest + 6.F) * unit(rng)));
        const double hs = 0.3 + (2.7 * static_cast<double>(unit(rng)));
        const double fp = 0.06 + (0.24 * static_cast<double>(unit(rng)));
        const double dir = 2. * std::numbers::pi * static_cast<double>(unit(rng));
        base[k] = jonswap(s, hs, fp, dir);
    }

    in.ac2.assign(kIterations, std::vector<float>(kBins * n));
    for (std::size_t it = 0; it < kIterations; ++it) {
        for (std::size_t k = 0; k < n; ++k) {
            spectrum(rng, kind[k], static_cast<int>(it), variation[k], base[k].ac2,
                     &in.ac2[it][k * kBins]);
        }
    }

    // The last iteration's wave heights and periods, within 3 % of this
    // one's; DELHS and DELTM hold what COMPDA held.
    Fields& f = in.start;
    f.hscurr.assign(n, 0.F);
    f.tmcurr.assign(n, 0.F);
    f.delhs.assign(n, 5.F);
    f.deltm.assign(n, 5.F);
    f.accur = 0.F;
    if (a.start != Start::kFresh) {
        for (std::size_t k = 0; k < n; ++k) {
            f.hscurr[k] = static_cast<float>(base[k].hs) * (1.F + (0.03F * wobble(rng)));
            f.tmcurr[k] = static_cast<float>(base[k].tm) * (1.F + (0.03F * wobble(rng)));
        }
    }
    // At every fifth active vertex NaN or infinity, which the means then
    // take.
    if (a.start == Start::kEarlierNan || a.start == Start::kEarlierInf) {
        const float odd_value = a.start == Start::kEarlierNan
                                    ? differential::kNaN
                                    : std::numeric_limits<float>::infinity();
        int active = 0;
        for (std::size_t k = 0; k < n; ++k) {
            if (vert(static_cast<int>(k) + 1).active) {
                if (active % 5 == 0) {
                    f.hscurr[k] = odd_value;
                    f.tmcurr[k] = odd_value;
                }
                ++active;
            }
        }
    }

    // The test points: the first active interior and boundary vertices, the
    // first dry one, the first again, and two that are not on the grid.
    in.xytst.clear();
    if (a.test_points) {
        int interior = 0;
        int boundary = 0;
        int inactive = 0;
        for (int i = nverts; i >= 1; --i) {
            const bool wet = vert(i).active;
            const bool edge = mesh.marker[static_cast<std::size_t>(i - 1)] != 0;
            if (wet && !edge) {
                interior = i;
            } else if (wet) {
                boundary = i;
            } else {
                inactive = i;
            }
        }
        in.xytst = {interior, boundary, inactive, interior, 0, nverts + 3};
    }
    m.swcomm4.nptst = static_cast<int>(in.xytst.size());
    if (in.xytst.empty()) {
        in.xytst.push_back(0);
    }
}

// What differs between the port's and the reference's results of iteration
// it.
std::string differing(std::size_t it, const Fields& port, const Fields& ref) {
    std::string out;
    const auto check = [&out, it](const char* what, const std::vector<float>& p,
                                  const std::vector<float>& r) {
        const std::string found = differential::mismatches<float>(p, r);
        if (!found.empty()) {
            out += "iteration " + std::to_string(it) + " " + what + ": " + found + "\n";
        }
    };
    check("hscurr", port.hscurr, ref.hscurr);
    check("tmcurr", port.tmcurr, ref.tmcurr);
    check("delhs", port.delhs, ref.delhs);
    check("deltm", port.deltm, ref.deltm);
    check("accur", std::vector<float>{port.accur}, std::vector<float>{ref.accur});
    return out;
}

std::string compare(const std::string& name, const Accuracy& a) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Inputs in;
    std::vector<Fields> port_fields;
    std::vector<Fields> ref_fields;
    differential::sides::Case c;
    c.setup = [&] { prepare(a, m, in); };
    c.reference = [&] {
        differential::store(m);
        Fields f = in.start;
        for (std::size_t it = 0; it < kIterations; ++it) {
            swanconvaccur_(&f.accur, f.hscurr.data(), f.tmcurr.data(), f.delhs.data(),
                           f.deltm.data(), in.xytst.data(), in.spcsig.data(), in.ac2[it].data());
            ref_fields.push_back(f);
            // as SwanCompUnstruc sets it after the first iteration
            if (it == 0) {
                f.accur = -9999.F;
            }
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        Fields f = in.start;
        for (std::size_t it = 0; it < kIterations; ++it) {
            swanconvaccur(port_after, io, f.accur, f.hscurr.data(), f.tmcurr.data(), f.delhs.data(),
                          f.deltm.data(), in.xytst.data(), in.spcsig.data(), in.ac2[it].data());
            port_fields.push_back(f);
            if (it == 0) {
                f.accur = -9999.F;
            }
        }
    };
    c.differences = [&] {
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (port_fields.size() != ref_fields.size()) {
            return out + "iterations differ\n";
        }
        for (std::size_t it = 0; it < ref_fields.size(); ++it) {
            out += differing(it, port_fields[it], ref_fields[it]);
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

// A grid with an island, and one numbered at random.
const meshes::Spec kIsland{.nx = 7, .ny = 6, .jitter = 0.3F, .seed = 21, .holes = {{2, 4, 2, 4}}};
const meshes::Spec kShuffled{.nx = 8, .ny = 5, .seed = 22, .shuffled = true};

TEST(SwanConvAccur, Starts) {
    EXPECT_EQ(compare("fresh", {.spec = kIsland, .seed = 1}), "");
    EXPECT_EQ(compare("earlier", {.spec = kIsland, .seed = 2, .start = Start::kEarlier}), "");
    EXPECT_EQ(compare("shuffled", {.spec = kShuffled, .seed = 3, .start = Start::kEarlier}), "");
    // NaN in the means and so in the overall accuracies, which MAX passes
    // over for the relative ones; NaN heights and periods, which MAX(1.E-20,
    // ...) drops.
    EXPECT_EQ(compare("earlier-nan", {.spec = kIsland, .seed = 4, .start = Start::kEarlierNan}),
              "");
    // Infinite means, within whose overall accuracies every finite change
    // lies.
    EXPECT_EQ(compare("earlier-inf", {.spec = kIsland, .seed = 5, .start = Start::kEarlierInf}),
              "");
}

TEST(SwanConvAccur, Settings) {
    // Tight, with noise up to the spectrum's size: few converge.
    EXPECT_EQ(compare("tight", {.spec = kShuffled,
                                .seed = 6,
                                .drel = 1.E-4F,
                                .dhoval = 1.E-4F,
                                .dtoval = 1.E-4F,
                                .start = Start::kEarlier,
                                .largest = 0.F}),
              "");
    // Loose, with little noise: nearly all converge.
    EXPECT_EQ(compare("loose", {.spec = kIsland,
                                .seed = 7,
                                .drel = 0.3F,
                                .dhoval = 0.3F,
                                .dtoval = 0.3F,
                                .largest = -3.F}),
              "");
    // No noise but in the spectra that misbehave.
    EXPECT_EQ(compare("still", {.spec = kIsland, .seed = 8, .largest = -7.F}), "");
    // A zero DREL: the relative accuracy is NaN at the infinite heights and
    // periods, and MAX takes it.
    EXPECT_EQ(
        compare(
            "zero-drel",
            {.spec = kIsland, .seed = 9, .drel = 0.F, .start = Start::kEarlierInf, .odd = 0.6F}),
        "");
    // Zero overall accuracies, NaN with the infinite means, which MAX passes
    // over.
    EXPECT_EQ(compare("zero-overall", {.spec = kShuffled,
                                       .seed = 10,
                                       .dhoval = 0.F,
                                       .dtoval = 0.F,
                                       .start = Start::kEarlierInf,
                                       .odd = 0.6F}),
              "");
}

TEST(SwanConvAccur, TestPoints) {
    EXPECT_EQ(compare("points", {.spec = kIsland,
                                 .seed = 11,
                                 .start = Start::kEarlier,
                                 .test_points = true,
                                 .itrace = 1}),
              "");
    // From SwanCompUnstruc's start, where the means are zero.
    EXPECT_EQ(compare("points-fresh", {.spec = kShuffled, .seed = 12, .test_points = true}), "");
}

TEST(SwanConvAccur, AllDry) {
    EXPECT_EQ(compare("dry", {.spec = kIsland, .seed = 13, .dry = 1.F}), "");
}

}  // namespace
}  // namespace barracuda::swan
