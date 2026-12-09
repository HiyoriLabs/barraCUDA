// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RESPEC against the reference: 1-D spectra with every direction and
// spreading convention, 2-D spectra from 72 directions to SWAN's 36 in
// every file layout (free format, WAVEWATCH III formatted and unformatted,
// WAM unformatted) and both direction orders, exception values, files
// whose highest frequency is below SWAN's, consecutive spectra in one file,
// the test output, and every END= and ERR= branch.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "boundary/respec.hpp"
#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void respec_(const char* btype, const int* ndsd, int* bfiled, const int* unform,
                        const int* dorder, const float* spcsig, const float* spcdir,
                        const float* bspfrq, const float* bspdir, float* lspec, const float* ufac,
                        int* ierr, std::size_t btype_len);

namespace barracuda::swan {
namespace {

constexpr int kUnit = 41;
constexpr int kTestUnit = 34;
constexpr const char* kFile = "bnd.sp";
constexpr int kMdc = 36;
constexpr int kMsc = 24;

struct Spectrum {
    std::string btype = "SWNT";
    bool unform = false;
    int dorder = 1;
    int nang = 72;
    int nfre = 20;
    // The file's frequencies are 0.04 Hz times powers of this.
    float frequency_ratio = 1.12F;
    int exception = -99;
    // BFILED(18) and BFILED(19).
    int direction_convention = 1;
    int spreading_convention = 1;
    float ufac = 0.159F;
    int itest = 0;
    // Spectra read, one call each.
    int calls = 1;
    // The data file.
    std::string data;
};

// A spectrum peaked at 0.1 Hz and 40 degrees, with cos^4 spreading.
float density(int ifre, int iang, int nang, float ratio) {
    const double f = 0.04 * std::pow(static_cast<double>(ratio), ifre - 1);
    const double fp = 0.1 / f;
    const double ef = 0.01 * std::pow(fp, 5) * std::exp(-1.25 * std::pow(fp, 4));
    const double theta = 2. * M_PI * (iang - 1) / nang;
    const double c = std::cos(theta - 0.7);
    return static_cast<float>(c > 0. ? ef * c * c * c * c : 0.);
}

// The values of a 2-D spectrum, directions running fastest, or frequencies
// when by_frequency is set; every eleventh value is the exception value.
std::vector<float> values(const Spectrum& s, bool by_frequency, int shift = 0) {
    std::vector<float> v;
    const int outer = by_frequency ? s.nang : s.nfre;
    const int inner = by_frequency ? s.nfre : s.nang;
    for (int o = 1; o <= outer; ++o) {
        for (int i = 1; i <= inner; ++i) {
            const int ifre = by_frequency ? i : o;
            const int iang = by_frequency ? o : i;
            const int dir = s.dorder < 0 ? s.nang + 1 - iang : iang;
            const bool exception = ((ifre * 7) + (iang * 3) + shift) % 11 == 0;
            v.push_back(exception ? static_cast<float>(s.exception)
                                  : density(ifre, dir, s.nang, s.frequency_ratio));
        }
    }
    return v;
}

std::string free_format(const std::vector<float>& v, std::size_t per_line) {
    std::string text;
    std::array<char, 32> item{};
    for (std::size_t i = 0; i < v.size(); ++i) {
        (void)std::snprintf(item.data(), item.size(), "%.6e", static_cast<double>(v[i]));
        text += item.data();
        text += (i + 1) % per_line == 0 || i + 1 == v.size() ? "\n" : " ";
    }
    return text;
}

// FORMAT (7E11.3). With without_point, every fifth field has no decimal
// point, which the format's three decimals then supply.
std::string ww3_format(const std::vector<float>& v, bool without_point = false) {
    std::string text;
    std::array<char, 32> item{};
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (without_point && i % 5 == 0) {
            (void)std::snprintf(item.data(), item.size(), "%11ld",
                                std::lround(static_cast<double>(v[i]) * 1.e5));
        } else {
            (void)std::snprintf(item.data(), item.size(), "%11.3E", static_cast<double>(v[i]));
        }
        text += item.data();
        if ((i + 1) % 7 == 0 || i + 1 == v.size()) {
            text += "\n";
        }
    }
    return text;
}

// A sequential unformatted record as gfortran writes it.
std::string record(const std::vector<float>& v) {
    const auto length = static_cast<std::uint32_t>(v.size() * sizeof(float));
    std::string bytes(sizeof length, '\0');
    std::memcpy(bytes.data(), &length, sizeof length);
    const std::size_t at = bytes.size();
    bytes.resize(at + length);
    std::memcpy(bytes.data() + at, v.data(), length);
    bytes.append(reinterpret_cast<const char*>(&length), sizeof length);
    return bytes;
}

// One line "ETOT ADEG DD" per frequency.
std::string one_dimensional(const std::vector<std::array<float, 3>>& lines) {
    std::string text;
    std::array<char, 96> line{};
    for (const auto& [etot, adeg, dd] : lines) {
        (void)std::snprintf(line.data(), line.size(), "%.6e %.3f %.3f\n", static_cast<double>(etot),
                            static_cast<double>(adeg), static_cast<double>(dd));
        text += line.data();
    }
    return text;
}

std::string compare(const std::string& name, const Spectrum& s) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> spcsig(kMsc);
    std::vector<float> spcdir(static_cast<std::size_t>(kMdc) * 6);
    std::vector<float> bspfrq(static_cast<std::size_t>(std::max(s.nfre, 1)));
    std::vector<float> bspdir(static_cast<std::size_t>(std::max(s.nang, 1)));
    std::vector<int> bfiled(20, 0);
    const std::size_t lspec_size = static_cast<std::size_t>(kMdc) * kMsc;
    std::vector<float> lspec_port(lspec_size * static_cast<std::size_t>(s.calls), 7.F);
    std::vector<float> lspec_ref = lspec_port;
    std::vector<int> ierr_port(static_cast<std::size_t>(s.calls), 5);
    std::vector<int> ierr_ref = ierr_port;
    std::vector<int> bfiled_ref;
    const fortran::OpenSpec open{.unit = kUnit,
                                 .file = kFile,
                                 .status = "OLD",
                                 .form = s.unform ? "UNFORMATTED" : "FORMATTED"};

    differential::sides::Case c;
    c.files[kFile] = s.data;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        model::Swcomm3& c3 = m.swcomm3;
        c3.mdc = kMdc;
        c3.msc = kMsc;
        c3.ddir = c3.pi2 / static_cast<float>(kMdc);
        m.ocpcomm4.itest = s.itest;
        // Apart from the print file, to tell the two apart.
        m.ocpcomm4.prtest = kTestUnit;
        for (int id = 1; id <= kMdc; ++id) {
            const float dir = (static_cast<float>(id) - 0.5F) * c3.ddir;
            const auto at = [&](int column) {
                return static_cast<std::size_t>(((column - 1) * kMdc) + id - 1);
            };
            spcdir[at(1)] = dir;
            spcdir[at(2)] = std::cos(dir);
            spcdir[at(3)] = std::sin(dir);
            spcdir[at(4)] = spcdir[at(2)] * spcdir[at(2)];
            spcdir[at(5)] = spcdir[at(2)] * spcdir[at(3)];
            spcdir[at(6)] = spcdir[at(3)] * spcdir[at(3)];
        }
        float sigma = c3.pi2 * 0.05F;
        for (float& value : spcsig) {
            value = sigma;
            sigma = sigma * 1.1F;
        }
        float frequency = c3.pi2 * 0.04F;
        for (int ifre = 0; ifre < s.nfre; ++ifre) {
            bspfrq[static_cast<std::size_t>(ifre)] = frequency;
            frequency = frequency * s.frequency_ratio;
        }
        for (int iang = 0; iang < s.nang; ++iang) {
            bspdir[static_cast<std::size_t>(iang)] =
                c3.pi2 * static_cast<float>(iang) / static_cast<float>(s.nang);
        }
        bfiled[9] = s.nang;
        bfiled[10] = s.exception;
        bfiled[11] = s.nfre;
        bfiled[17] = s.direction_convention;
        bfiled[18] = s.spreading_convention;
    };
    const fortran::Character<4> btype(s.btype);
    c.reference = [&] {
        differential::store(m);
        const differential::io::Result opened = differential::io::reference_open(open);
        ASSERT_EQ(opened.iostat, 0);
        bfiled_ref = bfiled;
        const int ndsd = kUnit;
        const int unform = s.unform ? 1 : 0;
        for (int call = 0; call < s.calls; ++call) {
            respec_(btype.data(), &ndsd, bfiled_ref.data(), &unform, &s.dorder, spcsig.data(),
                    spcdir.data(), bspfrq.data(), bspdir.data(),
                    &lspec_ref[lspec_size * static_cast<std::size_t>(call)], &s.ufac,
                    &ierr_ref[static_cast<std::size_t>(call)], 4);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        ASSERT_EQ(io.open(open), 0);
        for (int call = 0; call < s.calls; ++call) {
            respec(port_after, io, btype, kUnit, bfiled.data(), s.unform, s.dorder, spcsig.data(),
                   spcdir.data(), bspfrq.data(), bspdir.data(),
                   &lspec_port[lspec_size * static_cast<std::size_t>(call)], s.ufac,
                   ierr_port[static_cast<std::size_t>(call)]);
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string lspec = differential::mismatches<float>(lspec_port, lspec_ref);
        if (!lspec.empty()) {
            report += "LSPEC: " + lspec + "\n";
        }
        const std::string ierr = differential::mismatches<int>(ierr_port, ierr_ref);
        if (!ierr.empty()) {
            report += "IERR: " + ierr + "\n";
        }
        if (bfiled_ref != bfiled) {
            report += "BFILED changed\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

// Every spreading branch: DD above 23, above 17, at most 17, and zero. The
// directions are ADEG, or spread over the circle.
std::vector<std::array<float, 3>> spreads(int nfre, const std::vector<float>& dd, int exception,
                                          const std::vector<float>& adeg = {}) {
    std::vector<std::array<float, 3>> lines;
    for (int ifre = 1; ifre <= nfre; ++ifre) {
        const float etot = ifre == 4 ? static_cast<float>(exception)
                                     : 0.002F * static_cast<float>(1 + ((ifre * 5) % 9));
        const float direction = adeg.empty() ? static_cast<float>((ifre * 7919) % 36000) / 100.F
                                             : adeg[static_cast<std::size_t>(ifre) % adeg.size()];
        lines.push_back({etot, direction, dd[static_cast<std::size_t>(ifre) % dd.size()]});
    }
    return lines;
}

TEST(Respec, OneDimensional) {
    Spectrum s;
    s.nang = 0;
    s.nfre = 12;
    s.data = one_dimensional(spreads(s.nfre, {30.F, 20.F, 10.F, 0.F, 23.F, 17.F}, s.exception));
    EXPECT_EQ(compare("cartesian-degrees", s), "");
    // A NaN spread, which MAX(FAC*DSPR**(-2)-2.,1.) drops; the file holds
    // "nan", which both runtimes read as the same NaN.
    s.data = one_dimensional(
        spreads(s.nfre, {30.F, std::numeric_limits<float>::quiet_NaN(), 10.F}, s.exception));
    EXPECT_EQ(compare("cartesian-degrees-nan", s), "");
    s.direction_convention = 2;
    s.itest = 80;
    EXPECT_EQ(compare("nautical-degrees", s), "");
    // Directions for which 180+DNORTH-ADEG rounds otherwise than
    // 180+(DNORTH-ADEG).
    s.itest = 0;
    s.data = one_dimensional(spreads(s.nfre, {30.F, 20.F, 10.F}, s.exception,
                                     {0.381F, 0.433F, 0.519F, 1.782F, 1.834F, 2.993F, 0.554F}));
    EXPECT_EQ(compare("nautical-rounding", s), "");
    s.data = one_dimensional(spreads(s.nfre, {30.F, 20.F, 10.F, 0.F, 23.F, 17.F}, s.exception));
    s.spreading_convention = 2;
    s.itest = 20;
    s.data = one_dimensional(spreads(s.nfre, {2.F, 15.F, 4.5F, 10.F, 0.5F, 60.F}, s.exception));
    EXPECT_EQ(compare("nautical-power", s), "");
    s.direction_convention = 1;
    s.itest = 60;
    s.frequency_ratio = 1.4F;
    EXPECT_EQ(compare("cartesian-power", s), "");
}

TEST(Respec, FreeFormat) {
    Spectrum s;
    s.ufac = 0.4559F;
    s.data = free_format(values(s, false), 8);
    EXPECT_EQ(compare("increasing", s), "");
    s.dorder = -1;
    s.data = free_format(values(s, false), 5);
    EXPECT_EQ(compare("decreasing", s), "");
    s.nfre = 30;
    s.data = free_format(values(s, false), 72);
    EXPECT_EQ(compare("above-swan-frequencies", s), "");
}

TEST(Respec, ConsecutiveSpectra) {
    Spectrum s;
    s.calls = 3;
    s.data = free_format(values(s, false), 9) + free_format(values(s, false, 1), 9) +
             free_format(values(s, false, 2), 9);
    EXPECT_EQ(compare("free", s), "");
    s.unform = true;
    s.btype = "WAMW";
    s.data = record(values(s, false)) + record(values(s, false, 1)) + record(values(s, false, 2));
    EXPECT_EQ(compare("unformatted", s), "");
}

TEST(Respec, WaveWatchFormatted) {
    Spectrum s;
    s.btype = "WW3F";
    s.nang = 24;
    s.nfre = 25;
    s.data = ww3_format(values(s, true));
    EXPECT_EQ(compare("ww3f", s), "");
    s.data = ww3_format(values(s, true), true);
    EXPECT_EQ(compare("without-decimal-point", s), "");
}

TEST(Respec, Unformatted) {
    Spectrum s;
    s.unform = true;
    s.btype = "WW3U";
    s.data = record(values(s, true));
    EXPECT_EQ(compare("ww3u", s), "");
    s.btype = "WAMC";
    s.data = record(values(s, false));
    EXPECT_EQ(compare("wam", s), "");
    s.dorder = -1;
    s.data = record(values(s, false));
    EXPECT_EQ(compare("wam-decreasing", s), "");
}

TEST(Respec, TestOutput) {
    Spectrum s;
    s.nang = 8;
    s.nfre = 6;
    s.frequency_ratio = 1.5F;
    s.data = free_format(values(s, false), 8);
    for (const int itest : {60, 120, 140, 160}) {
        s.itest = itest;
        EXPECT_EQ(compare("itest" + std::to_string(itest), s), "");
    }
}

TEST(Respec, EndOfFile) {
    Spectrum one;
    one.nang = 0;
    one.nfre = 6;
    one.data = "";
    EXPECT_EQ(compare("1d-first-frequency", one), "");
    one.data = one_dimensional(spreads(3, {30.F}, one.exception));
    EXPECT_EQ(compare("1d-later-frequency", one), "");

    Spectrum two;
    two.data = free_format(values(two, false), 8);
    two.data.resize(two.data.size() / 2);
    two.data.resize(two.data.rfind('\n') + 1);
    EXPECT_EQ(compare("free", two), "");
    two.btype = "WW3F";
    two.data = ww3_format(values(two, true));
    two.data.resize(two.data.size() / 3);
    two.data.resize(two.data.rfind('\n') + 1);
    EXPECT_EQ(compare("ww3f", two), "");
    two.data = "";
    two.unform = true;
    two.btype = "WW3U";
    EXPECT_EQ(compare("ww3u", two), "");
    two.btype = "WAMW";
    EXPECT_EQ(compare("wam", two), "");
}

TEST(Respec, ReadError) {
    Spectrum one;
    one.nang = 0;
    one.nfre = 6;
    one.data = one_dimensional(spreads(2, {30.F}, one.exception)) + "0.01 abc 30.\n";
    EXPECT_EQ(compare("1d", one), "");

    Spectrum two;
    two.data = "0.1 0.2 0.3 x\n";
    EXPECT_EQ(compare("free", two), "");
    two.btype = "WW3F";
    two.data = "  1.000E-02  abcdefghij\n";
    EXPECT_EQ(compare("ww3f", two), "");
    two.unform = true;
    two.btype = "WW3U";
    two.data = record({1.F, 2.F, 3.F});
    EXPECT_EQ(compare("ww3u-short-record", two), "");
    two.btype = "WAMW";
    EXPECT_EQ(compare("wam-short-record", two), "");
}

}  // namespace
}  // namespace barracuda::swan
