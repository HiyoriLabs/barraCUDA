// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RBFILE against the reference, for one boundary file whose heading BCFILE
// has read:
// - stationary SWAN files with 2-D spectra (FACTOR, NODATA and ZERO) and
//   1-D ones, energy and variance densities, both direction orders;
// - nonstationary SWAN and TPAR files, read on over several time steps and
//   interpolated in time, until they are exhausted, and an exhausted file;
// - a series of files, with heading lines in each, and its end;
// - the WAM, WAVEWATCH III and other formats' headings;
// - a read error, an end of file inside a spectrum and inside the heading
//   of the next file of a series, a file of a series that does not exist,
//   an unknown code before a spectrum, and the test output.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "boundary/rbfile.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void rbfile_(const float* spcsig, const float* spcdir, int* bfiled, int* bsploc,
                        float* bspdir, float* bspfrq, float* bspecs, const int* xytst);

namespace barracuda::swan {
namespace {

constexpr int kData = 41;
constexpr int kList = 42;
constexpr int kTestUnit = 34;
constexpr const char* kDataFile = "bnd.sp2";
constexpr const char* kListFile = "bnd.lst";
constexpr int kMdc = 36;
constexpr int kMsc = 24;

// A boundary file as BCFILE leaves it: its BFILED, and its data from where
// BCFILE stopped reading.
struct Bnd {
    std::string btype = "SWNS";
    int istatf = 0;
    int ioptt = 1;
    int nbounc = 2;
    int nang = 36;
    int nfre = 20;
    int dorder = 1;
    int nhedf = 0;
    int nhedt = 0;
    int nheds = 1;
    // BFILED(17), (18) and (19): energy or variance densities, Cartesian or
    // nautical directions, spreading in degrees or as a power.
    int quantity = 2;
    int direction = 2;
    int spreading = 1;
    int exception = -99;
    bool unform = false;
    // A series: the list of names on unit NDSL, and the files.
    bool series = false;
    std::string list;
    std::map<std::string, std::string> files;
    std::string data;
    // TIMCO of each call.
    std::vector<double> times = {0.};
    int lwdate = 14;
    int itest = 0;
    // BFILED(1) before the first call.
    int status = -2;
};

// BTYPE as COPYCH packs it into BFILED(7).
int packed(const std::string& btype) {
    int value = 0;
    for (const char ch : btype) {
        value = (128 * value) + static_cast<unsigned char>(ch);
    }
    return value;
}

std::string compare(const std::string& label, const Bnd& b) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> spcsig(kMsc);
    std::vector<float> spcdir(static_cast<std::size_t>(kMdc) * 6);
    std::vector<int> bfiled_port(20, 0);
    std::vector<int> bsploc(static_cast<std::size_t>(b.nbounc));
    std::vector<float> bspfrq(static_cast<std::size_t>(std::max(b.nfre, 1)));
    std::vector<float> bspdir(static_cast<std::size_t>(std::max(b.nang, 1)));
    const std::size_t spectrum = static_cast<std::size_t>(kMdc) * kMsc;
    std::vector<float> bspecs_port(spectrum * static_cast<std::size_t>(b.nbounc) * 2);
    for (std::size_t i = 0; i < bspecs_port.size(); ++i) {
        bspecs_port[i] = 1.E-4F * static_cast<float>(1 + (i % 89));
    }
    std::vector<float> bspecs_ref = bspecs_port;
    const std::vector<int> xytst(2, 1);
    const fortran::OpenSpec data{.unit = kData,
                                 .file = kDataFile,
                                 .status = "OLD",
                                 .form = b.unform ? "UNFORMATTED" : "FORMATTED"};
    const fortran::OpenSpec list{.unit = kList, .file = kListFile, .status = "OLD"};

    bfiled_port[0] = b.status == -2 ? b.istatf : b.status;
    bfiled_port[1] = -999999999;
    bfiled_port[2] = -999999999;
    bfiled_port[3] = b.series ? kList : 0;
    bfiled_port[4] = kData;
    bfiled_port[5] = b.ioptt;
    bfiled_port[6] = packed(b.btype);
    bfiled_port[7] = b.nbounc;
    bfiled_port[8] = b.dorder;
    bfiled_port[9] = b.nang;
    bfiled_port[10] = b.exception;
    bfiled_port[11] = b.nfre;
    bfiled_port[13] = b.nhedf;
    bfiled_port[14] = b.nhedt;
    bfiled_port[15] = b.nheds;
    bfiled_port[16] = b.quantity;
    bfiled_port[17] = b.direction;
    bfiled_port[18] = b.spreading;
    std::vector<int> bfiled_ref = bfiled_port;
    for (int i = 0; i < b.nbounc; ++i) {
        bsploc[static_cast<std::size_t>(i)] = i + 1;
    }

    differential::sides::Case c;
    c.files = b.files;
    c.files[kDataFile] = b.data;
    c.files[kListFile] = b.list;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        model::Swcomm3& c3 = m.swcomm3;
        c3.mdc = kMdc;
        c3.msc = kMsc;
        c3.fulcir = true;
        c3.ddir = c3.pi2 / static_cast<float>(kMdc);
        c3.frintf = std::log(1.1F);
        m.swcomm2.nbspec = b.nbounc;
        m.swcomm2.lwdate = b.lwdate;
        m.ocpcomm4.itest = b.itest;
        m.ocpcomm4.prtest = kTestUnit;
        m.swcomm1.chtime = "20000101.000000";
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
        for (float& value : bspfrq) {
            value = frequency;
            frequency = frequency * 1.12F;
        }
        for (int iang = 0; iang < b.nang; ++iang) {
            bspdir[static_cast<std::size_t>(iang)] =
                c3.pi2 * static_cast<float>(iang) / static_cast<float>(b.nang);
        }
    };
    c.reference = [&] {
        differential::store(m);
        ASSERT_EQ(differential::io::reference_open(data).iostat, 0);
        if (b.series) {
            ASSERT_EQ(differential::io::reference_open(list).iostat, 0);
        }
        for (const double timco : b.times) {
            model::Modules state;
            differential::load(state);
            state.timecomm.timco = timco;
            differential::store(state);
            rbfile_(spcsig.data(), spcdir.data(), bfiled_ref.data(), bsploc.data(), bspdir.data(),
                    bspfrq.data(), bspecs_ref.data(), xytst.data());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        ASSERT_EQ(io.open(data), 0);
        if (b.series) {
            ASSERT_EQ(io.open(list), 0);
        }
        for (const double timco : b.times) {
            port_after.timecomm.timco = timco;
            rbfile(port_after, io, spcsig.data(), spcdir.data(), bfiled_port.data(), bsploc.data(),
                   bspdir.data(), bspfrq.data(), bspecs_port.data(), xytst.data());
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string bspecs = differential::mismatches<float>(bspecs_port, bspecs_ref);
        if (!bspecs.empty()) {
            report += "BSPECS: " + bspecs + "\n";
        }
        const std::string bfiled = differential::mismatches<int>(bfiled_port, bfiled_ref);
        if (!bfiled.empty()) {
            report += "BFILED: " + bfiled + "\n";
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

// A spectrum peaked at 0.1 Hz and 40 degrees, with cos^4 spreading.
double density(int ifre, int iang, int nang) {
    const double f = 0.04 * std::pow(1.12, ifre - 1);
    const double fp = 0.1 / f;
    const double ef = 0.01 * std::pow(fp, 5) * std::exp(-1.25 * std::pow(fp, 4));
    const double theta = (2. * M_PI * (iang - 1) / nang) - 0.7;
    const double cs = std::cos(theta);
    return cs > 0. ? ef * cs * cs * cs * cs : 0.;
}

// One spectrum of a SWAN file: FACTOR with integers, NODATA or ZERO.
std::string swan_spectrum(const std::string& code, int nfre, int nang, int shift) {
    if (code != "FACTOR") {
        return code + "\n";
    }
    std::string out = std::format("FACTOR\n{:18.8E}\n", 1.2345678E-05 * (shift + 1));
    for (int ifre = 1; ifre <= nfre; ++ifre) {
        for (int iang = 1; iang <= nang; ++iang) {
            const int value =
                static_cast<int>(std::lround(9000. * density(ifre, iang + shift, nang)));
            out += std::format(" {:4d}", value);
        }
        out += "\n";
    }
    return out;
}

// One 1-D spectrum: LOCATION, then energy, direction and spread per
// frequency.
std::string swan_1d(int location, int nfre, int shift) {
    std::string out = std::format("LOCATION {:5d}\n", location);
    for (int ifre = 1; ifre <= nfre; ++ifre) {
        out += std::format("{:12.4E} {:8.2f} {:8.2f}\n", density(ifre, 1, 36) * 10.,
                           20. + (7. * (ifre + shift)), 12. + ((ifre + shift) % 9));
    }
    return out;
}

std::string time_line(const std::string& time) {
    std::string line = time;
    line.resize(40, ' ');
    return line + "date and time\n";
}

// The bytes of a value, and sequential unformatted records of them.
template <typename T>
std::string bytes(const T& value) {
    std::string b(sizeof value, '\0');
    std::memcpy(b.data(), &value, sizeof value);
    return b;
}
std::string record(const std::string& payload) {
    const auto length = static_cast<std::uint32_t>(payload.size());
    return bytes(length) + payload + bytes(length);
}
std::string values_record(int nfre, int nang, int shift) {
    std::string payload;
    for (int i = 1; i <= nfre; ++i) {
        for (int j = 1; j <= nang; ++j) {
            payload += bytes(static_cast<float>(density(i, j + shift, nang)));
        }
    }
    return record(payload);
}

TEST(Rbfile, Stationary) {
    Bnd b;
    b.data =
        swan_spectrum("FACTOR", b.nfre, b.nang, 0) + swan_spectrum("FACTOR", b.nfre, b.nang, 3);
    EXPECT_EQ(compare("factor", b), "");
    b.data = swan_spectrum("NODATA", b.nfre, b.nang, 0) + swan_spectrum("ZERO", b.nfre, b.nang, 0);
    EXPECT_EQ(compare("nodata-zero", b), "");
    b.data = swan_spectrum("FACTOR", b.nfre, b.nang, 1) + swan_spectrum("ZERO", b.nfre, b.nang, 0);
    b.quantity = 1;
    b.direction = 1;
    b.dorder = -1;
    EXPECT_EQ(compare("energy-decreasing", b), "");
    // TIMCO past the time of a stationary file, which it then reads again
    // and finds exhausted.
    b.quantity = 2;
    b.times = {3600.};
    EXPECT_EQ(compare("read-again", b), "");
    b = Bnd();
    b.nang = 0;
    b.nfre = 12;
    b.data = swan_1d(1, b.nfre, 0) + swan_1d(2, b.nfre, 4);
    EXPECT_EQ(compare("one-dimensional", b), "");
    b.spreading = 2;
    b.direction = 1;
    EXPECT_EQ(compare("one-dimensional-power", b), "");
    b = Bnd();
    b.data = "SPECTRUM\n" + swan_spectrum("FACTOR", b.nfre, b.nang, 0).substr(7) +
             swan_spectrum("ZERO", b.nfre, b.nang, 0);
    EXPECT_EQ(compare("unknown-code", b), "");
}

TEST(Rbfile, Nonstationary) {
    Bnd b;
    b.btype = "SWNT";
    b.istatf = 1;
    b.nhedt = 1;
    for (const char* time : {"20000101.000000", "20000101.010000", "20000101.020000"}) {
        b.data += time_line(time);
        b.data += swan_spectrum("FACTOR", b.nfre, b.nang, static_cast<int>(b.data.size() % 7)) +
                  swan_spectrum("FACTOR", b.nfre, b.nang, 2);
    }
    b.times = {0., 1800., 3600., 5400., 7200., 9000.};
    EXPECT_EQ(compare("interpolated", b), "");
    b.itest = 120;
    b.times = {0., 1800.};
    EXPECT_EQ(compare("test-output", b), "");
    b.itest = 0;
    b.status = -1;
    EXPECT_EQ(compare("exhausted", b), "");
}

TEST(Rbfile, Tpar) {
    Bnd b;
    b.btype = "TPAR";
    b.istatf = 1;
    b.nbounc = 1;
    b.nang = 0;
    b.nfre = 0;
    b.nheds = 0;
    b.data = "20000101.000000 1.5 10. 270. 15.\n20000101.010000 2.0 9. 250. 16.\n";
    b.times = {0., 1200., 3600., 4000.};
    EXPECT_EQ(compare("interpolated", b), "");
    b.itest = 60;
    b.times = {0., 1200.};
    EXPECT_EQ(compare("test-output", b), "");
}

TEST(Rbfile, Series) {
    Bnd b;
    b.btype = "SWNT";
    b.istatf = 1;
    b.nhedt = 1;
    b.nhedf = 2;
    b.series = true;
    const std::string heading = "SWAN   1\n$ heading\n";
    b.data = time_line("20000101.000000") + swan_spectrum("FACTOR", b.nfre, b.nang, 0) +
             swan_spectrum("FACTOR", b.nfre, b.nang, 1);
    b.list = "next.sp2\n";
    b.files["next.sp2"] = heading + time_line("20000101.010000") +
                          swan_spectrum("FACTOR", b.nfre, b.nang, 2) +
                          swan_spectrum("ZERO", b.nfre, b.nang, 0);
    b.times = {0., 1800., 3600., 7200.};
    EXPECT_EQ(compare("next-file", b), "");
    b.itest = 80;
    EXPECT_EQ(compare("next-file-test-output", b), "");
    b.itest = 0;
    b.list = "next.sp2\nmissing.sp2\n";
    EXPECT_EQ(compare("missing-file", b), "");
    b.list = "short.sp2\n";
    b.files["short.sp2"] = "SWAN   1\n";
    EXPECT_EQ(compare("short-heading", b), "");
}

TEST(Rbfile, Errors) {
    Bnd b;
    b.data = swan_spectrum("FACTOR", b.nfre, b.nang, 0);
    EXPECT_EQ(compare("ends-in-spectrum", b), "");
    b.btype = "SWNT";
    b.istatf = 1;
    b.nhedt = 1;
    b.data = time_line("20000101.000000");
    b.data += swan_spectrum("FACTOR", b.nfre, b.nang, 0).substr(0, 40);
    b.times = {0.};
    EXPECT_EQ(compare("ends-in-factor", b), "");
    b = Bnd();
    b.btype = "WAMW";
    b.unform = true;
    b.nbounc = 1;
    b.data = record("x");
    EXPECT_EQ(compare("read-error", b), "");
}

TEST(Rbfile, OtherFormats) {
    Bnd b;
    b.nbounc = 2;
    b.istatf = 1;
    b.ioptt = 6;
    b.unform = true;
    // WAMW dates of 14 characters, and of 10 and 12 with blanks after, all
    // read into the whole of CDATE.
    const std::vector<std::vector<std::string>> dates = {{"20000101000000", "20000101010000"},
                                                         {"0001010000    ", "0001010100    "},
                                                         {"000101000000  ", "000101010000  "}};
    for (std::size_t d = 0; d <= dates.size(); ++d) {
        b.btype = d < dates.size() ? "WAMW" : "WAMC";
        b.data.clear();
        for (int i = 0; i < 2; ++i) {
            const std::string payload =
                d < dates.size()
                    ? bytes(5.F) + bytes(52.F) + dates[d][static_cast<std::size_t>(i)] +
                          bytes(1.F) + bytes(2.F) + bytes(0.1F)
                    : bytes(5.F) + bytes(52.F) + bytes(i == 0 ? 1010100.F : 1010101.F) +
                          bytes(1.F) + bytes(2.F) + bytes(0.1F);
            b.data += record(payload) + values_record(b.nfre, b.nang, i) + record(payload) +
                      values_record(b.nfre, b.nang, i + 1);
        }
        b.times = {0., 1800., 3600.};
        EXPECT_EQ(compare(b.btype + std::to_string(d), b), "");
    }
    // WAMW dates of LWDATE 10 and 12 characters, the rest of CDATE NUL, so
    // that LEN_TRIM counts all 14 and SWAN takes CDATE(3:12).
    b.btype = "WAMW";
    for (const std::string& date : std::vector<std::string>{"0001010000", "000101000000"}) {
        b.lwdate = static_cast<int>(date.size());
        b.data.clear();
        for (int i = 0; i < 2; ++i) {
            const std::string payload =
                bytes(5.F) + bytes(52.F) + date + bytes(1.F) + bytes(2.F) + bytes(0.1F);
            b.data += record(payload) + values_record(b.nfre, b.nang, i) + record(payload) +
                      values_record(b.nfre, b.nang, i + 1);
        }
        EXPECT_EQ(compare("lwdate-" + date, b), "");
    }
    b.lwdate = 14;

    b = Bnd();
    b.btype = "WW3U";
    b.unform = true;
    b.istatf = 1;
    b.ioptt = 1;
    b.nbounc = 1;
    b.nang = 24;
    b.nfre = 25;
    b.data = record(bytes(20000101) + bytes(0)) + record("point") +
             values_record(b.nfre, b.nang, 0) + record(bytes(20000101) + bytes(10000)) +
             record("point") + values_record(b.nfre, b.nang, 1);
    b.times = {0., 1800.};
    EXPECT_EQ(compare("ww3u", b), "");

    b = Bnd();
    b.btype = "WW3F";
    b.istatf = 1;
    b.nbounc = 2;
    b.nang = 24;
    b.nfre = 25;
    b.nhedf = 2;
    b.nheds = 2;
    std::string ww3 =
        "'WAVEWATCH III SPECTRA'     25    24     2 'spectral resolution'\n"
        "  0.400E-01  0.448E-01\n";
    for (int t = 0; t < 2; ++t) {
        ww3 += std::format("20000101 {:06d}\n", t * 10000);
        for (int ib = 0; ib < 2; ++ib) {
            ww3 += std::format(" {:<10} {:7.2f}{:7.2f}{:10.1f}{:7.2f}{:6.1f}{:7.2f}{:6.1f}\n",
                               "'P" + std::to_string(ib + 1) + "'", 5.F, 52.F, 1000.F, 5.F, 270.F,
                               3.F, 90.F);
            int k = 0;
            for (int iang = 1; iang <= b.nang; ++iang) {
                for (int ifre = 1; ifre <= b.nfre; ++ifre) {
                    ww3 += std::format("{:11.3E}", density(ifre, iang + t + ib, b.nang));
                    if (++k % 7 == 0) {
                        ww3 += "\n";
                    }
                }
            }
            if (k % 7 != 0) {
                ww3 += "\n";
            }
        }
    }
    b.data = ww3;
    b.times = {0., 1800.};
    EXPECT_EQ(compare("ww3f", b), "");

    b = Bnd();
    b.btype = "WAMF";
    b.istatf = 1;
    b.ioptt = 6;
    b.nbounc = 2;
    for (int t = 0; t < 2; ++t) {
        for (int ib = 0; ib < 2; ++ib) {
            b.data += std::format("5.0 52.0 {}. 1.0 2.0 0.1\n", t == 0 ? 1010100 : 1010101);
            for (int ifre = 1; ifre <= b.nfre; ++ifre) {
                for (int iang = 1; iang <= b.nang; ++iang) {
                    b.data += std::format(" {:.5e}", density(ifre, iang + ib, b.nang));
                }
                b.data += "\n";
            }
        }
    }
    b.times = {0., 1800.};
    EXPECT_EQ(compare("wamf", b), "");
}

}  // namespace
}  // namespace barracuda::swan
