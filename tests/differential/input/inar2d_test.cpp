// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INAR2D against the reference: every layout IDLA in free format, fixed
// format and unformatted, heading lines, the factor VFAC with points the
// file leaves out, consecutive fields, the test output, the end of the data
// (in a heading line, in the array, and in the list of a series), the next
// file of a series with its heading lines, read errors, and the calls that
// read nothing.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "input/inar2d.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void inar2d_(float* arr, const int* mxa, const int* mya, const int* ndsl, int* ndsd,
                        const int* idfm, const char* rform, int* idla, const float* vfac,
                        const int* nhed, const int* nhedf, std::size_t rform_len);

namespace barracuda::swan {
namespace {

constexpr int kData = 41;
constexpr int kList = 42;
constexpr const char* kDataFile = "field.dat";
constexpr const char* kListFile = "series.lst";

struct Read {
    int mxa = 4;
    int mya = 3;
    int idfm = 0;
    // IFLFRM, which is 40 characters long.
    std::string rform;
    int idla = 1;
    float vfac = 1.F;
    int nhed = 0;
    int nhedf = 0;
    int itest = 0;
    int itrace = 0;
    // Unit NDSD, connected to the data file when positive.
    int ndsd = kData;
    // Whether unit NDSL is connected to the list file of a series.
    bool series = false;
    std::string data;
    std::string list;
    // The other files of a series, by name.
    std::map<std::string, std::string> files;
    // Calls, each reading one field.
    int calls = 1;
};

// The values a field holds before the call: some survive it.
float initial(std::size_t k) {
    return 3.7F + (0.11F * static_cast<float>(k));
}

// The values of the fields in the file, in the order the READs take them.
std::vector<float> values(std::size_t count, int shift = 0) {
    std::vector<float> v;
    for (std::size_t k = 0; k < count; ++k) {
        const auto n = static_cast<int>(k) + shift;
        v.push_back((static_cast<float>(((n * 37) % 101) - 20) * 0.37F) - 0.125F);
    }
    return v;
}

// The number of values each READ statement takes in layout idla.
std::vector<std::size_t> reads(int idla, int mxa, int mya) {
    switch (idla) {
        case 1:
        case 3:
            return std::vector<std::size_t>(static_cast<std::size_t>(mya),
                                            static_cast<std::size_t>(mxa));
        case 5:
            return std::vector<std::size_t>(static_cast<std::size_t>(mxa),
                                            static_cast<std::size_t>(mya));
        default:
            return {static_cast<std::size_t>(mxa) * static_cast<std::size_t>(mya)};
    }
}

// Each READ's values as text, per_line to a line, in free format or in
// FORMAT (F8.3).
std::string text(const std::vector<float>& v, const std::vector<std::size_t>& groups,
                 std::size_t per_line, bool fixed) {
    std::string out;
    std::array<char, 32> item{};
    std::size_t k = 0;
    for (const std::size_t n : groups) {
        for (std::size_t i = 0; i < n; ++i, ++k) {
            (void)std::snprintf(item.data(), item.size(), fixed ? "%8.3f" : "%.5g",
                                static_cast<double>(v[k]));
            out += item.data();
            if ((i + 1) % per_line == 0 || i + 1 == n) {
                out += "\n";
            } else if (!fixed) {
                out += " ";
            }
        }
    }
    return out;
}

std::string free_text(const std::vector<float>& v, const std::vector<std::size_t>& groups) {
    return text(v, groups, 5, false);
}

// FORMAT (4F8.3).
std::string fixed_text(const std::vector<float>& v, const std::vector<std::size_t>& groups) {
    return text(v, groups, 4, true);
}

// A sequential unformatted record as gfortran writes it.
std::string record(const void* data, std::size_t size) {
    const auto length = static_cast<std::uint32_t>(size);
    std::string bytes(sizeof length, '\0');
    std::memcpy(bytes.data(), &length, sizeof length);
    bytes.append(static_cast<const char*>(data), size);
    bytes.append(reinterpret_cast<const char*>(&length), sizeof length);
    return bytes;
}

// One unformatted record per READ.
std::string records(const std::vector<float>& v, const std::vector<std::size_t>& groups) {
    std::string out;
    std::size_t k = 0;
    for (const std::size_t n : groups) {
        out += record(&v[k], n * sizeof(float));
        k += n;
    }
    return out;
}

std::string compare(const std::string& name, const Read& r) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const std::size_t size = static_cast<std::size_t>(r.mxa) * static_cast<std::size_t>(r.mya);
    std::vector<float> arr_port(size * static_cast<std::size_t>(r.calls));
    for (std::size_t k = 0; k < arr_port.size(); ++k) {
        arr_port[k] = initial(k);
    }
    std::vector<float> arr_ref = arr_port;
    std::vector<int> ndsd_port(static_cast<std::size_t>(r.calls));
    std::vector<int> ndsd_ref = ndsd_port;
    std::vector<int> idla_port = ndsd_port;
    std::vector<int> idla_ref = ndsd_port;
    const fortran::OpenSpec data{.unit = kData,
                                 .file = kDataFile,
                                 .status = "OLD",
                                 .form = r.idfm < 0 ? "UNFORMATTED" : "FORMATTED"};
    const fortran::OpenSpec list{.unit = kList, .file = kListFile, .status = "OLD"};
    const int ndsl = r.series ? kList : 0;
    const fortran::Character<40> rform(r.rform);

    differential::sides::Case c;
    c.files = r.files;
    c.files[kDataFile] = r.data;
    c.files[kListFile] = r.list;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm4.itest = r.itest;
        m.ocpcomm4.itrace = r.itrace;
    };
    c.reference = [&] {
        differential::store(m);
        if (r.ndsd > 0) {
            ASSERT_EQ(differential::io::reference_open(data).iostat, 0);
        }
        if (r.series) {
            ASSERT_EQ(differential::io::reference_open(list).iostat, 0);
        }
        int ndsd = r.ndsd;
        for (std::size_t call = 0; call < static_cast<std::size_t>(r.calls); ++call) {
            int idla = r.idla;
            inar2d_(&arr_ref[size * call], &r.mxa, &r.mya, &ndsl, &ndsd, &r.idfm, rform.data(),
                    &idla, &r.vfac, &r.nhed, &r.nhedf, 40);
            ndsd_ref[call] = ndsd;
            idla_ref[call] = idla;
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        if (r.ndsd > 0) {
            ASSERT_EQ(io.open(data), 0);
        }
        if (r.series) {
            ASSERT_EQ(io.open(list), 0);
        }
        int ndsd = r.ndsd;
        for (std::size_t call = 0; call < static_cast<std::size_t>(r.calls); ++call) {
            int idla = r.idla;
            inar2d(port_after, io, &arr_port[size * call], r.mxa, r.mya, ndsl, ndsd, r.idfm,
                   rform.view(), idla, r.vfac, r.nhed, r.nhedf);
            ndsd_port[call] = ndsd;
            idla_port[call] = idla;
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const auto add = [&report](const char* what, const std::string& mismatches) {
            if (!mismatches.empty()) {
                report += std::string(what) + ": " + mismatches + "\n";
            }
        };
        add("ARR", differential::mismatches<float>(arr_port, arr_ref));
        add("NDSD", differential::mismatches<int>(ndsd_port, ndsd_ref));
        add("IDLA", differential::mismatches<int>(idla_port, idla_ref));
        return report;
    };
    return differential::sides::compare(name, c);
}

TEST(Inar2d, FreeFormat) {
    Read r;
    for (int idla = 1; idla <= 6; ++idla) {
        r.idla = idla;
        r.data = free_text(values(12), reads(idla, r.mxa, r.mya));
        EXPECT_EQ(compare("idla-" + std::to_string(idla), r), "") << idla;
    }
    // Separators, repeat counts, null values, which keep the old value, and
    // a slash, which ends the READ.
    r.idla = 4;
    r.data = "1.5, 2*-0.25,, 4E1\n 3*7 / 9 9 9\n";
    EXPECT_EQ(compare("list-syntax", r), "");
    // A one-dimensional grid.
    r.mya = 1;
    r.idla = 1;
    r.data = "1 2 3 4\n";
    EXPECT_EQ(compare("one-row", r), "");
}

TEST(Inar2d, FixedFormat) {
    Read r;
    r.idfm = 2;
    r.rform = "(4F8.3)";
    for (int idla = 1; idla <= 6; ++idla) {
        r.idla = idla;
        r.data = fixed_text(values(12), reads(idla, r.mxa, r.mya));
        EXPECT_EQ(compare("idla-" + std::to_string(idla), r), "") << idla;
    }
    // REPARM's format 1, whose fields need no decimal point.
    r.idfm = 1;
    r.rform = "(10X,12F5.0)";
    r.idla = 3;
    r.data =
        "heading:  12345-12341.5e1 2.25\n"
        "          -9999  0.1    0  -99\n"
        "              7  8.5\n";
    EXPECT_EQ(compare("format-1", r), "");
    // Fields without a decimal point take the format's decimals.
    r.idfm = 2;
    r.rform = "(4F8.3)";
    r.idla = 1;
    r.data =
        "    1234   -5678       1  999999\n"
        "      -0     2.5 1234567    12e1\n"
        "                        \n";
    EXPECT_EQ(compare("implied-decimals", r), "");
}

TEST(Inar2d, Unformatted) {
    Read r;
    r.idfm = -1;
    for (int idla = 1; idla <= 6; ++idla) {
        r.idla = idla;
        r.data = records(values(12), reads(idla, r.mxa, r.mya));
        EXPECT_EQ(compare("idla-" + std::to_string(idla), r), "") << idla;
    }
}

TEST(Inar2d, HeadingLines) {
    Read r;
    r.nhed = 2;
    r.data = "first heading line\n  second, longer heading line of the data file " +
             std::string(50, '-') + "\n" + free_text(values(12), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("formatted", r), "");
    r.idfm = -1;
    r.itest = 30;
    const std::array<int, 3> heading{1, 2, 3};
    r.data = record(heading.data(), sizeof heading) + record(heading.data(), 0) +
             records(values(12), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("unformatted", r), "");
    // Consecutive fields, each after its own heading line, as a
    // nonstationary input field reads them.
    r.idfm = 0;
    r.itest = 0;
    r.nhed = 1;
    r.calls = 2;
    r.data = "time 1\n" + free_text(values(12), reads(1, r.mxa, r.mya)) + "time 2\n" +
             free_text(values(12, 5), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("two-fields", r), "");
}

TEST(Inar2d, Factor) {
    Read r;
    r.vfac = 0.1F;
    r.data = free_text(values(12), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("all-read", r), "");
    // The points the file leaves out keep their values, divided by VFAC and
    // multiplied again.
    r.idla = 2;
    r.data = "1 2 3 , , 6 /\n";
    EXPECT_EQ(compare("some-read", r), "");
    r.vfac = 3.F;
    EXPECT_EQ(compare("some-read-3", r), "");
}

TEST(Inar2d, TestOutput) {
    Read r;
    r.itest = 100;
    r.itrace = 1;
    r.idfm = 2;
    r.rform = "(4F8.3)";
    r.vfac = 2.5F;
    r.mxa = 12;
    r.mya = 2;
    r.data = fixed_text(values(24), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("itest-100", r), "");
    r.calls = 2;
    r.data += fixed_text(values(24, 3), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("traced-twice", r), "");
}

TEST(Inar2d, EndOfData) {
    Read r;
    // In the array: IDLA becomes -1, NDSD 0, and the field is printed.
    r.vfac = 2.F;
    r.data = "1 2 3 4\n5 6 7 8\n";
    EXPECT_EQ(compare("array", r), "");
    r.idla = 6;
    r.data = "1 2 3 4\n5 6 7 8\n";
    EXPECT_EQ(compare("array-single-read", r), "");
    r.idfm = -1;
    r.idla = 3;
    r.data = records(values(8), {4, 4});
    EXPECT_EQ(compare("unformatted", r), "");
    r.idfm = 0;
    r.idla = 1;
    r.data = "";
    EXPECT_EQ(compare("empty", r), "");
    // In a heading line.
    r.nhed = 2;
    r.data = "only one heading line\n";
    EXPECT_EQ(compare("heading", r), "");
    r.idfm = -1;
    r.data = record(r.data.data(), 4);
    EXPECT_EQ(compare("unformatted-heading", r), "");
    // In a series whose list has no more files: the field stays divided.
    r.idfm = 0;
    r.nhed = 0;
    r.series = true;
    r.data = "1 2 3 4\n";
    EXPECT_EQ(compare("series-ended", r), "");
}

TEST(Inar2d, Series) {
    Read r;
    r.series = true;
    r.vfac = 2.F;
    // The data file ends before the field, at its start or within it, and
    // FOR opens the next file of the list on the same unit.
    r.list = "next.dat\n";
    r.files["next.dat"] = free_text(values(12, 4), reads(1, r.mxa, r.mya));
    r.data = "";
    EXPECT_EQ(compare("next-file", r), "");
    r.data = "1 2 3 4\n";
    r.vfac = 0.5F;
    EXPECT_EQ(compare("next-file-partial", r), "");
    // The second field of a nonstationary input comes from the next file,
    // which starts with its own heading lines.
    r.nhed = 1;
    r.nhedf = 2;
    r.itest = 30;
    r.calls = 2;
    r.data = "time 1\n" + free_text(values(12), reads(1, r.mxa, r.mya));
    r.files["next.dat"] = "file heading 1\nfile heading 2, " + std::string(70, '=') + "\ntime 2\n" +
                          free_text(values(12, 4), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("headings", r), "");
    r.idfm = -1;
    r.nhed = 0;
    r.nhedf = 1;
    const std::array<int, 2> heading{7, 8};
    r.data = records(values(12), reads(3, r.mxa, r.mya));
    r.files.clear();
    r.files["next.bin"] =
        record(heading.data(), sizeof heading) + records(values(12, 4), reads(3, r.mxa, r.mya));
    r.list = "next.bin\n";
    r.idla = 3;
    EXPECT_EQ(compare("unformatted", r), "");
    // The next file ends as well.
    r = Read{};
    r.series = true;
    r.list = "next.dat\nlast.dat\n";
    r.files["next.dat"] = "5 6\n";
    r.data = "";
    EXPECT_EQ(compare("next-file-ends", r), "");
    // No case names a file that does not exist: FOR then leaves NDSD -1, and
    // libgfortran stops SWAN at the INQUIRE on unit -1, which it keeps for
    // internal files; the I/O runtime does not stop there yet.
    // A blank name: FOR opens the unit without a name, so fort.41.
    r.files.clear();
    r.list = "\n";
    r.files["fort.41"] = free_text(values(12, 4), reads(1, r.mxa, r.mya));
    EXPECT_EQ(compare("blank-name", r), "");
}

TEST(Inar2d, ReadErrors) {
    Read r;
    r.vfac = 0.5F;
    r.data = "1 2 3 4\n5 six 7 8\n9 10 11 12\n";
    EXPECT_EQ(compare("free", r), "");
    r.idfm = 2;
    r.rform = "(4F8.3)";
    r.data = "   1.000   2.000   3.000   4.000\n   5.000  abcdef   7.000   8.000\n";
    EXPECT_EQ(compare("fixed", r), "");
    r.idfm = -1;
    r.data = records(values(12), {4, 3, 4});
    EXPECT_EQ(compare("short-record", r), "");
}

TEST(Inar2d, NothingRead) {
    Read r;
    // A unit that could not be opened.
    r.ndsd = -1;
    r.vfac = 0.3F;
    EXPECT_EQ(compare("unit-not-opened", r), "");
    // A layout that does not exist.
    r.ndsd = kData;
    r.idla = 7;
    r.data = "1 2 3 4\n";
    EXPECT_EQ(compare("unknown-layout", r), "");
}

}  // namespace
}  // namespace barracuda::swan
