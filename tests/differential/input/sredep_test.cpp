// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SREDEP against the reference, after READINP:
// - every quantity, scalar and vector, by each name SWAN accepts, into its
//   array, new or read before, and the coordinates of a curvilinear grid,
//   with the COMPDA columns the first read of a quantity adds;
// - the factor, given, named and by default; the file read in free format
//   in each layout IDLA, in a FORMAT by number or as a string, unformatted,
//   with heading lines NHEDF, NHEDT and NHEDVEC, and as a SERIES;
// - nonstationary fields, in stationary mode too;
// - an input grid not given, a bottom from an ADCIRC grid, a missing file, a
//   file that ends early, two fields read one after the other, and the test
//   output;
// - the corpus's READINP commands with their bottom files.
//
// No case reads the file REPARM read last again, for which SWAN adds NHEDC
// undefined, nor names another quantity, after which SWAN indexes the field
// arrays with an undefined IGR1.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "input/sredep.hpp"
#include "support/corpus.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void sredep_(int* lwindr, const int* lwindm, int* logcom);

namespace barracuda::swan {
namespace {

constexpr int kTestUnit = 34;
// The points of every input grid.
constexpr int kMx = 4;
constexpr int kMy = 3;
constexpr int kPoints = kMx * kMy;

struct Readinp {
    // The rest of the command, which neither side opens, so both read it as
    // fort.31.
    std::string input;
    // Data files, by name.
    std::map<std::string, std::string> files;
    // Changes to the state below before the call.
    std::function<void(model::Modules&)> preset = [](model::Modules&) {};
    int lwindm = 3;
    // Calls, each reading one command line.
    int calls = 1;
};

// Every input grid as SINPGR leaves a regular grid of kMx by kMy points, and
// the curvilinear computational grid of as many points that CGRID leaves.
void input_grids(model::Modules& m) {
    model::Swcomm2& c2 = m.swcomm2;
    for (int igr = 1; igr <= model::Swcomm2::numgrd; ++igr) {
        c2.igtype(igr) = 1;
        c2.leds(igr) = 1;
        c2.mxg(igr) = kMx;
        c2.myg(igr) = kMy;
    }
    m.swcomm3.mxc = kMx;
    m.swcomm3.myc = kMy;
    m.m_genarr.xcgrid.allocate({kMx, kMy}, -1.F);
    m.m_genarr.ycgrid.allocate({kMx, kMy}, -1.F);
}

std::string compare(const std::string& label, const Readinp& r) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    int lwindr_port = 1;
    int lwindr_ref = 1;
    std::array<bool, 7> logcom_port{};
    std::array<int, 7> logcom_ref{};

    differential::sides::Case c;
    c.files = r.files;
    c.files["fort." + std::to_string(differential::sides::kInputUnit)] = r.input;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        // RDINIT leaves the reader past the end of a line; NWLINE moves it to
        // the start of the next, which is the command file's first.
        m.ocpcomm1.karnr = 0;
        m.ocpcomm1.kar = " ";
        // Apart from the print file, to tell the two apart.
        m.ocpcomm4.prtest = kTestUnit;
        input_grids(m);
        r.preset(m);
    };
    c.reference = [&] {
        differential::store(m);
        for (int call = 0; call < r.calls; ++call) {
            sredep_(&lwindr_ref, &r.lwindm, logcom_ref.data());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < r.calls; ++call) {
            sredep(port_after, io, lwindr_port, r.lwindm, logcom_port.data());
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (lwindr_port != lwindr_ref) {
            report += std::format("LWINDR: {} vs {}\n", lwindr_port, lwindr_ref);
        }
        for (std::size_t i = 0; i < logcom_port.size(); ++i) {
            if (logcom_port[i] != (logcom_ref[i] != 0)) {
                report += std::format("LOGCOM({}) differs\n", i + 1);
            }
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

// The values of a field, IX running fastest, shifted for another field.
std::vector<float> values(int shift = 0) {
    std::vector<float> v;
    for (int k = 0; k < kPoints; ++k) {
        const int n = k + shift;
        v.push_back((static_cast<float>(((n * 37) % 101) - 20) * 0.37F) - 0.125F);
    }
    return v;
}

// A field as text: per_line values to a line, each as format gives it.
std::string text(const std::vector<float>& v, std::size_t per_line, bool fixed) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        out += fixed ? std::format("{:8.3f}", v[i]) : std::format("{:.5g}", v[i]);
        if ((i + 1) % per_line == 0 || i + 1 == v.size()) {
            out += "\n";
        } else if (!fixed) {
            out += " ";
        }
    }
    return out;
}

// A field in free format, one row of the grid to a line.
std::string rows(int shift = 0) {
    return text(values(shift), kMx, false);
}

// A sequential unformatted record of floats, as gfortran writes it.
std::string record(const float* data, std::size_t count) {
    const auto length = static_cast<std::uint32_t>(count * sizeof(float));
    std::string bytes(sizeof length, '\0');
    std::memcpy(bytes.data(), &length, sizeof length);
    bytes.append(reinterpret_cast<const char*>(data), length);
    bytes.append(reinterpret_cast<const char*>(&length), sizeof length);
    return bytes;
}

std::string headings(int count, const std::string& what) {
    std::string out;
    for (int i = 1; i <= count; ++i) {
        out += std::format("{} heading {}\n", what, i);
    }
    return out;
}

TEST(Sredep, Quantities) {
    struct Quantity {
        const char* name;
        bool vector;
    };
    const Quantity quantities[] = {{"BOTTOM", false},   {"CURRENT", true},  {"FRICTION", false},
                                   {"WIND", true},      {"WLEVEL", false},  {"COOR", true},
                                   {"ASTD", false},     {"NPLANTS", false}, {"TURB", false},
                                   {"MUDLAYER", false}, {"AICE", false},    {"HICE", false},
                                   {"HSS", false},      {"IGHS", false},    {"TSS", false},
                                   {"IGTM", false},     {"DSS", false},     {"IGDIR", false}};
    for (const auto& [name, vector] : quantities) {
        Readinp r;
        r.input = std::string(name) + " 1.5 'field.dat' 1 0 FREE\n";
        r.files["field.dat"] = rows() + (vector ? rows(7) : "");
        EXPECT_EQ(compare(name, r), "");
    }
}

TEST(Sredep, Factor) {
    Readinp r;
    r.files["field.dat"] = rows();
    for (const char* input : {"BOTTOM 'field.dat'\n", "BOT FAC=-0.25 'field.dat' 3\n",
                              "BOT 1E3 'field.dat' 1 0 FREE\n"}) {
        r.input = input;
        EXPECT_EQ(compare(input, r), "");
    }
    r.input = "WIND 0.5 'field.dat'\n";
    r.files["field.dat"] = rows() + rows(3);
    r.lwindm = 7;
    EXPECT_EQ(compare("wind", r), "");
}

TEST(Sredep, Layouts) {
    Readinp r;
    r.files["field.dat"] = rows();
    for (int idla = 1; idla <= 6; ++idla) {
        r.input = std::format("BOT 1. 'field.dat' {} 0 FREE\n", idla);
        EXPECT_EQ(compare(std::format("idla{}", idla), r), "");
    }
    r.input = "BOT 1. 'field.dat' 1 2\n";
    r.files["field.dat"] = headings(2, "file") + rows();
    EXPECT_EQ(compare("nhedf", r), "");
}

TEST(Sredep, Formats) {
    Readinp r;
    // FORMAT 1 skips ten columns and reads F5.0 fields, 5, 6 and 8 read F5.0,
    // F6.0 and F8.0 fields: one row to a line.
    const std::vector<float> v = values();
    std::map<int, std::string> fixed;
    auto next = v.begin();
    for (int iy = 0; iy < kMy; ++iy) {
        fixed[1] += std::format("{:<10}", std::format("row {}", iy + 1));
        for (int ix = 0; ix < kMx; ++ix) {
            const float value = *next++;
            fixed[1] += std::format("{:5.1f}", value);
            fixed[5] += std::format("{:5.1f}", value);
            fixed[6] += std::format("{:6.2f}", value);
            fixed[8] += std::format("{:8.3f}", value);
        }
        for (auto& entry : fixed) {
            entry.second += "\n";
        }
    }
    for (const auto& [number, file] : fixed) {
        r.input = std::format("BOT 1. 'field.dat' 1 0 FORMAT {}\n", number);
        r.files["field.dat"] = file;
        EXPECT_EQ(compare(std::format("format{}", number), r), "");
    }
    r.input = "BOT 1. 'field.dat' 3 0 FORMAT '(4F8.3)'\n";
    r.files["field.dat"] = text(v, 4, true);
    EXPECT_EQ(compare("format-string", r), "");
    r.input = "BOT 1. 'field.dat' 1 0 FORMAT 3\n";
    EXPECT_EQ(compare("format-number-wrong", r), "");

    r.input = "BOT 1. 'field.bin' 1 0 UNFORMATTED\n";
    std::string rows_bin;
    for (auto row = v.begin(); row != v.end(); row += kMx) {
        rows_bin += record(&*row, kMx);
    }
    r.files["field.bin"] = rows_bin;
    EXPECT_EQ(compare("unformatted-rows", r), "");
    r.input = "BOT 1. 'field.bin' 4 1 UNFORMATTED\n";
    const std::array<float, 1> heading{9.F};
    r.files["field.bin"] = record(heading.data(), 1) + record(v.data(), v.size());
    EXPECT_EQ(compare("unformatted-whole", r), "");

    r.files.clear();
    r.input = "BOT 1. SERIES 'files.lst' 1 0 FREE\n";
    r.files["files.lst"] = "field.dat\nother.dat\n";
    r.files["field.dat"] = rows();
    EXPECT_EQ(compare("series", r), "");
}

TEST(Sredep, Vectors) {
    Readinp r;
    r.input = "CURRENT 1. 'field.dat' 1 0 1 FREE\n";
    r.files["field.dat"] = headings(1, "x") + rows() + headings(1, "y") + rows(5);
    EXPECT_EQ(compare("nhedvec", r), "");
    r.input = "COOR 1. 'grid.dat' 4 1 FREE\n";
    r.files["grid.dat"] = headings(1, "file") + rows() + rows(11);
    EXPECT_EQ(compare("coordinates", r), "");
    r.input = "WIND 2. 'field.bin' 4 0 UNFORMATTED\n";
    const std::vector<float> x = values();
    const std::vector<float> y = values(3);
    r.files["field.bin"] = record(x.data(), x.size()) + record(y.data(), y.size());
    EXPECT_EQ(compare("unformatted", r), "");
}

TEST(Sredep, Nonstationary) {
    Readinp r;
    r.preset = [](model::Modules& m) {
        m.swcomm3.nstatm = 1;
        m.swcomm2.ifldyn(5) = 1;
        m.swcomm2.ifldyn(6) = 1;
        m.swcomm2.iflbeg(5) = 3600.;
        m.swcomm2.ifldyn(7) = 1;
        m.swcomm2.iflbeg(7) = 7200.;
    };
    r.input = "WIND 1. 'field.dat' 1 1 2 1 FREE\n";
    r.files["field.dat"] = headings(1, "file") + headings(2, "time") + headings(1, "x") + rows() +
                           headings(1, "y") + rows(5);
    EXPECT_EQ(compare("wind", r), "");
    r.input = "WLEV 1. 'level.dat' 1 0 1 FREE\n";
    r.files["level.dat"] = headings(1, "time") + rows();
    EXPECT_EQ(compare("level", r), "");
    r.preset = [](model::Modules& m) {
        m.swcomm2.ifldyn(7) = 1;
        m.swcomm2.iflbeg(7) = 7200.;
    };
    EXPECT_EQ(compare("stationary-mode", r), "");
}

TEST(Sredep, Errors) {
    Readinp r;
    r.input = "BOT 1. 'field.dat' 1 0 FREE\n";
    r.files["field.dat"] = rows();
    r.preset = [](model::Modules& m) { m.swcomm2.leds(1) = 0; };
    EXPECT_EQ(compare("no-input-grid", r), "");
    r.preset = [](model::Modules& m) {
        m.swangriddata.grid_generator = model::SwanGriddata::meth_adcirc;
    };
    EXPECT_EQ(compare("adcirc", r), "");
    r.preset = [](model::Modules& m) { m.ocpcomm4.itest = 60; };
    EXPECT_EQ(compare("test-output", r), "");
    r.preset = [](model::Modules& m) {
        m.swcomm3.mcmvar = 9;
        m.swcomm3.jastd2 = 5;
        m.swcomm3.jastd3 = 6;
        m.m_genarr.astdf.allocate({kPoints}, 2.F);
    };
    r.input = "ASTD 1. 'field.dat'\n";
    EXPECT_EQ(compare("read-before", r), "");
    r.preset = [](model::Modules&) {};
    r.files["field.dat"] = rows().substr(0, 20);
    EXPECT_EQ(compare("short-file", r), "");
    r.files.clear();
    EXPECT_EQ(compare("missing-file", r), "");
    // Both on one line: no NWLINE moves the reader to the next.
    r.calls = 2;
    r.input = "BOT 1. 'field.dat' 1 0 FREE WLEVEL -1. 'level.dat' 1 0 FREE\n";
    r.files["field.dat"] = rows();
    r.files["level.dat"] = rows(9);
    EXPECT_EQ(compare("two-fields", r), "");
}

// The rest of the case's first command that starts with keyword, and its
// items.
std::vector<std::string> command(const std::string& input, const std::string& keyword,
                                 std::string& rest) {
    std::istringstream lines(input);
    for (std::string line; std::getline(lines, line);) {
        if (line.starts_with(keyword + " ")) {
            rest = line.substr(keyword.size() + 1) + "\n";
            std::istringstream items(line);
            std::vector<std::string> out;
            for (std::string item; items >> item;) {
                out.push_back(item);
            }
            return out;
        }
    }
    return {};
}

TEST(Sredep, Corpus) {
    for (const char* name :
         {"outer", "outer-wind", "inner", "transect", "transect-breaking-constant"}) {
        const std::string input = differential::corpus_file(std::string(name) + "/INPUT");
        std::string readinp;
        const std::vector<std::string> read = command(input, "READINP", readinp);
        std::string inpgrid;
        const std::vector<std::string> grid = command(input, "INPGRID", inpgrid);
        ASSERT_EQ(read.size(), 7U) << name;
        ASSERT_EQ(grid.size(), 12U) << name;
        Readinp r;
        r.input = readinp;
        const std::string bottom = read[3].substr(1, read[3].size() - 2);
        r.files[bottom] = differential::corpus_file(std::string(name) + "/" + bottom);
        // INPGRID BOTTOM REGULAR xp yp alp mx my dx dy EXCEPTION value.
        const int mx = std::stoi(grid[6]) + 1;
        const int my = std::stoi(grid[7]) + 1;
        r.preset = [mx, my](model::Modules& m) {
            m.swcomm2.mxg(1) = mx;
            m.swcomm2.myg(1) = my;
            m.swcomm2.excfld(1) = -999.F;
        };
        EXPECT_EQ(compare(name, r), "");
    }
}

}  // namespace
}  // namespace barracuda::swan
