// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INITVA against the reference, after INITIAL:
// - the default and the zero state, after COND and alone, on structured and
//   unstructured grids;
// - wave parameters: every spectral shape SWINIT and the presets give, MEAN
//   and PEAK turning the period's kind, both spreading conventions with
//   their default spread, a region of the grid, unstructured grids, the
//   periods outside the spectral grid or not positive, a missing CGRID or
//   bottom, and the test output;
// - hotstart files in free format, as BACKUP and SPECOUT write them: action
//   and variance densities, with and without time, the optional blocks and
//   their alternative names, comment lines, a wrong first line, counts that
//   differ from the grid's, directions that shift the spectra both ways,
//   NODATA and ZERO, a spectrum for a dry point, unstructured grids, the
//   test output, a missing file, and the names HOTSTART and RESTART;
// - unformatted hotstart files, as BACKUP writes them, with the same
//   variations where they apply, and UNF or BIN;
// - one file for all nodes (SINGLE) read by a node that holds part of the
//   grid, and the node number a parallel run appends to the file name.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "boundary/initva.hpp"
#include "fortran/io.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void initva_(float* ac2, const float* spcsig, const float* spcdir, const int* kgrpnt);

namespace barracuda::swan {
namespace {

constexpr int kMdc = 12;
constexpr int kMsc = 24;
constexpr int kTestUnit = 34;

// The computational grid. KGRPNT runs over IX fastest, with 1 for a dry
// point; pad elements come before KGRPNT(1,1), for the reads SWAN makes
// outside its bounds.
struct Grid {
    int mxc = 4;
    int myc = 3;
    std::vector<int> kgrpnt = {2, 3, 4, 1, 5, 6, 1, 7, 1, 8, 9, 10};
    int mcgrd = 10;
    int pad = 0;
    int optg = 1;
    int nverts = 0;
};

Grid unstructured() {
    Grid g;
    g.mxc = 6;
    g.myc = 1;
    g.kgrpnt = {1, 2, 3, 4, 5, 6};
    g.mcgrd = 6;
    g.optg = 5;
    g.nverts = 6;
    return g;
}

// The part of the regular grid from IX 2 to 4 that a node holds.
Grid subgrid() {
    Grid g;
    g.mxc = 3;
    g.kgrpnt = {0, 3, 4, 1, 6, 1, 7, 8, 9, 10};
    g.pad = 1;
    return g;
}

struct Init {
    // The rest of the command, which neither side opens, so both read it as
    // fort.31.
    std::string input;
    // Data files, by name.
    std::map<std::string, std::string> files;
    Grid grid;
    // Changes to SWAN's defaults before the call.
    std::function<void(model::Modules&)> preset = [](model::Modules&) {};
};

// SWAN's spectral grid: kMsc frequencies from 0.04 Hz, 10% apart, and kMdc
// directions on the full circle from ALPC.
void spectral_grid(model::Modules& m, std::vector<float>& spcsig, std::vector<float>& spcdir) {
    model::Swcomm3& c3 = m.swcomm3;
    c3.mdc = kMdc;
    c3.msc = kMsc;
    c3.fulcir = true;
    c3.ddir = c3.pi2 / static_cast<float>(kMdc);
    c3.frintf = std::log(1.1F);
    c3.frinth = std::sqrt(1.1F);
    float sigma = c3.pi2 * 0.04F;
    for (float& value : spcsig) {
        value = sigma;
        sigma = sigma * 1.1F;
    }
    for (int id = 1; id <= kMdc; ++id) {
        const float dir = c3.alpc + ((static_cast<float>(id) - 0.5F) * c3.ddir);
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
}

std::string compare(const std::string& label, const Init& init) {
    const Grid& g = init.grid;
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> spcsig(kMsc);
    std::vector<float> spcdir(static_cast<std::size_t>(kMdc) * 6);
    // Values neither side gives, so that whatever INITVA leaves shows.
    std::vector<float> ac2_port(static_cast<std::size_t>(kMdc) * kMsc *
                                static_cast<std::size_t>(g.mcgrd));
    for (std::size_t i = 0; i < ac2_port.size(); ++i) {
        ac2_port[i] = 0.25F + (0.001F * static_cast<float>(i % 997));
    }
    std::vector<float> ac2_ref = ac2_port;
    const int* kgrpnt = g.kgrpnt.data() + g.pad;

    differential::sides::Case c;
    c.files = init.files;
    c.files["fort." + std::to_string(differential::sides::kInputUnit)] = init.input;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        // RDINIT leaves the reader past the end of a line; NWLINE moves it to
        // the start of the next, which is the command file's first.
        m.ocpcomm1.karnr = 0;
        m.ocpcomm1.kar = " ";
        // Apart from the print file, to tell the two apart.
        m.ocpcomm4.prtest = kTestUnit;
        model::Swcomm3& c3 = m.swcomm3;
        c3.mxc = g.mxc;
        c3.myc = g.myc;
        c3.mcgrd = g.mcgrd;
        m.swcomm2.optg = g.optg;
        m.swangriddata.nverts = g.nverts;
        // A serial run's decomposition, as SWDECOMP leaves it.
        model::MParall& par = m.m_parall;
        par.mxcgl = g.mxc;
        par.mycgl = g.myc;
        par.mxf = 1;
        par.mxl = g.mxc;
        par.myf = 1;
        par.myl = g.myc;
        init.preset(m);
        spectral_grid(m, spcsig, spcdir);
    };
    c.reference = [&] {
        differential::store(m);
        initva_(ac2_ref.data(), spcsig.data(), spcdir.data(), kgrpnt);
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        initva(port_after, io, ac2_port.data(), spcsig.data(), spcdir.data(), kgrpnt);
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string ac2 = differential::mismatches<float>(ac2_port, ac2_ref);
        if (!ac2.empty()) {
            report += "AC2: " + ac2 + "\n";
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

// The points of a structured grid in the order of a hotstart file, IY
// running fastest, as KGRPNT indices.
std::vector<int> file_order(int mxc, int myc, const std::vector<int>& kgrpnt) {
    std::vector<int> order;
    for (int ix = 1; ix <= mxc; ++ix) {
        for (int iy = 1; iy <= myc; ++iy) {
            order.push_back(kgrpnt[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)]);
        }
    }
    return order;
}

// A JONSWAP-like spectrum peaked at 0.1 Hz and at 60 degrees, with noise:
// directions run fastest.
std::vector<float> shape(int seed) {
    std::mt19937 random(static_cast<unsigned>(seed));
    std::uniform_real_distribution<float> noise(0.8F, 1.2F);
    std::vector<float> values;
    for (int is = 1; is <= kMsc; ++is) {
        const double f = 0.04 * std::pow(1.1, is - 1);
        const double fp = 0.1 / f;
        const double ef = std::pow(fp, 5) * std::exp(-1.25 * std::pow(fp, 4));
        for (int id = 1; id <= kMdc; ++id) {
            const double theta = (2. * M_PI * (id - 0.5) / kMdc) - (M_PI / 3.);
            const double c = std::cos(theta);
            values.push_back(c > 0. ? static_cast<float>(ef * c * c * c * c) * noise(random) : 0.F);
        }
    }
    return values;
}

// What a hotstart file holds, with the defaults BACKUP writes for the
// regular grid.
struct Hot {
    std::string first = "SWAN   1";
    std::vector<std::string> comments = {"$   Data produced by SWAN version 41.51",
                                         "!   Project:              ;  run number:"};
    bool time = false;
    int itmopt = 1;
    std::string chtime = "20000101.120000";
    std::string locations = "LOCATIONS";
    int numpts = 12;
    std::string frequencies = "RFREQ";
    int numfre = kMsc;
    std::string directions = "CDIR";
    int numdir = kMdc;
    // The first direction, in degrees; the others follow every 30.
    float direction = 15.F;
    int nqua = 1;
    std::string quantity = "AcDens";
    std::string unit = "m2s/Hz/deg";
    // Per point: "NODATA", "ZERO", or "FACTOR" and a spectrum.
    std::vector<std::string> points;
    // The unformatted file's grid type and KGRPNT indices, 1 for no
    // spectrum.
    int optg = 1;
    std::vector<int> indices;
};

// Labels from KGRPNT: NODATA for a dry point and FACTOR for a wet one, with
// ZERO for the wet point given.
std::vector<std::string> labels(const std::vector<int>& indices, int zero) {
    std::vector<std::string> points;
    points.reserve(indices.size());
    for (const int indx : indices) {
        points.emplace_back(indx == 1 ? "NODATA" : indx == zero ? "ZERO" : "FACTOR");
    }
    return points;
}

// One field, or a line of fields.
template <typename... Args>
std::string field(std::format_string<Args...> format, Args&&... values) {
    return std::format(format, std::forward<Args>(values)...);
}
template <typename... Args>
std::string line(std::format_string<Args...> format, Args&&... values) {
    return std::format(format, std::forward<Args>(values)...) + "\n";
}

// FORMAT (A, T41, A).
std::string labelled(const std::string& item, const std::string& comment) {
    std::string text = item;
    text.resize(40, ' ');
    return text + comment + "\n";
}

// The file in free format, as BACKUP writes it, and WRSPEC its spectra:
// integers to be multiplied by the factor.
std::string free_format(const Hot& h) {
    std::string text = labelled(h.first, "Swan standard file, version");
    for (const std::string& comment : h.comments) {
        text += comment + "\n";
    }
    if (h.time) {
        text += labelled("TIME", "time-dependent data");
        text += labelled(field("{:6d}", h.itmopt), "time coding option");
    }
    if (!h.locations.empty()) {
        text += labelled(h.locations, "locations in x-y-space");
        text += labelled(field("{:8d}{:6d}{:6d}", h.numpts, 4, 3), "number of locations");
        for (int ip = 1; ip <= h.numpts; ++ip) {
            text += line("{:14.4f}{:14.4f}", 250. * ip, 4000. - (125. * ip));
        }
    }
    if (!h.frequencies.empty()) {
        text += labelled(h.frequencies, "relative frequencies in Hz");
        text += labelled(field("{:6d}", h.numfre), "number of frequencies");
        for (int is = 1; is <= h.numfre; ++is) {
            text += line("{:10.4f}", 0.04 * std::pow(1.1, is - 1));
        }
    }
    if (!h.directions.empty()) {
        text += labelled(h.directions, "spectral Cartesian directions in degr");
        text += labelled(field("{:6d}", h.numdir), "number of directions");
        for (int id = 1; id <= h.numdir; ++id) {
            text += line("{:10.4f}", static_cast<double>(h.direction) + (30. * (id - 1)));
        }
    }
    text += "QUANT\n";
    text += labelled(field("{:6d}", h.nqua), "number of quantities in table");
    text += labelled(h.quantity, "action densities");
    text += labelled(h.unit, "unit");
    text += labelled("0.", "exception value");
    if (h.time) {
        std::string chtime = h.chtime;
        chtime.resize(18, ' ');
        text += labelled(chtime, "date and time");
    }
    int seed = 0;
    for (const std::string& point : h.points) {
        text += point + "\n";
        if (point != "FACTOR") {
            continue;
        }
        ++seed;
        text += line("{:18.8E}", 1.2345678E-05 * seed);
        const std::vector<float> values = shape(seed);
        auto value = values.begin();
        for (int is = 0; is < kMsc; ++is) {
            for (int id = 0; id < kMdc; ++id) {
                text += field("{:5d}", std::lround(9900. * static_cast<double>(*value++)));
            }
            text += "\n";
        }
    }
    return text;
}

// The bytes of a value, and a sequential unformatted record of them, as
// gfortran writes it.
template <typename T>
std::string bytes(const T& value) {
    std::string b(sizeof value, '\0');
    std::memcpy(b.data(), &value, sizeof value);
    return b;
}
std::string text(std::string s, std::size_t length) {
    s.resize(length, ' ');
    return s;
}
std::string record(const std::string& payload) {
    const auto length = static_cast<std::uint32_t>(payload.size());
    return bytes(length) + payload + bytes(length);
}

// The file unformatted, as BACKUP writes it, with the spectra of shape().
std::string unformatted(const Hot& h, int nstatm) {
    std::string b = record(text("SWAN 41.51", 20));
    b += record(text("hiyori", 16) + text("A1", 4));
    b += record(bytes(nstatm));
    if (nstatm == 1) {
        b += record(bytes(h.itmopt));
    }
    b += record(bytes(h.optg));
    b += record(h.optg != 5 ? bytes(h.numpts) + bytes(4) + bytes(3) : bytes(h.numpts));
    for (int ip = 1; ip <= h.numpts; ++ip) {
        b += record(bytes(250.F * static_cast<float>(ip)) +
                    bytes(4000.F - (125.F * static_cast<float>(ip))));
    }
    b += record(bytes(h.numfre));
    for (int is = 1; is <= h.numfre; ++is) {
        b += record(bytes(0.04F * std::pow(1.1F, static_cast<float>(is - 1))));
    }
    b += record(bytes(h.numdir));
    for (int id = 1; id <= h.numdir; ++id) {
        b += record(bytes(h.direction + (30.F * static_cast<float>(id - 1))));
    }
    if (nstatm == 1) {
        b += record(text(h.chtime, 20));
    }
    int seed = 0;
    for (const int indx : h.indices) {
        if (h.optg != 5) {
            b += record(bytes(indx));
        }
        if (indx != 1) {
            std::string payload;
            for (const float value : shape(++seed)) {
                payload += bytes(0.01F * value);
            }
            b += record(payload);
        }
    }
    return b;
}

Hot regular_hot() {
    Hot h;
    const Grid g;
    h.indices = file_order(g.mxc, g.myc, g.kgrpnt);
    h.points = labels(h.indices, 6);
    return h;
}

TEST(Initva, Default) {
    Init init;
    for (const char* input : {"\n", "DEFAULT\n", "COND DEF\n", "COND\n", "FOO\n"}) {
        init.input = input;
        EXPECT_EQ(compare(std::string("input: ") + input, init), "");
    }
}

TEST(Initva, Zero) {
    Init init;
    init.input = "ZERO\n";
    EXPECT_EQ(compare("zero", init), "");
    init.input = "COND ZERO\n";
    EXPECT_EQ(compare("cond-zero", init), "");
    init.grid = unstructured();
    EXPECT_EQ(compare("unstructured", init), "");
}

// SSHAPE stops at GAMMAF, which it does not call yet, for a spreading power
// below 12 and for ITEST 100 or more, so the cases that reach it give narrow
// spreads; the default spreads come with the cases that do not reach it.
TEST(Initva, Parameters) {
    Init init;
    init.input = "PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("jonswap", init), "");
    init.input = "PAR 1.5 MEAN 8. 45. 12.\n";
    EXPECT_EQ(compare("mean", init), "");
    init.preset = [](model::Modules& m) { m.swcomm3.fshape = -2; };
    init.input = "PAR HSIG=2.0 PEAK PER=9. DIR=120. DD=15. IX1=1 IX2=2 IY1=0 IY2=1\n";
    EXPECT_EQ(compare("peak-region", init), "");
    init.input = "PAR 2.0 9. 120. 15. 2 3 1\n";
    EXPECT_EQ(compare("region-to-the-end", init), "");
    init.input = "PAR 1.2 MEAN 7. 200. 14.\n";
    EXPECT_EQ(compare("mean-kept", init), "");
    for (const int fshape : {1, -1, 3, 4, -4, 5}) {
        init.preset = [fshape](model::Modules& m) {
            m.swcomm3.fshape = fshape;
            m.swcomm3.pshape(2) = 0.02F;
            m.swcomm3.pshape(3) = 20.F;
        };
        init.input = "PAR 0.8 12. 30. 12.\n";
        EXPECT_EQ(compare("shape" + std::to_string(fshape), init), "");
    }
    init.preset = [](model::Modules& m) { m.swcomm3.dshape = 1; };
    init.input = "PAR 1. 7. 200. 12.\n";
    EXPECT_EQ(compare("degrees", init), "");
    init.preset = [](model::Modules&) {};
    init.grid = unstructured();
    init.input = "PAR 1.5 10. 270. 15. 1 2 1 2\n";
    EXPECT_EQ(compare("unstructured", init), "");
    init.grid = Grid();
    init.preset = [](model::Modules& m) { m.ocpcomm4.itest = 99; };
    init.input = "PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("test-output", init), "");
}

TEST(Initva, ParameterErrors) {
    Init init;
    // Outside the spectral grid, and just inside its first and last bins.
    for (const char* period : {"30.", "2.", "24.", "2.9"}) {
        init.input = std::string("PAR 1.5 ") + period + " 270. 15.\n";
        EXPECT_EQ(compare(std::string("period") + period, init), "");
    }
    init.grid.mcgrd = 1;
    init.input = "PAR 1.5 10. 270.\n";
    EXPECT_EQ(compare("no-bottom", init), "");
    init.grid = Grid();
    init.grid.mxc = 0;
    init.grid.myc = 0;
    init.grid.kgrpnt.clear();
    init.grid.mcgrd = 0;
    EXPECT_EQ(compare("no-grid", init), "");
    init.preset = [](model::Modules& m) { m.swcomm3.dshape = 1; };
    EXPECT_EQ(compare("no-grid-degrees", init), "");
    init.preset = [](model::Modules&) {};
    for (const char* period : {"0.", "-5."}) {
        init.input = std::string("PAR 1.5 ") + period + " 270.\n";
        EXPECT_EQ(compare(std::string("no-grid-period") + period, init), "");
    }
    init.input = "PAR\n";
    EXPECT_EQ(compare("no-values", init), "");
}

TEST(Initva, FreeHotfile) {
    Init init;
    init.files["hot.dat"] = free_format(regular_hot());
    init.input = "HOTSTART 'hot.dat'\n";
    EXPECT_EQ(compare("action", init), "");
    init.input = "RESTART 'hot.dat' FREE\n";
    EXPECT_EQ(compare("restart", init), "");
    init.input = "HOTS MULT 'hot.dat'\n";
    EXPECT_EQ(compare("multiple", init), "");
    init.preset = [](model::Modules& m) { m.ocpcomm4.itest = 200; };
    EXPECT_EQ(compare("test-output", init), "");
    init.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    EXPECT_EQ(compare("no-time-info", init), "");

    Hot h = regular_hot();
    h.time = true;
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("time", init), "");
    h.itmopt = 3;
    h.chtime = "01/02/00 01:00:00";
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("time-option-3", init), "");
    init.preset = [](model::Modules&) {};
    EXPECT_EQ(compare("time-ignored", init), "");

    h = regular_hot();
    h.quantity = "VaDens";
    h.unit = "m2/Hz/degr";
    h.locations = "LONLAT";
    h.frequencies = "AFREQ";
    h.directions = "NDIR";
    h.comments = {"$ one", "$ two", "! three"};
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("variance", init), "");
    h.locations = "";
    h.frequencies = "";
    h.directions = "";
    h.first = "SWAM   1";
    h.comments = {};
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("bare", init), "");
}

TEST(Initva, FreeHotfileErrors) {
    Init init;
    init.input = "HOTS 'hot.dat'\n";
    Hot h = regular_hot();
    h.numpts = 11;
    h.numfre = kMsc + 1;
    h.numdir = kMdc - 1;
    h.nqua = 2;
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("counts", init), "");
    // A spectrum for the last point, which is dry.
    init.grid.kgrpnt.back() = 1;
    h = regular_hot();
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("dry-point", init), "");
    init.grid = Grid();
    init.files.clear();
    EXPECT_EQ(compare("missing-file", init), "");
    init.grid.mxc = 0;
    init.grid.myc = 0;
    init.grid.kgrpnt.clear();
    init.grid.mcgrd = 1;
    h.points.clear();
    h.numpts = 0;
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("no-grid", init), "");
}

TEST(Initva, FreeHotfileDirections) {
    Init init;
    init.input = "HOTS 'hot.dat'\n";
    Hot h = regular_hot();
    for (const float direction : {75.F, -45.F, 29.F, 1.F, 165.F}) {
        h.direction = direction;
        init.files["hot.dat"] = free_format(h);
        EXPECT_EQ(compare("first" + std::to_string(direction), init), "");
    }
    h.quantity = "VaDens";
    h.unit = "m2/Hz/degr";
    h.direction = -45.F;
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("variance-shifted", init), "");
    // On a grid turned by ALPC, which SWAN takes in degrees here: the first
    // direction lies 60 degrees from the grid's 45.
    init.preset = [](model::Modules& m) { m.swcomm3.alpc = 0.5236F; };
    h.direction = 105.F;
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("turned", init), "");
}

TEST(Initva, FreeHotfileUnstructured) {
    Init init;
    init.grid = unstructured();
    init.input = "HOTS 'hot.dat'\n";
    Hot h;
    h.numpts = 6;
    h.points = {"FACTOR", "NODATA", "FACTOR", "ZERO", "FACTOR", "FACTOR"};
    init.files["hot.dat"] = free_format(h);
    EXPECT_EQ(compare("action", init), "");
    h.quantity = "VaDens";
    h.unit = "m2/Hz/degr";
    h.direction = 75.F;
    init.files["hot.dat"] = free_format(h);
    init.preset = [](model::Modules& m) { m.ocpcomm4.itest = 200; };
    EXPECT_EQ(compare("variance-shifted", init), "");
}

TEST(Initva, UnformattedHotfile) {
    Init init;
    const Hot h = regular_hot();
    init.files["hot.bin"] = unformatted(h, 0);
    init.input = "HOTS 'hot.bin' UNF\n";
    EXPECT_EQ(compare("stationary", init), "");
    init.input = "HOTS SING 'hot.bin' BIN\n";
    EXPECT_EQ(compare("single", init), "");
    init.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    EXPECT_EQ(compare("no-time-info", init), "");
    init.files["hot.bin"] = unformatted(h, 1);
    EXPECT_EQ(compare("time", init), "");
    init.preset = [](model::Modules& m) { m.ocpcomm4.itest = 200; };
    EXPECT_EQ(compare("time-ignored", init), "");

    Hot shifted = h;
    shifted.direction = -45.F;
    init.files["hot.bin"] = unformatted(shifted, 0);
    EXPECT_EQ(compare("shifted", init), "");

    init.grid = unstructured();
    Hot vertices;
    vertices.optg = 5;
    vertices.numpts = 6;
    vertices.indices = {2, 2, 2, 2, 2, 2};
    init.files["hot.bin"] = unformatted(vertices, 0);
    EXPECT_EQ(compare("unstructured", init), "");
}

TEST(Initva, UnformattedHotfileErrors) {
    Init init;
    init.input = "HOTS 'hot.bin' UNF\n";
    Hot h = regular_hot();
    h.optg = 3;
    h.numpts = 11;
    h.numfre = kMsc + 1;
    h.numdir = kMdc - 1;
    init.files["hot.bin"] = unformatted(h, 0);
    EXPECT_EQ(compare("counts", init), "");
    // No spectrum for a wet point, and one for the last point, which is dry.
    init.grid.kgrpnt.back() = 1;
    h = regular_hot();
    h.indices[4] = 1;
    init.files["hot.bin"] = unformatted(h, 0);
    EXPECT_EQ(compare("indices", init), "");
    init.preset = [](model::Modules& m) { m.ocpcomm4.itest = 200; };
    EXPECT_EQ(compare("indices-test-output", init), "");
    init.grid = Grid();
    init.files.clear();
    EXPECT_EQ(compare("missing-file", init), "");
}

TEST(Initva, SingleHotfileOnSubgrid) {
    Init init;
    init.grid = subgrid();
    init.preset = [](model::Modules& m) {
        model::MParall& par = m.m_parall;
        par.mxcgl = 4;
        par.mxf = 2;
        par.mxl = 4;
    };
    Hot h = regular_hot();
    init.files["hot.dat"] = free_format(h);
    init.input = "HOTS SINGLE 'hot.dat'\n";
    EXPECT_EQ(compare("free", init), "");
    init.files["hot.bin"] = unformatted(h, 0);
    init.input = "HOTS SINGLE 'hot.bin' UNF\n";
    EXPECT_EQ(compare("unformatted", init), "");
    // One spectrum outside the node's part is missing.
    h.indices[1] = 1;
    init.files["hot.bin"] = unformatted(h, 0);
    EXPECT_EQ(compare("unformatted-missing", init), "");
}

TEST(Initva, ParallelFileName) {
    Init init;
    init.preset = [](model::Modules& m) {
        m.m_parall.parll = true;
        m.m_parall.inode = 7;
    };
    init.files["hot.dat-007"] = free_format(regular_hot());
    init.input = "HOTS 'hot.dat'\n";
    EXPECT_EQ(compare("multiple", init), "");
    init.files["hot.dat"] = init.files["hot.dat-007"];
    init.input = "HOTS SING 'hot.dat'\n";
    EXPECT_EQ(compare("single", init), "");
}

}  // namespace
}  // namespace barracuda::swan
