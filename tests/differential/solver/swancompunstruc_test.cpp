// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCompUnstruc at its call site. SWMAIN runs each case of the unstructured
// corpus, and the link option --wrap=swancompunstruc_ routes its call of
// SwanCompUnstruc through __wrap_swancompunstruc_ below. That runs the port,
// with the CPU backend, on a copy of the reference's module state and
// arguments, then the reference itself, and records every difference: in the
// arguments, in the module state, the mesh's tags and active vertices
// included, and in what each side wrote to the PRINT file and the screen. The
// PRINT file has a line for each iteration, so the iteration counts must match
// too.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "shuffled_levels.hpp"
#include "solver/snapshots.hpp"
#include "solver/solver.hpp"
#include "solver/swancompunstruc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/modules_bridge_detail.hpp"
#include "support/snapshots.hpp"

namespace {
using barracuda::differential::detail::Descriptor;
}  // namespace

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void __real_swancompunstruc_(float* ac2, float* ac1, float* compda, float* spcsig, float* spcdir,
                             int* xytst, int* cross, int* it);
void __wrap_swancompunstruc_(float* ac2, float* ac1, float* compda, float* spcsig, float* spcdir,
                             int* xytst, int* cross, int* it);
void __real_swread_(char* comput, std::size_t comput_len);
void __wrap_swread_(char* comput, std::size_t comput_len);
extern Descriptor<3> __m_genarr_MOD_ac2;
extern Descriptor<2> __m_genarr_MOD_spcdir;
extern Descriptor<1> __m_genarr_MOD_spcsig;
extern Descriptor<1> __m_genarr_MOD_xytst;
extern float __swcomm3_MOD_pnums[barracuda::model::Swcomm3::mnums];
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void swinitmpi_();
void swmain_();
void swexitmpi_();
// tests/differential/command/swread_scrub.f90.
void swread_scrub();
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;

constexpr const char* kScreen = "screen.txt";
constexpr const char* kReport = "report.txt";

// How a run of SWMAIN calls the port.
struct Mode {
    // PNUMS(21) for both sides, if set: 2 selects the stopping criterion of
    // SWACC's infinity norms, which SWAN's NUMERIC command never sets.
    std::optional<float> pnums21 = std::nullopt;
    // Whether the port reports to Snapshots, whose reports are checked.
    bool snapshots = false;
    // If not 0, the seed of a second run of the port at each call, on copies
    // of its state, after the reference's: its work at the vertices in
    // shuffled refined levels (shuffled_levels.hpp), which must leave AC2 and
    // COMPDA after each sweep, and everything at the end, as the first run.
    unsigned shuffled = 0;
};

// What the wrapper finds in one run of SWMAIN.
struct Findings {
    Mode mode;
    int calls = 0;
    std::vector<std::string> differences;
};

Findings& findings() {
    static Findings found;
    return found;
}

// The bytes of a file from offset on.
std::string bytes_from(const std::string& path, std::uintmax_t offset) {
    std::ifstream file(path, std::ios::binary);
    file.seekg(static_cast<std::streamoff>(offset));
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::uintmax_t size_of(const std::string& path) {
    std::error_code error;
    const std::uintmax_t size = fs::file_size(path, error);
    return error ? 0 : size;
}

// Empty when the texts agree; otherwise the first line where they part.
std::string text_difference(const std::string& port, const std::string& reference) {
    if (port == reference) {
        return {};
    }
    std::istringstream p(port);
    std::istringstream r(reference);
    std::string port_line;
    std::string reference_line;
    for (int line = 1;; ++line) {
        const bool more_port = static_cast<bool>(std::getline(p, port_line));
        const bool more_reference = static_cast<bool>(std::getline(r, reference_line));
        if (!more_port || !more_reference || port_line != reference_line) {
            return "line " + std::to_string(line) + ": port \"" +
                   (more_port ? port_line : "<end>") + "\", reference \"" +
                   (more_reference ? reference_line : "<end>") + "\"";
        }
    }
}

// The units of text files both sides write: PRINT, and ERRPTS from TEST
// level 30 on.
std::vector<int> text_units(const model::Modules& m) {
    std::vector<int> units{m.ocpcomm4.printf};
    if (m.swcomm1.errpts > 0) {
        units.push_back(m.swcomm1.errpts);
    }
    return units;
}

// The port's file of a text unit.
std::string port_file(int unit) {
    return "port-" + std::to_string(unit) + ".txt";
}

// The port's units: a file of its own for each text unit, and the screen,
// which it shares with the reference.
fortran::Io& port_io(const std::vector<int>& units) {
    static fortran::Io io;
    for (const int unit : units) {
        if (!io.inquire_unit(unit).opened) {
            (void)io.open({.unit = unit, .file = port_file(unit)});
        }
    }
    return io;
}

template <typename T>
void note_mismatches(const std::string& what, const T* port, const T* reference, std::size_t n) {
    const std::string mismatch =
        differential::mismatches(std::span<const T>(port, n), std::span<const T>(reference, n));
    if (!mismatch.empty()) {
        findings().differences.push_back(what + ": " + mismatch);
    }
}

// What the port reports to its Snapshots port, in order: the vertices of a
// sweep, or, with sweep 0, the end of an iteration.
struct Report {
    int iter = 0;
    int swpdir = 0;
    std::vector<GridPoint> points{};
    Fields fields{};
};

class Reports final : public Snapshots {
public:
    void sweep(int iter, int swpdir, std::span<const GridPoint> points,
               const Fields& fields) override {
        entries.push_back({.iter = iter,
                           .swpdir = swpdir,
                           .points = std::vector<GridPoint>(points.begin(), points.end()),
                           .fields = fields});
    }

    void iteration(int iter, float /*accur*/, const Fields& fields) override {
        entries.push_back({.iter = iter, .swpdir = 0, .points = {}, .fields = fields});
    }

    std::vector<Report> entries;
};

// What is wrong with the reports of a computation on m's mesh with arrays
// expected: each iteration's sweeps, in turn, each over the vertices of FLIST
// from its first front to its last, then the iteration's end.
std::vector<std::string> report_problems(const std::vector<Report>& entries,
                                         const model::Modules& m, const Fields& expected) {
    std::vector<std::string> problems;
    const auto& cd = m.swancompdata;
    int iter = 1;
    int swpdir = 1;
    for (const Report& report : entries) {
        const std::string at = "snapshot of iteration " + std::to_string(report.iter) + ", sweep " +
                               std::to_string(report.swpdir) + ": ";
        if (report.iter != iter) {
            problems.push_back(at + "iteration " + std::to_string(iter) + " expected");
        }
        const Fields& f = report.fields;
        if (f.mdc != expected.mdc || f.msc != expected.msc || f.mcgrd != expected.mcgrd ||
            f.mcmvar != expected.mcmvar || f.ac2 != expected.ac2 || f.compda != expected.compda) {
            problems.push_back(at + "not the computation's arrays");
        }
        if (report.swpdir == 0) {
            if (swpdir == 1) {
                problems.push_back(at + "an iteration without sweeps");
            }
            iter = iter + 1;
            swpdir = 1;
            continue;
        }
        if (report.swpdir != swpdir || report.swpdir > m.swangriddata.nsweep) {
            problems.push_back(at + "sweep " + std::to_string(swpdir) + " expected");
            break;
        }
        swpdir = swpdir + 1;
        std::vector<GridPoint> vertices;
        const int last = cd.fptr(cd.nfront(report.swpdir) + 1, report.swpdir) - 1;
        for (int kvert = cd.fptr(1, report.swpdir); kvert <= last; ++kvert) {
            const int ivert = cd.flist(kvert, report.swpdir);
            vertices.push_back({.ix = ivert, .iy = 1, .kc = ivert});
        }
        if (report.points != vertices) {
            problems.push_back(at + "not FLIST's vertices");
        }
    }
    if (entries.empty() || entries.back().swpdir != 0) {
        problems.emplace_back("snapshots: no end of a last iteration");
    }
    return problems;
}

// The port's SwanCompUnstruc and then the reference's, on one state and the
// same arguments, and the differences between their results.
void compare_swancompunstruc(float* ac2, float* ac1, float* compda, float* spcsig, float* spcdir,
                             int* xytst, int* cross, int* it) {
    auto& found = findings();
    const std::string call = "call " + std::to_string(found.calls) + ", ";
    const auto note = [&](const std::string& what) { found.differences.push_back(call + what); };

    // The mode's PNUMS(21) goes to the reference before the port copies its
    // state, and the reference gets its own back after the call.
    const float pnums21 = __swcomm3_MOD_pnums[20];
    if (found.mode.pnums21) {
        __swcomm3_MOD_pnums[20] = *found.mode.pnums21;
    }

    auto port = std::make_unique<model::Modules>();
    differential::load(*port);
    const auto& c3 = port->swcomm3;
    const auto& o4 = port->ocpcomm4;
    const auto& mesh = port->swangriddata;
    auto& genarr = port->m_genarr;

    // SWMAIN passes M_GENARR's AC2, SPCSIG, SPCDIR and XYTST, so the port gets
    // its copies of those, and its own AC1, COMPDA and CROSS, of which the
    // port gets copies.
    if (ac2 != __m_genarr_MOD_ac2.base_addr || spcdir != __m_genarr_MOD_spcdir.base_addr ||
        spcsig != __m_genarr_MOD_spcsig.base_addr || xytst != __m_genarr_MOD_xytst.base_addr) {
        note("an argument is not M_GENARR's array");
    }
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto nverts = static_cast<std::size_t>(mesh.nverts);
    if (c3.mcgrd != mesh.nverts) {
        note("MCGRD is not NVERTS");
    }
    // SWMAIN gives AC1 elements only for a nonstationary run of more than
    // one iteration a step or for the S&L scheme, and CROSS, one element a
    // face, only with obstacles.
    const bool ac1_allocated = (c3.nstatm == 1 && c3.mxitns > 1) || port->swcomm4.propsc == 3;
    const std::size_t n_ac1 = ac1_allocated ? mdc * msc * nverts : 0;
    const std::size_t n_compda = nverts * static_cast<std::size_t>(c3.mcmvar);
    const std::size_t n_cross = c3.numobs > 0 ? static_cast<std::size_t>(mesh.nfaces) : 0;
    std::vector<float> port_ac1(ac1, ac1 + n_ac1);
    std::vector<float> port_compda(compda, compda + n_compda);
    std::vector<int> port_cross(cross, cross + n_cross);
    if (o4.prtest != o4.printf) {
        note("PRTEST is not PRINTF");
    }

    // Where each side's output of this call starts.
    const std::vector<int> units = text_units(*port);
    fortran::Io& io = port_io(units);
    std::vector<std::string> reference_files;
    std::vector<std::uintmax_t> port_starts;
    std::vector<std::uintmax_t> reference_starts;
    (void)differential::io::reference_flush(o4.screen);
    for (const int unit : units) {
        (void)differential::io::reference_flush(unit);
        reference_files.push_back(differential::io::reference_inquire_unit(unit).name);
        port_starts.push_back(size_of(port_file(unit)));
        reference_starts.push_back(size_of(reference_files.back()));
    }
    const std::uintmax_t screen_start = size_of(kScreen);

    // The shuffled run's copies of the port's state.
    const bool shuffled = found.mode.shuffled != 0;
    std::unique_ptr<model::Modules> copy;
    std::vector<float> copy_ac1;
    std::vector<float> copy_compda;
    std::vector<int> copy_cross;
    if (shuffled) {
        copy = std::make_unique<model::Modules>(*port);
        copy_ac1 = port_ac1;
        copy_compda = port_compda;
        copy_cross = port_cross;
    }

    backend::cpu::CpuBackend backend;
    Reports reports;
    differential::Recorder recorder;
    Snapshots* snapshots = nullptr;
    if (shuffled) {
        snapshots = &recorder;
    } else if (found.mode.snapshots) {
        snapshots = &reports;
    }
    const Solver solver{.backend = &backend, .snapshots = snapshots};
    swancompunstruc(*port, io, solver, genarr.ac2.data(), port_ac1.data(), port_compda.data(),
                    genarr.spcsig.data(), genarr.spcdir.data(), genarr.xytst.data(),
                    port_cross.data(), *it);
    (void)io.flush(o4.screen);
    for (const int unit : units) {
        (void)io.flush(unit);
    }
    const std::uintmax_t screen_middle = size_of(kScreen);

    __real_swancompunstruc_(ac2, ac1, compda, spcsig, spcdir, xytst, cross, it);
    (void)differential::io::reference_flush(o4.screen);
    for (const int unit : units) {
        (void)differential::io::reference_flush(unit);
    }

    note_mismatches(call + "AC1", port_ac1.data(), ac1, n_ac1);
    note_mismatches(call + "COMPDA", port_compda.data(), compda, n_compda);
    note_mismatches(call + "CROSS", port_cross.data(), cross, n_cross);
    auto reference = std::make_unique<model::Modules>();
    differential::load(*reference);
    for (const std::string& field : differential::differences(*port, *reference)) {
        note(field);
    }

    const std::string screen = bytes_from(kScreen, screen_start);
    const auto port_screen = static_cast<std::size_t>(screen_middle - screen_start);
    const std::string screen_difference =
        text_difference(screen.substr(0, port_screen), screen.substr(port_screen));
    if (!screen_difference.empty()) {
        note("screen " + screen_difference);
    }
    for (std::size_t i = 0; i < units.size(); ++i) {
        const std::string difference =
            text_difference(bytes_from(port_file(units[i]), port_starts[i]),
                            bytes_from(reference_files[i], reference_starts[i]));
        if (!difference.empty()) {
            note(reference_files[i] + " " + difference);
        }
    }

    if (found.mode.snapshots) {
        const Fields expected{.mdc = c3.mdc,
                              .msc = c3.msc,
                              .mcgrd = mesh.nverts,
                              .mcmvar = c3.mcmvar,
                              .ac2 = genarr.ac2.data(),
                              .compda = port_compda.data()};
        for (const std::string& problem : report_problems(reports.entries, *port, expected)) {
            note(problem);
        }
    }

    if (shuffled) {
        differential::ShuffledLevelsBackend levels(found.mode.shuffled + found.calls, 4);
        differential::Recorder shuffled_recorder;
        const Solver shuffled_solver{.backend = &levels, .snapshots = &shuffled_recorder};
        fortran::Io scratch;
        swancompunstruc(*copy, scratch, shuffled_solver, copy->m_genarr.ac2.data(), copy_ac1.data(),
                        copy_compda.data(), copy->m_genarr.spcsig.data(),
                        copy->m_genarr.spcdir.data(), copy->m_genarr.xytst.data(),
                        copy_cross.data(), *it);
        if (const auto at =
                differential::parting(recorder.records(), shuffled_recorder.records())) {
            note("shuffled levels: " +
                 differential::describe_parting(recorder.records(), shuffled_recorder.records(),
                                                *at, "the CPU backend", "shuffled levels"));
        }
        note_mismatches(call + "shuffled levels, AC2", copy->m_genarr.ac2.data(), genarr.ac2.data(),
                        static_cast<std::size_t>(genarr.ac2.size()));
        note_mismatches(call + "shuffled levels, COMPDA", copy_compda.data(), port_compda.data(),
                        n_compda);
        for (const std::string& field : differential::differences(*copy, *port)) {
            note("shuffled levels: " + field);
        }
        if (!levels.untracked().empty()) {
            note("shuffled levels: vertices set " + std::to_string(levels.untracked().size()) +
                 " other bytes of the Sweep, the first at offset " +
                 std::to_string(levels.untracked().front()));
        }
    }

    __swcomm3_MOD_pnums[20] = pnums21;
}

}  // namespace
}  // namespace barracuda::swan

extern "C" void __wrap_swancompunstruc_(float* ac2, float* ac1, float* compda, float* spcsig,
                                        float* spcdir, int* xytst, int* cross, int* it) {
    auto& found = barracuda::swan::findings();
    ++found.calls;
    barracuda::swan::compare_swancompunstruc(ac2, ac1, compda, spcsig, spcdir, xytst, cross, it);
}

// SWMAIN's SWREAD, then the scrub of the list nodes' components that it
// leaves undefined, such as an obstacle's TRCF1D, as SWREAD's own test does,
// so that the wrapper above can load them. SWPREP, which runs after, sets
// those that the run uses.
extern "C" void __wrap_swread_(char* comput, std::size_t comput_len) {
    __real_swread_(comput, comput_len);
    swread_scrub();
}

namespace barracuda::swan {
namespace {

// Runs SWAN on the case in the current directory, as PROGRAM SWAN does, and
// writes the number of SwanCompUnstruc calls and what the wrapper found to
// kReport.
void run_swan(const Mode& mode) {
    // Both sides write the screen to fd 1, so its output goes to one file.
    const int screen = ::open(kScreen, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (screen < 0 || ::dup2(screen, STDOUT_FILENO) < 0) {
        std::perror(kScreen);
        std::exit(1);
    }
    (void)::close(screen);
    findings().mode = mode;
    swinitmpi_();
    swmain_();
    swexitmpi_();
    std::ofstream report(kReport);
    report << findings().calls << '\n';
    for (const std::string& difference : findings().differences) {
        report << difference << '\n';
    }
}

class SwanCompUnstruc : public ::testing::Test {
protected:
    void SetUp() override {
        root_ = fs::current_path() / "swancompunstruc_test" /
                ::testing::UnitTest::GetInstance()->current_test_info()->name();
        std::error_code error;
        fs::remove_all(root_, error);
        fs::create_directories(root_);
    }
    // A failing case's directory stays for inspection. swancompunstruc_test/
    // stays too: tests in other processes may be creating their directories
    // in it.
    void TearDown() override {
        if (!HasFailure()) {
            std::error_code error;
            fs::remove_all(root_, error);
        }
    }

    // A fresh copy of corpus case name, with each first text of edits in its
    // INPUT replaced by the second, one occurrence each, in turn. A case that
    // still asks for DISSIP then asks for every quantity of ADDDIS: SWAN gives
    // those not asked for one shared column of COMPDA, whose additions the
    // reference's ADDDIS interleaves, as Fortran lets gfortran assume that its
    // arguments are distinct arrays (as swcomp_test.cpp's cases do).
    fs::path copy_case(const std::string& name,
                       const std::vector<std::pair<std::string, std::string>>& edits = {}) {
        const fs::path dir = root_ / name;
        fs::copy(fs::path(BARRACUDA_CORPUS_DIR) / name, dir, fs::copy_options::recursive);
        std::string input = bytes_from((dir / "INPUT").string(), 0);
        for (const auto& [from, to] : edits) {
            const std::size_t at = input.find(from);
            EXPECT_NE(at, std::string::npos) << from;
            if (at != std::string::npos) {
                input.replace(at, from.size(), to);
            }
        }
        const std::string dissip = "QB DISSIP";
        if (const std::size_t at = input.find(dissip); at != std::string::npos) {
            input.replace(at, dissip.size(),
                          "QB DISSIP LEA &\n"
                          "DISB DISSU DISW DISV DISTU DISM DISSW DISI &\n"
                          "GENE GENW REDI REDQ REDT REDB REDC &\n"
                          "PROPA PROPX PROPT PROPS RADS");
        }
        std::ofstream(dir / "INPUT", std::ios::binary) << input;
        return dir;
    }

    // Scales the coordinates of each vertex of the Triangle mesh in dir,
    // mesh.node, by factor.
    static void scale_mesh(const fs::path& dir, double factor) {
        std::ifstream in(dir / "mesh.node");
        int nodes = 0;
        int dimension = 0;
        int attributes = 0;
        int markers = 0;
        in >> nodes >> dimension >> attributes >> markers;
        std::ostringstream out;
        out << nodes << ' ' << dimension << ' ' << attributes << ' ' << markers << '\n';
        out << std::fixed << std::setprecision(8);
        for (int node = 0; node < nodes; ++node) {
            int number = 0;
            double x = 0.;
            double y = 0.;
            in >> number >> x >> y;
            out << number << ' ' << x * factor << ' ' << y * factor;
            for (int k = 0; k < attributes + markers; ++k) {
                std::string value;
                in >> value;
                out << ' ' << value;
            }
            out << '\n';
        }
        ASSERT_TRUE(static_cast<bool>(in)) << dir / "mesh.node";
        in.close();
        std::ofstream(dir / "mesh.node", std::ios::binary) << out.str();
    }

    // Runs SWAN in dir and expects the port's SwanCompUnstruc to agree with
    // the reference's at each of its calls.
    static void expect_parity(const fs::path& dir, int calls = 1, const Mode& mode = {}) {
        const auto exit = differential::io::run_child([&] {
            fs::current_path(dir);
            run_swan(mode);
        });
        ASSERT_EQ(exit.status, 0) << exit.err;
        std::ifstream report(dir / kReport);
        int made = 0;
        report >> made;
        EXPECT_EQ(made, calls);
        std::string differences;
        for (std::string line; std::getline(report, line);) {
            differences += line.empty() ? "" : line + "\n";
        }
        EXPECT_EQ(differences, "");
    }

private:
    fs::path root_;
};

// The corpus cases, each in one call, but the nonstationary case's twelve
// time steps. The wind case also checks the snapshots, through the switch to
// one sweep after the third iteration.

TEST_F(SwanCompUnstruc, Wind) {
    expect_parity(copy_case("wind"), 1, {.snapshots = true});
}

TEST_F(SwanCompUnstruc, Current) {
    expect_parity(copy_case("current"));
}

TEST_F(SwanCompUnstruc, Island) {
    expect_parity(copy_case("island"));
}

TEST_F(SwanCompUnstruc, Crest) {
    expect_parity(copy_case("crest"));
}

TEST_F(SwanCompUnstruc, Nonstationary) {
    expect_parity(copy_case("nonstationary"), 12);
}

TEST_F(SwanCompUnstruc, Obstacle) {
    expect_parity(copy_case("obstacle"));
}

// Variants of the corpus cases for SwanCompUnstruc's other branches.

// TEST level 30: the settings of the run (SWPRSET), the number of active
// vertices, and the statistics of the limiter, the rescaling and the SIP
// solver, on the screen and in PRINT; and ERRPTS, which it opens.
TEST_F(SwanCompUnstruc, WindTestLevel30) {
    expect_parity(copy_case("wind", {{"COMPUTE", "TEST 30 0\nCOMPUTE"}}));
}

TEST_F(SwanCompUnstruc, CurrentTestLevel30) {
    expect_parity(copy_case("current", {{"COMPUTE", "TEST 30 0\nCOMPUTE"}}));
}

// The GEN2 wind input throughout, without a first guess, and WINDP3.
TEST_F(SwanCompUnstruc, WindGen2) {
    expect_parity(copy_case("wind", {{"GEN3 WESTH", "GEN2"}}));
}

// A directional sector, which keeps every sweep after the third iteration.
TEST_F(SwanCompUnstruc, WindSector) {
    expect_parity(copy_case("wind", {{"CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24",
                                      "CGRID UNSTRUCTURED SECTOR -60. 120. 18 0.05 1.0 24"}}),
                  1, {.snapshots = true});
}

// The quadruplets kept from the first visit of each vertex in an iteration
// (QUAD 3, MEMNL4), and the semi-implicit ones (QUAD 1), with their arrays.
TEST_F(SwanCompUnstruc, WindQuadrupletsKept) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIADS\nQUAD 3"}}));
}

TEST_F(SwanCompUnstruc, WindQuadrupletsSemiImplicit) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIADS\nQUAD 1"}}));
}

// The triads' factors of LTA (ITRIAD 1) and SPB (ITRIAD 2) at each vertex.
TEST_F(SwanCompUnstruc, WindTriadsLta) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIAD LTA"}}));
}

TEST_F(SwanCompUnstruc, WindTriadsSpb) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIAD SPB"}}));
}

// De Wit's biphase (SWBIPM), which a mesh leaves unfiltered.
TEST_F(SwanCompUnstruc, WindBiphaseDeWit) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIAD DCTA BIPHASE DEWIT"}}));
}

// Diffraction, SwanDiffPar.
TEST_F(SwanCompUnstruc, IslandDiffraction) {
    expect_parity(copy_case("island", {{"TRIADS", "TRIADS\nDIFFRACTION"}}));
}

// The explicit scheme in frequency space (SOLMT1, with STRSSB's blocked
// bins).
TEST_F(SwanCompUnstruc, CurrentExplicitInFrequency) {
    expect_parity(copy_case("current", {{"NUM ACCUR STAT 25", "NUM ACCUR STAT 25 SIGEXPL"}}));
}

// Neither refraction nor frequency shift: no system to solve.
TEST_F(SwanCompUnstruc, CrestWithoutRefractionAndShift) {
    expect_parity(copy_case("crest", {{"NUM STOPC", "OFF REFRAC\nOFF FSHIFT\nNUM STOPC"}}));
}

// No output that needs ADDDIS.
TEST_F(SwanCompUnstruc, CrestWithoutDissipation) {
    expect_parity(copy_case("crest", {{"QB DISSIP", "QB"}, {"QB DISSIP", "QB"}}));
}

// No source terms. Without them nothing sets the terms ADDDIS reads, so no
// output needs ADDDIS either.
TEST_F(SwanCompUnstruc, CrestWithoutSources) {
    expect_parity(copy_case(
        "crest",
        {{"NUM STOPC", "OFF SOURCES\nNUM STOPC"}, {"QB DISSIP", "QB"}, {"QB DISSIP", "QB"}}));
}

// The stopping criterion of the infinity norms (SWACC), which only
// SwanCompUnstruc has: PNUMS(21) 2, which the test sets on both sides.
TEST_F(SwanCompUnstruc, CrestInfinityNorms) {
    expect_parity(copy_case("crest"), 1, {.pnums21 = 2.F});
}

// Spherical coordinates: the mesh, the bottom grid and the output points in
// degrees, about the size of the case's in metres.
TEST_F(SwanCompUnstruc, CrestSpherical) {
    const fs::path dir =
        copy_case("crest", {{"CGRID UNSTRUCTURED", "COORDINATES SPHERICAL\nCGRID UNSTRUCTURED"},
                            {"INPGRID BOTTOM REGULAR 0. 0. 0. 30 20 100.0 100.0",
                             "INPGRID BOTTOM REGULAR 0. 0. 0. 30 20 0.001 0.001"},
                            {"POINTS 'P' 500. 1000. 1500. 1000. 2500. 1000. 1500. 300.",
                             "POINTS 'P' 0.005 0.01 0.015 0.01 0.025 0.01 0.015 0.003"}});
    scale_mesh(dir, 1.E-5);
    expect_parity(dir);
}

// The vertices in shuffled refined levels, each in a slot of a pool that the
// vertices reuse, as slice F's device design runs them: AC2 and COMPDA after
// each sweep, and everything at the end of each call, as the CPU backend's.
TEST_F(SwanCompUnstruc, ShuffledLevelsWind) {
    expect_parity(copy_case("wind"), 1, {.shuffled = 7});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsCurrent) {
    expect_parity(copy_case("current"), 1, {.shuffled = 8});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsIsland) {
    expect_parity(copy_case("island"), 1, {.shuffled = 9});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsCrest) {
    expect_parity(copy_case("crest"), 1, {.shuffled = 10});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsObstacle) {
    expect_parity(copy_case("obstacle"), 1, {.shuffled = 12});
}

// Three of the case's twelve time steps, to keep the test short.
TEST_F(SwanCompUnstruc, ShuffledLevelsNonstationary) {
    expect_parity(copy_case("nonstationary", {{"5 MIN 20261201.010000", "5 MIN 20261201.001500"}}),
                  3, {.shuffled = 11});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsSector) {
    expect_parity(copy_case("wind", {{"CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24",
                                      "CGRID UNSTRUCTURED SECTOR -60. 120. 18 0.05 1.0 24"}}),
                  1, {.shuffled = 13});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsQuadrupletsKept) {
    expect_parity(copy_case("wind", {{"TRIADS", "TRIADS\nQUAD 3"}}), 1, {.shuffled = 17});
}

TEST_F(SwanCompUnstruc, ShuffledLevelsDiffraction) {
    expect_parity(copy_case("island", {{"TRIADS", "TRIADS\nDIFFRACTION"}}), 1, {.shuffled = 19});
}

}  // namespace
}  // namespace barracuda::swan
