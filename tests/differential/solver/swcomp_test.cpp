// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOMP at its call site. SWMAIN runs each case of the synthetic corpus, and
// the link option --wrap=swcomp_ routes its call of SWCOMP through
// __wrap_swcomp_ below. That runs the port on a copy of the reference's
// module state and arguments, then the reference itself, and records every
// difference: in the arguments, in the module state and in what each side
// wrote to the PRINT file and the screen. The PRINT file has a line for each
// iteration, so the iteration counts must match too.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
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
#include "solver/swcomp.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/modules_bridge_detail.hpp"

namespace {
using barracuda::differential::detail::Descriptor;
}  // namespace

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void __real_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross);
void __wrap_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross);
extern Descriptor<3> __m_genarr_MOD_ac2;
extern Descriptor<2> __m_genarr_MOD_spcdir;
extern Descriptor<1> __m_genarr_MOD_spcsig;
extern Descriptor<1> __m_genarr_MOD_xytst;
extern Descriptor<2> __m_genarr_MOD_kgrpnt;
extern Descriptor<2> __m_genarr_MOD_xcgrid;
extern Descriptor<2> __m_genarr_MOD_ycgrid;
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void swinitmpi_();
void swmain_();
void swexitmpi_();
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;

constexpr const char* kScreen = "screen.txt";
constexpr const char* kReport = "report.txt";

// What the wrapper finds in one run of SWMAIN.
struct Findings {
    // Whether the wrapper runs the port, or only the reference.
    bool compare = true;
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

// The CPU backend, with a record of SWCOMP's calls of the port: a fake that
// shows the order in which SWCOMP gives the backend its steps.
class RecordingBackend final : public ComputeBackend {
public:
    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        calls.emplace_back("admit_quasi_coherent");
        cpu_.admit_quasi_coherent(m, after);
    }
    void start(const model::Modules& m, const Computation& computation) override {
        calls.emplace_back("start");
        cpu_.start(m, computation);
    }
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        calls.emplace_back("admit_exact_quadruplets");
        cpu_.admit_exact_quadruplets(m, io, depth, ndepth);
    }
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        calls.emplace_back("prepare_exact_quadruplets");
        cpu_.prepare_exact_quadruplets(m, io, ierror);
    }
    void start_iteration(const model::Modules& m) override {
        calls.emplace_back("start_iteration");
        cpu_.start_iteration(m);
    }
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        calls.emplace_back("smooth_biphase");
        cpu_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        calls.emplace_back("diffraction_parameters");
        cpu_.diffraction_parameters(m, io);
    }
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        calls.emplace_back("setup");
        cpu_.setup(m, io, mstpda, setpda);
    }
    void sweep(model::Modules& m, fortran::Io& io, const SweepCall& call, int& inocnt) override {
        calls.emplace_back("sweep");
        cpu_.sweep(m, io, call, inocnt);
    }
    void sweep_vertices(model::Modules& m, fortran::Io& io, const VertexSweepCall& call,
                        int& inocnt) override {
        calls.emplace_back("sweep_vertices");
        cpu_.sweep_vertices(m, io, call, inocnt);
    }
    void start_vertex_iteration(const model::Modules& m) override {
        calls.emplace_back("start_vertex_iteration");
        cpu_.start_vertex_iteration(m);
    }
    void tag_vertices(model::Modules& m) override {
        calls.emplace_back("tag_vertices");
        cpu_.tag_vertices(m);
    }
    void fetch_action_density() override {
        calls.emplace_back("fetch_action_density");
        cpu_.fetch_action_density();
    }
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             StoppingCriterion criterion) override {
        calls.emplace_back("stopping_criterion");
        return cpu_.stopping_criterion(m, io, criterion);
    }
    void fetch() override {
        calls.emplace_back("fetch");
        cpu_.fetch();
    }

    std::vector<std::string> calls;

private:
    backend::cpu::CpuBackend cpu_;
};

// What is wrong with the order of SWCOMP's calls of the port, or empty: each
// computation runs an iteration at least, and each iteration starts with
// start_iteration, then with De Wit's biphase SWBIPM's average of it, before
// its first sweep; without De Wit's biphase there is no average.
std::string out_of_order(const std::vector<std::string>& calls, bool dewit) {
    // The iterations of the computation started last, or -1 before one did.
    int iterations = -1;
    bool smoothed = false;
    bool swept = false;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const std::string& call = calls[i];
        const std::string at = "call " + std::to_string(i + 1) + ", " + call;
        if (call == "start") {
            if (iterations == 0) {
                return at + ", ends a computation of no iteration";
            }
            iterations = 0;
        } else if (call == "start_iteration") {
            if (iterations < 0) {
                return at + ", comes before start";
            }
            ++iterations;
            smoothed = false;
            swept = false;
        } else if (call == "smooth_biphase") {
            if (!dewit || iterations <= 0 || smoothed || swept) {
                return at + ", comes out of place";
            }
            smoothed = true;
        } else if (call == "sweep") {
            if (iterations <= 0) {
                return at + ", comes before an iteration starts";
            }
            if (dewit && !smoothed) {
                return at + ", comes before the iteration's SWBIPM";
            }
            swept = true;
        }
    }
    return iterations > 0 ? "" : "the last computation runs no iteration";
}

template <typename T>
void note_mismatches(const std::string& what, const T* port, const T* reference, std::size_t n) {
    const std::string mismatch =
        differential::mismatches(std::span<const T>(port, n), std::span<const T>(reference, n));
    if (!mismatch.empty()) {
        findings().differences.push_back(what + ": " + mismatch);
    }
}

// The port's SWCOMP and then the reference's, on one state and the same
// arguments, and the differences between their results.
void compare_swcomp(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross) {
    auto& found = findings();
    const std::string call = "call " + std::to_string(found.calls) + ", ";
    const auto note = [&](const std::string& what) { found.differences.push_back(call + what); };

    auto port = std::make_unique<model::Modules>();
    differential::load(*port);
    const auto& c3 = port->swcomm3;
    const auto& o4 = port->ocpcomm4;
    auto& genarr = port->m_genarr;

    // SWMAIN passes M_GENARR's arrays, so the port gets its copies of those,
    // and its own AC1, COMPDA and CROSS, of which the port gets copies.
    if (ac2 != __m_genarr_MOD_ac2.base_addr || spcdir != __m_genarr_MOD_spcdir.base_addr ||
        spcsig != __m_genarr_MOD_spcsig.base_addr || xytst != __m_genarr_MOD_xytst.base_addr ||
        kgrpnt != __m_genarr_MOD_kgrpnt.base_addr || xcgrid != __m_genarr_MOD_xcgrid.base_addr ||
        ycgrid != __m_genarr_MOD_ycgrid.base_addr) {
        note("an argument is not M_GENARR's array");
    }
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    // SWMAIN gives AC1 elements only for a nonstationary run of more than
    // one iteration a step or for the S&L scheme, and CROSS only with
    // obstacles.
    const bool ac1_allocated = (c3.nstatm == 1 && c3.mxitns > 1) || port->swcomm4.propsc == 3;
    const std::size_t n_ac1 = ac1_allocated ? mdc * msc * mcgrd : 0;
    const std::size_t n_compda = mcgrd * static_cast<std::size_t>(c3.mcmvar);
    const std::size_t n_cross = c3.numobs > 0 ? 2 * mcgrd : 0;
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

    RecordingBackend backend;
    swcomp(*port, io, {.backend = &backend}, port_ac1.data(), genarr.ac2.data(), port_compda.data(),
           genarr.spcdir.data(), genarr.spcsig.data(), genarr.xytst.data(), *it,
           genarr.kgrpnt.data(), genarr.xcgrid.data(), genarr.ycgrid.data(), port_cross.data());
    if (const std::string order = out_of_order(backend.calls, c3.ibiph == 3); !order.empty()) {
        note("the port's calls of its backend: " + order);
    }
    (void)io.flush(o4.screen);
    for (const int unit : units) {
        (void)io.flush(unit);
    }
    const std::uintmax_t screen_middle = size_of(kScreen);

    __real_swcomp_(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt, xcgrid, ycgrid, cross);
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
}

}  // namespace
}  // namespace barracuda::swan

extern "C" void __wrap_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig,
                               int* xytst, int* it, int* kgrpnt, float* xcgrid, float* ycgrid,
                               int* cross) {
    auto& found = barracuda::swan::findings();
    ++found.calls;
    if (found.compare) {
        barracuda::swan::compare_swcomp(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt, xcgrid,
                                        ycgrid, cross);
    } else {
        __real_swcomp_(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt, xcgrid, ycgrid, cross);
    }
}

namespace barracuda::swan {
namespace {

// Runs SWAN on the case in the current directory, as PROGRAM SWAN does, and
// writes the number of SWCOMP calls and what the wrapper found to kReport.
void run_swan(bool compare) {
    // Both sides write the screen to fd 1, so its output goes to one file.
    const int screen = ::open(kScreen, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (screen < 0 || ::dup2(screen, STDOUT_FILENO) < 0) {
        std::perror(kScreen);
        std::exit(1);
    }
    (void)::close(screen);
    findings().compare = compare;
    swinitmpi_();
    swmain_();
    swexitmpi_();
    std::ofstream report(kReport);
    report << findings().calls << '\n';
    for (const std::string& difference : findings().differences) {
        report << difference << '\n';
    }
}

class Swcomp : public ::testing::Test {
protected:
    void SetUp() override {
        root_ = fs::current_path() / "swcomp_test" /
                ::testing::UnitTest::GetInstance()->current_test_info()->name();
        std::error_code error;
        fs::remove_all(root_, error);
        fs::create_directories(root_);
    }
    // A failing case's directory stays for inspection. swcomp_test/ stays
    // too: tests in other processes may be creating their directories in it.
    void TearDown() override {
        if (!HasFailure()) {
            std::error_code error;
            fs::remove_all(root_, error);
        }
    }

    // A fresh copy of corpus case name, with each first text of edits in its
    // INPUT replaced by the second.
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
        std::ofstream(dir / "INPUT", std::ios::binary) << input;
        return dir;
    }

    // Runs SWAN in dir and expects the port's SWCOMP to agree with the
    // reference's at each of its calls.
    static void expect_parity(const fs::path& dir, int calls = 1) {
        const auto exit = differential::io::run_child([&] {
            fs::current_path(dir);
            run_swan(true);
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

    // Runs the reference alone in dir, for the input of another case.
    static void run_reference(const fs::path& dir) {
        const auto exit = differential::io::run_child([&] {
            fs::current_path(dir);
            run_swan(false);
        });
        ASSERT_EQ(exit.status, 0) << exit.err;
    }

private:
    fs::path root_;
};

TEST_F(Swcomp, Transect) {
    expect_parity(copy_case("transect"));
}

TEST_F(Swcomp, TransectBreakingConstant) {
    expect_parity(copy_case("transect-breaking-constant"));
}

TEST_F(Swcomp, Outer) {
    expect_parity(copy_case("outer"));
}

TEST_F(Swcomp, OuterWind) {
    expect_parity(copy_case("outer-wind"));
}

// The nested grid's boundary comes from the outer run's NESTOUT file.
TEST_F(Swcomp, Inner) {
    const fs::path outer = copy_case("outer");
    run_reference(outer);
    const fs::path inner = copy_case("inner");
    fs::copy_file(outer / "inner.nst", inner / "inner.nst");
    expect_parity(inner);
}

// Variants of the corpus cases for SWCOMP's other branches.

// Quadruplets kept from the first sweep of each iteration (QUAD 3), with the
// GEN2 first guess that GEN3 wind input brings.
TEST_F(Swcomp, TransectQuadrupletsWithWind) {
    expect_parity(copy_case("transect", {{"OFF QUAD", "WIND 10.0 0.0\nQUAD 3"}}));
}

// ADDDIS's generation, dissipation, redistribution, propagation and
// radiation stress at every point, which it works out from all of SOURCE's
// coefficients. The GEN2 first guess of GEN3 wind input fills GENC1, which
// the iterations after it must clear. Every quantity is asked for: SWAN
// gives those not asked for one shared column of COMPDA, whose additions
// the reference's ADDDIS interleaves, as Fortran lets gfortran assume that
// its arguments are distinct arrays.
TEST_F(Swcomp, TransectWindSourceTermOutput) {
    expect_parity(copy_case("transect", {{"OFF QUAD", "WIND 10.0 0.0"},
                                         {"DSPR DEPTH",
                                          "DSPR DEPTH DISS LEA &\n"
                                          "DISB DISSU DISW DISV DISTU DISM DISSW DISI &\n"
                                          "GENE GENW REDI REDQ REDT REDB REDC &\n"
                                          "PROPA PROPX PROPT PROPS RADS"}}));
}

// The ACCUR stopping criterion, SACCUR.
TEST_F(Swcomp, TransectAccur) {
    expect_parity(
        copy_case("transect", {{"COMPUTE", "NUMERIC ACCUR 0.02 0.02 0.02 95 STAT 20\nCOMPUTE"}}));
}

// The wave-induced set-up, SETUPP.
TEST_F(Swcomp, TransectSetup) {
    expect_parity(copy_case("transect", {{"COMPUTE", "SETUP\nCOMPUTE"}}));
}

// The statistics of the limiter and the rescaling, which TEST level 30
// prints, and ERRPTS, which it opens. The limiter acts with quadruplets.
TEST_F(Swcomp, TransectTestLevel30) {
    expect_parity(
        copy_case("transect", {{"OFF QUAD", "WIND 10.0 0.0"}, {"COMPUTE", "TEST 30 0\nCOMPUTE"}}));
}

// Three time steps of the S&L scheme, one iteration each.
TEST_F(Swcomp, TransectNonstationary) {
    expect_parity(copy_case("transect",
                            {{"MODE STATIONARY", "MODE NONSTATIONARY"},
                             {"COMPUTE", "COMPUTE NONSTAT 20240101.000000 5 SEC 20240101.000015"}}),
                  3);
}

// Diffraction, DIFPAR.
TEST_F(Swcomp, OuterDiffraction) {
    expect_parity(copy_case("outer", {{"COMPUTE", "DIFFRACTION\nCOMPUTE"}}));
}

// De Wit's biphase, which the backend averages over a peak wave length
// (LPAR 2) at the start of each iteration (SWBIPM), in two computations.
TEST_F(Swcomp, OuterDeWitTwoComputations) {
    expect_parity(copy_case("outer", {{"TRIAD", "TRIAD DCTA BIPHASE DEWIT 2.0"},
                                      {"COMPUTE", "COMPUTE\nCOMPUTE"}}),
                  2);
}

}  // namespace
}  // namespace barracuda::swan
