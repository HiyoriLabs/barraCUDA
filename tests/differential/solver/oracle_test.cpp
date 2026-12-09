// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The oracle and the first-divergence localiser on the corpus. SWMAIN runs
// each case with the oracle's SWCOMP, and --wrap=swcomp_ routes each call
// through __wrap_swcomp_ below. That runs the port's SWCOMP on a copy of the
// oracle's module state and arguments, recording what it reports to its
// Snapshots port, then the oracle's SWCOMP, recording what the oracle's hooks
// report, and compares the two recordings: they must agree at every point of
// every sweep, and at the end of every iteration. Where they part, the case
// runs again, capturing the first record that differs, to name its first
// diverging element.
//
// The oracle computes as the reference does, so the comparison holds the
// port to the reference moment by moment, where program_test.cpp compares
// whole runs.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "solver/swcomp.hpp"
#include "support/modules_bridge.hpp"
#include "support/oracle.hpp"
#include "support/snapshots.hpp"

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void __real_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross);
void __wrap_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross);
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
void swinitmpi_();
void swmain_();
void swexitmpi_();
}

namespace barracuda::differential {
namespace {

namespace fs = std::filesystem;

constexpr const char* kScreen = "screen.txt";
constexpr const char* kReport = "report.txt";

// SWOMPU at the points of each sweep one anti-diagonal after another, and
// along each in the reverse of SWAN's order: an order the CUDA backend may
// take (docs/parity-evidence.md, section 1).
class AntiDiagonalBackend final : public swan::ComputeBackend {
public:
    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        cpu_.admit_quasi_coherent(m, after);
    }

    void start(const model::Modules& m, const swan::Computation& computation) override {
        cpu_.start(m, computation);
    }

    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        cpu_.admit_exact_quadruplets(m, io, depth, ndepth);
    }

    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        cpu_.prepare_exact_quadruplets(m, io, ierror);
    }

    void start_iteration(const model::Modules& m) override { cpu_.start_iteration(m); }

    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        cpu_.smooth_biphase(m, io, hsibc);
    }

    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        cpu_.diffraction_parameters(m, io);
    }

    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        cpu_.setup(m, io, mstpda, setpda);
    }

    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        std::vector<swan::SweepPoint> order(call.points.begin(), call.points.end());
        const auto by_diagonal = [](const swan::SweepPoint& a, const swan::SweepPoint& b) {
            return a.diagonal < b.diagonal;
        };
        std::stable_sort(order.begin(), order.end(), by_diagonal);
        for (auto first = order.begin(); first != order.end();) {
            const auto last = std::upper_bound(first, order.end(), *first, by_diagonal);
            std::reverse(first, last);
            first = last;
        }
        swan::SweepCall reordered = call;
        reordered.points = order;
        cpu_.sweep(m, io, reordered, inocnt);
    }

    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        cpu_.sweep_vertices(m, io, call, inocnt);
    }

    void start_vertex_iteration(const model::Modules& m) override {
        cpu_.start_vertex_iteration(m);
    }

    void tag_vertices(model::Modules& m) override { cpu_.tag_vertices(m); }

    void fetch_action_density() override { cpu_.fetch_action_density(); }

    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override {
        return cpu_.stopping_criterion(m, io, criterion);
    }

    void fetch() override { cpu_.fetch(); }

private:
    backend::cpu::CpuBackend cpu_;
};

// What a run of SWMAIN does at its calls of SWCOMP, and what it finds there.
struct Run {
    // Whether the port runs beside the oracle, or the oracle runs alone.
    bool compare = true;
    // Whether the port visits the points by anti-diagonals.
    bool antidiagonal = false;
    // Changes the port's copy of the module state before each call.
    std::function<void(model::Modules&)> perturb{};
    // The record to capture, at that call of SWCOMP.
    std::optional<Key> capture{};
    int capture_call = 0;

    int calls = 0;
    // Where the recordings of the first call that parts do, and the record
    // there, to capture in another run.
    std::string parting{};
    std::optional<Key> parted{};
    int parted_call = 0;
    // How the captured records differ.
    std::string values{};
};

Run& run() {
    static Run current;
    return current;
}

// The port's units: a file of its own for PRINT, and the screen, which it
// shares with the oracle.
fortran::Io& port_io(int printf) {
    static fortran::Io io;
    if (!io.inquire_unit(printf).opened) {
        (void)io.open({.unit = printf, .file = "port-print.txt"});
    }
    return io;
}

void compare_swcomp(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig, int* xytst,
                    int* it, int* kgrpnt, float* xcgrid, float* ycgrid, int* cross) {
    Run& current = run();
    auto port = std::make_unique<model::Modules>();
    load(*port);
    if (current.perturb) {
        current.perturb(*port);
    }
    const auto& c3 = port->swcomm3;
    auto& genarr = port->m_genarr;
    // SWMAIN passes M_GENARR's arrays for the others, of which the port gets
    // copies through the module state.
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const bool ac1_allocated = (c3.nstatm == 1 && c3.mxitns > 1) || port->swcomm4.propsc == 3;
    std::vector<float> port_ac1(ac1, ac1 + (ac1_allocated ? mdc * msc * mcgrd : 0));
    std::vector<float> port_compda(compda, compda + mcgrd * static_cast<std::size_t>(c3.mcmvar));
    std::vector<int> port_cross(cross, cross + (c3.numobs > 0 ? 2 * mcgrd : 0));

    const bool capturing = current.capture && current.capture_call == current.calls;
    Recorder port_records = capturing ? Recorder(*current.capture) : Recorder();
    Recorder oracle_records = capturing ? Recorder(*current.capture) : Recorder();
    fortran::Io& io = port_io(port->ocpcomm4.printf);
    backend::cpu::CpuBackend serial;
    AntiDiagonalBackend antidiagonal;
    swan::ComputeBackend& backend =
        current.antidiagonal ? static_cast<swan::ComputeBackend&>(antidiagonal) : serial;
    swan::swcomp(*port, io, {.backend = &backend, .snapshots = &port_records}, port_ac1.data(),
                 genarr.ac2.data(), port_compda.data(), genarr.spcdir.data(), genarr.spcsig.data(),
                 genarr.xytst.data(), *it, genarr.kgrpnt.data(), genarr.xcgrid.data(),
                 genarr.ycgrid.data(), port_cross.data());
    (void)io.flush(port->ocpcomm4.screen);
    oracle::report_to(&oracle_records);
    __real_swcomp_(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt, xcgrid, ycgrid, cross);
    oracle::report_to(nullptr);

    const std::vector<Record>& a = port_records.records();
    const std::vector<Record>& b = oracle_records.records();
    if (const auto at = parting(a, b); at && current.parting.empty()) {
        current.parting = "call " + std::to_string(current.calls) + ": " +
                          describe_parting(a, b, *at, "the port", "the oracle");
        if (*at < a.size() && *at < b.size() && a[*at].key == b[*at].key) {
            current.parted = a[*at].key;
            current.parted_call = current.calls;
            if (capturing) {
                current.values =
                    describe_values(a[*at], b[*at], port_records.shape(), "port", "oracle");
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::differential

extern "C" void __wrap_swcomp_(float* ac1, float* ac2, float* compda, float* spcdir, float* spcsig,
                               int* xytst, int* it, int* kgrpnt, float* xcgrid, float* ycgrid,
                               int* cross) {
    auto& current = barracuda::differential::run();
    ++current.calls;
    if (current.compare) {
        barracuda::differential::compare_swcomp(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt,
                                                xcgrid, ycgrid, cross);
    } else {
        __real_swcomp_(ac1, ac2, compda, spcdir, spcsig, xytst, it, kgrpnt, xcgrid, ycgrid, cross);
    }
}

namespace barracuda::differential {
namespace {

// What a run reports to the test process: its number of calls of SWCOMP,
// where the first call that parts does, and the record there.
struct Report {
    int calls = 0;
    std::string parting;
    std::optional<Key> parted;
    int parted_call = 0;
    std::string values;
};

void write_report(const Run& current) {
    std::ofstream report(kReport);
    report << current.calls << '\n' << current.parted_call << '\n';
    const Key key = current.parted.value_or(Key{});
    report << current.parted.has_value() << ' ' << key.iter << ' ' << key.swpdir << ' '
           << key.point.ix << ' ' << key.point.iy << ' ' << key.point.kc << ' '
           << static_cast<int>(key.quantity) << '\n'
           << current.parting << '\n'
           << current.values << '\n';
}

Report read_report(const fs::path& dir) {
    std::ifstream file(dir / kReport);
    Report report;
    bool parted = false;
    Key key;
    int quantity = 0;
    file >> report.calls >> report.parted_call >> parted >> key.iter >> key.swpdir >>
        key.point.ix >> key.point.iy >> key.point.kc >> quantity;
    key.quantity = static_cast<Quantity>(quantity);
    if (parted) {
        report.parted = key;
    }
    file.ignore(1);
    std::getline(file, report.parting);
    std::getline(file, report.values);
    return report;
}

// Runs SWAN on the case in dir, as PROGRAM SWAN does, in a child process
// that starts from this process's state, and reads what it reports.
Report run_swan(const fs::path& dir, const Run& setup) {
    const io::Exit exit = io::run_child([&] {
        fs::current_path(dir);
        // Both sides write the screen to fd 1, so its output goes to one file.
        const int screen = ::open(kScreen, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (screen < 0 || ::dup2(screen, STDOUT_FILENO) < 0) {
            std::perror(kScreen);
            std::exit(1);
        }
        (void)::close(screen);
        run() = setup;
        swinitmpi_();
        swmain_();
        swexitmpi_();
        write_report(run());
    });
    EXPECT_EQ(exit.status, 0) << exit.err;
    return read_report(dir);
}

// Runs the case in dir with the port beside the oracle, and, where they
// part, again capturing the first record that differs. Returns where they
// part and how, or nothing if they agree.
std::string localise(const fs::path& dir, const Run& setup = {}) {
    // The second run starts from the case's own files, as the first does.
    const fs::path copy = dir.parent_path() / (dir.filename().string() + "-again");
    fs::copy(dir, copy, fs::copy_options::recursive);
    const Report first = run_swan(dir, setup);
    EXPECT_GT(first.calls, 0);
    if (first.parting.empty()) {
        return {};
    }
    std::string found = first.parting;
    if (first.parted) {
        Run again = setup;
        again.capture = first.parted;
        again.capture_call = first.parted_call;
        found += "\n" + run_swan(copy, again).values;
    }
    return found;
}

class Oracle : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = std::string(test->test_suite_name()) + "." + test->name();
        std::replace(name.begin(), name.end(), '/', '_');
        root_ = fs::current_path() / "oracle_test" / name;
        std::error_code error;
        fs::remove_all(root_, error);
        fs::create_directories(root_);
    }
    // A failing case's directory stays for inspection. oracle_test/ stays
    // too: tests in other processes may be creating their directories in it.
    void TearDown() override {
        if (!HasFailure()) {
            std::error_code error;
            fs::remove_all(root_, error);
        }
    }

    // A fresh copy of the corpus case name, such as "synthetic/inner".
    fs::path copy_case(const std::string& name) {
        const fs::path dir = root_ / fs::path(name).filename();
        fs::copy(fs::path(BARRACUDA_CORPUS_DIR) / name, dir, fs::copy_options::recursive);
        return dir;
    }

    // A fresh copy of the corpus case name, with the files it reads from
    // another case's run.
    fs::path stage(const std::string& name) {
        const fs::path dir = copy_case(name);
        if (name == "synthetic/inner") {
            // The nested grid's boundary comes from the outer run's NESTOUT
            // file.
            const fs::path outer = copy_case("synthetic/outer");
            (void)run_swan(outer, {.compare = false});
            fs::copy_file(outer / "inner.nst", dir / "inner.nst");
        }
        return dir;
    }

private:
    fs::path root_;
};

// The cases under tests/corpus/, such as "upstream/a11refr".
std::vector<std::string> corpus_cases() {
    std::vector<std::string> names;
    for (const char* set : {"synthetic", "upstream"}) {
        for (const auto& entry : fs::directory_iterator(fs::path(BARRACUDA_CORPUS_DIR) / set)) {
            if (entry.is_directory()) {
                names.push_back(std::string(set) + "/" + entry.path().filename().string());
            }
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

class OracleCorpus : public Oracle, public ::testing::WithParamInterface<std::string> {};

TEST_P(OracleCorpus, AgreesWithThePortAtEveryMoment) {
    EXPECT_EQ(localise(stage(GetParam())), "");
}

INSTANTIATE_TEST_SUITE_P(Corpus, OracleCorpus, ::testing::ValuesIn(corpus_cases()),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             for (char& c : name) {
                                 c = c == '/' || c == '-' ? '_' : c;
                             }
                             return name;
                         });

// The grids of more than one row, whose anti-diagonals hold more than one
// point, with and without wind.
class OracleAntiDiagonal : public Oracle, public ::testing::WithParamInterface<std::string> {};

TEST_P(OracleAntiDiagonal, AgreesWithThePortByAntiDiagonals) {
    EXPECT_EQ(localise(stage(GetParam()), {.antidiagonal = true}), "");
}

INSTANTIATE_TEST_SUITE_P(Corpus, OracleAntiDiagonal,
                         ::testing::Values("synthetic/outer", "synthetic/outer-wind"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             for (char& c : name) {
                                 c = c == '/' || c == '-' ? '_' : c;
                             }
                             return name;
                         });

// A port that computes with another gravity departs from the oracle at the
// first point of the first sweep, (2, 1), and the localiser names it and the
// first bin that differs there.
TEST_F(Oracle, LocalisesTheFirstDivergence) {
    const std::string found =
        localise(stage("synthetic/transect"),
                 {.perturb = [](model::Modules& m) { m.swcomm3.grav = m.swcomm3.grav * 1.001F; }});
    EXPECT_EQ(found.substr(0, found.find(':', found.find(':') + 1)),
              "call 1: iteration 1, sweep 1, point (2, 1) [KC 3], action density\n"
              "210 of 1260 values differ, first bin (ID 1, IS 5)")
        << found;
}

}  // namespace
}  // namespace barracuda::differential
