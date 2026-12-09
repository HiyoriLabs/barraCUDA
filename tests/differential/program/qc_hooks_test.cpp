// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The calls of the backend's hooks of the quasi-coherent model: PROGRAM SWAN
// on decks with SCAT and a backend that records them, in a fresh process. At
// the first time step of a computation, SWMAIN calls admit_quasi_coherent
// before SWQCINIT, which hasn't allocated the wave number grid yet; SWCOMP
// calls it at every time step, with the grid allocated, before it allocates
// the model's arrays and starts the backend. A second computation calls it
// before SWQCINIT with the grid allocated, which a backend can refuse there.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "command/reference_clock.hpp"
#include "corpus.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "program/program.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::differential::program {
namespace {

namespace fs = std::filesystem;

// The CPU backend, recording the calls that matter here, and refusing a
// second computation with the model before SWQCINIT, as the CUDA backend
// does: SWQCINIT would then write beyond the wave number grid, as SWAN does.
class Recording final : public swan::ComputeBackend {
public:
    std::vector<std::string> calls;

    void start(const model::Modules& m, const swan::Computation& computation) override {
        calls.emplace_back("start");
        cpu_.start(m, computation);
    }

    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        const auto& q = m.swanqcm;
        calls.push_back(std::string(after ? "after" : "before") +
                        (q.kx.allocated() ? " KX " + std::to_string(q.kx.size()) : " no KX"));
        if (!after && q.kx.allocated()) {
            throw std::runtime_error("a second computation");
        }
        cpu_.admit_quasi_coherent(m, after);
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

    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        cpu_.sweep(m, io, call, inocnt);
    }

    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        cpu_.setup(m, io, mstpda, setpda);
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

// A deck of QC scattering by depth on a 4 by 3 grid of 50 m cells, stationary
// or over two time steps, or two stationary computations.
enum class Run : std::uint8_t { kStationary, kNonstationary, kTwoComputations };

std::string deck(Run run) {
    const bool nonstationary = run == Run::kNonstationary;
    return std::string(
               "PROJECT 'BCU' 'HOOK'\n"
               "SET LEVEL 0.0\n") +
           (nonstationary ? "MODE NONSTATIONARY TWODIMENSIONAL\n"
                          : "MODE STATIONARY TWODIMENSIONAL\n") +
           "COORDINATES CARTESIAN\n"
           "CGRID REGULAR 0. 0. 0. 200.0 150.0 4 3 SECTOR -45. 45. 18 0.06 0.25 16\n"
           "INPGRID BOTTOM REGULAR 0. 0. 0. 4 3 50.0 50.0\n"
           "READINP BOTTOM 1.0 'hooks.bot' 3 0 FREE\n"
           "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
           "BOUNDSPEC SIDE WEST CONSTANT PAR 1.0 10.0 0.0 10.0\n"
           "OFF QUAD\n"
           "OFF WCAP\n"
           "OFF BREAK\n"
           "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 24 24 TRUNC 3.\n" +
           (nonstationary ? "PROP BSBT\nINIT ZERO\n"
                            "COMPUTE NONSTAT 20260101.000000 10 MIN 20260101.002000\n"
                          : "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 2\nCOMPUTE\n") +
           (run == Run::kTwoComputations ? "COMPUTE\n" : "") + "STOP\n";
}

// PROGRAM SWAN of the port on input in the working directory, in a child
// process, with the calls of the backend that it records.
std::vector<std::string> run_swan(const std::string& input) {
    {
        std::ofstream("INPUT") << input;
    }
    fs::remove("calls.txt");
    const io::Exit exit = io::run_child([] {
        const auto m = std::make_unique<model::Modules>();
        Recording backend;
        try {
            fortran::Io io;
            const command::FixedClock clock({2026, 12, 2, 6, 0, 0, 0});
            (void)swan::program(*m, io, clock, {.backend = &backend});
        } catch (const std::runtime_error& refused) {
            backend.calls.push_back(std::string("refused ") + refused.what());
        }
        std::ofstream calls("calls.txt");
        for (const std::string& call : backend.calls) {
            calls << call << "\n";
        }
    });
    EXPECT_EQ(exit.status, 0) << exit.err;
    std::vector<std::string> calls;
    std::ifstream in("calls.txt");
    for (std::string line; std::getline(in, line);) {
        calls.push_back(line);
    }
    return calls;
}

TEST(SwmainQcHooks, AdmitBeforeSwqcinitAndBeforeSwcompAllocates) {
    if (rerun_in_fresh_process()) {
        return;
    }
    const fs::path start = fs::current_path();
    const fs::path dir = start / "qc_hooks_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);
    {
        std::ofstream("hooks.bot") << "12.0 11.0 10.0 9.0 8.0\n"
                                      "11.5 10.5 9.5 8.5 7.5\n"
                                      "11.0 10.0 9.0 8.0 7.0\n"
                                      "10.5 9.5 8.5 7.5 6.5\n";
    }
    EXPECT_EQ(run_swan(deck(Run::kStationary)),
              (std::vector<std::string>{"before no KX", "after KX 25", "start"}));
    EXPECT_EQ(
        run_swan(deck(Run::kNonstationary)),
        (std::vector<std::string>{"before no KX", "after KX 25", "start", "after KX 25", "start"}));
    EXPECT_EQ(run_swan(deck(Run::kTwoComputations)),
              (std::vector<std::string>{"before no KX", "after KX 25", "start", "before KX 25",
                                        "refused a second computation"}));

    fs::current_path(start);
    fs::remove_all(dir);
}

}  // namespace
}  // namespace barracuda::differential::program
