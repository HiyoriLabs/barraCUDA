// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOMP's calls of the backend's hooks of the exact quadruplets: PROGRAM
// SWAN on a deck with QUADRUPL 53 and a backend that records them, in a
// fresh process. admit_exact_quadruplets comes after start(), before
// XNL_INIT has touched a file, with XNL_INIT's depths, DEP2(2:MCGRD);
// prepare_exact_quadruplets after it, with the error it returned.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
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

// The CPU backend, recording the calls that matter here.
class Recording final : public swan::ComputeBackend {
public:
    std::vector<std::string> calls;

    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        cpu_.admit_quasi_coherent(m, after);
    }

    void start(const model::Modules& m, const swan::Computation& computation) override {
        calls.emplace_back("start");
        cpu_.start(m, computation);
    }

    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        std::string call = "admit";
        for (int i = 0; i < ndepth; ++i) {
            call += " " + std::to_string(depth[i]);
        }
        calls.push_back(call + files());
        cpu_.admit_exact_quadruplets(m, io, depth, ndepth);
    }

    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        calls.push_back("prepare " + std::to_string(ierror) + files());
        cpu_.prepare_exact_quadruplets(m, io, ierror);
    }

    void start_iteration(const model::Modules& m) override {
        calls.emplace_back("iteration");
        cpu_.start_iteration(m);
    }

    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        cpu_.smooth_biphase(m, io, hsibc);
    }

    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        cpu_.sweep(m, io, call, inocnt);
    }

    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        cpu_.diffraction_parameters(m, io);
    }

    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        cpu_.sweep_vertices(m, io, call, inocnt);
    }

    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        cpu_.setup(m, io, mstpda, setpda);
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
    // Which of XNL_INIT's log and of an error file exist.
    static std::string files() {
        return std::string(fs::exists("xnl4v5.log") ? " log" : "") +
               (fs::exists("xnl4v5.err") ? " err" : "");
    }

    backend::cpu::CpuBackend cpu_;
};

// A deck of QUADRUPL 53 with GEN3 physics, whose first iteration is a GEN2
// first guess, without the quadruplets, and iterations iterations.
std::string deck(int iterations) {
    return "PROJECT 'BCU' 'HOOK'\n"
           "SET LEVEL 0.0 NAUTICAL\n"
           "MODE STATIONARY ONEDIMENSIONAL\n"
           "COORDINATES CARTESIAN\n"
           "CGRID REGULAR 0. 0. 0. 800.0 0.0 4 0 CIRCLE 8 0.05 0.5 5\n"
           "INPGRID BOTTOM REGULAR 0. 0. 0. 4 0 200.0 1.0\n"
           "READINP BOTTOM 1.0 'hooks.bot' 3 0 FREE\n"
           "WIND 10.0 270.0\n"
           "GEN3 KOMEN\n"
           "QUADRUPL 53\n"
           "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT " +
           std::to_string(iterations) +
           "\n"
           "COMPUTE\n"
           "STOP\n";
}

// PROGRAM SWAN of the port on deck in the working directory, in a child
// process, with the calls of the backend that it records.
std::vector<std::string> run_swan(const std::string& input) {
    {
        std::ofstream("INPUT") << input;
    }
    fs::remove("calls.txt");
    const io::Exit exit = io::run_child([] {
        const auto m = std::make_unique<model::Modules>();
        Recording backend;
        {
            fortran::Io io;
            const command::FixedClock clock({2026, 12, 2, 6, 0, 0, 0});
            (void)swan::program(*m, io, clock, {.backend = &backend});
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

TEST(SwcompXnlHooks, AdmitBeforeXnlInitAndPrepareAfter) {
    if (rerun_in_fresh_process()) {
        return;
    }
    const fs::path start = fs::current_path();
    const fs::path dir = start / "xnl_hooks_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);
    {
        std::ofstream("hooks.bot") << "10.0 8.0 6.0 4.5 3.0\n";
    }
    // An earlier run's error file, which XNL_INIT deletes.
    {
        std::ofstream("xnl4v5.err") << "an earlier run's\n";
    }
    const std::vector<std::string> first = run_swan(deck(2));
    ASSERT_GE(first.size(), 4U);
    EXPECT_EQ(std::vector<std::string>(first.begin(), first.begin() + 4),
              (std::vector<std::string>{"start",
                                        "admit 10.000000 8.000000 6.000000 4.500000 3.000000 err",
                                        "prepare 0 log", "iteration"}));

    // The grid file of 10 m cut before its test data, which XNL_INIT reads
    // and then returns the error 7. The run's only iteration is a first
    // guess, which doesn't read it again.
    std::string bytes;
    {
        std::ifstream in("quad00100.bqf", std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    std::size_t at = 0;
    for (int record = 1; record < 23; ++record) {
        std::uint32_t length = 0;
        std::memcpy(&length, bytes.data() + at, sizeof length);
        at += length + (2 * sizeof length);
    }
    fs::resize_file("quad00100.bqf", at);
    const std::vector<std::string> second = run_swan(deck(1));
    ASSERT_GE(second.size(), 3U);
    EXPECT_EQ(second[2], "prepare 7 log err");

    fs::current_path(start);
    fs::remove_all(dir);
}

}  // namespace
}  // namespace barracuda::differential::program
