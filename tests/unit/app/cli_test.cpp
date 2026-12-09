// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "app/cli.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace barracuda::app {
namespace {

using Args = std::vector<std::string_view>;

constexpr const char* kUsage =
    " Usage: bcuda -input file [--backend cuda|cuda-serial|cpu] [--device id]\n";

struct Outcome {
    int status;
    std::string out;
    std::string err;
};

// A host whose SWAN records the device of each run, none for the CPU, and
// whether it ran the serial mode, and exits with status 3, with devices CUDA
// devices.
struct FakeHost {
    int devices = 0;
    int runs = 0;
    std::vector<std::optional<int>> run_devices;
    std::vector<bool> run_serial;

    Host host() {
        return {.executable = "/opt/bcuda/bin/bcuda",
                .cuda_devices = [this] { return devices; },
                .swan =
                    [this](std::optional<int> device, bool serial) {
                        ++runs;
                        run_devices.push_back(device);
                        run_serial.push_back(serial);
                        return 3;
                    }};
    }
};

Outcome run_with(const Args& args, const Build& build = {}, const Host& host = {}) {
    std::ostringstream out;
    std::ostringstream err;
    const int status = run(args, build, host, out, err);
    return {status, out.str(), err.str()};
}

// A build with the CUDA backend.
Build cuda_build() {
    return {.cuda_runtime = "13.5"};
}

TEST(Cli, VersionNamesTheCudaRuntime) {
    const Outcome outcome = run_with({"--version"}, cuda_build());
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, "bcuda " BARRACUDA_VERSION " (SWAN 41.51)\nCUDA runtime: 13.5\n");
    EXPECT_EQ(outcome.err, "");
}

TEST(Cli, VersionSaysWhenBuiltWithoutCuda) {
    const Outcome outcome = run_with({"--version"});
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, "bcuda " BARRACUDA_VERSION
                           " (SWAN 41.51)\nCUDA runtime: none (built without the CUDA backend)\n");
    EXPECT_EQ(outcome.err, "");
}

TEST(Cli, HelpPrintsUsageAndTheExitStatusRule) {
    const Outcome outcome = run_with({"--help"});
    EXPECT_EQ(outcome.status, 0);
    EXPECT_TRUE(
        outcome.out.starts_with("Usage: bcuda [--backend cuda|cuda-serial|cpu] [--device id]\n"))
        << outcome.out;
    EXPECT_NE(outcome.out.find("exits with the status of its last step"), std::string::npos)
        << outcome.out;
    EXPECT_EQ(outcome.err, "");
}

TEST(Cli, WithoutInputRunsSwanInThisProcessAndReturnsItsStatus) {
    FakeHost fake;
    for (const Args& args :
         {Args{"--backend", "cpu"}, Args{"--backend", "cuda", "--backend", "cpu"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, cuda_build(), fake.host());
        EXPECT_EQ(outcome.status, 3);
        EXPECT_EQ(outcome.out, "");
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.runs, 2);
}

TEST(Cli, CudaIsTheDefaultAndNeverFallsBackToTheCpu) {
    FakeHost fake;
    const std::string not_built =
        "bcuda: this bcuda was built without the CUDA backend. Run with --backend cpu.\n";
    const std::string no_device = "bcuda: no CUDA device was found. Run with --backend cpu.\n";
    struct Case {
        Args args;
        Build build;
        int devices;
        std::string err;
    };
    for (const Case& c : std::vector<Case>{
             {{}, {}, 1, not_built},
             {{"--backend", "cuda"}, {}, 1, not_built},
             {{}, cuda_build(), 0, no_device},
             {{"--device", "0"}, cuda_build(), 0, no_device},
             {{"--device", "2"},
              cuda_build(),
              2,
              "bcuda: there is no CUDA device 2. Found 2, numbered from 0.\n"},
             {{"-input", "case"}, {}, 1, not_built},
         }) {
        SCOPED_TRACE(::testing::PrintToString(c.args));
        fake.devices = c.devices;
        const Outcome outcome = run_with(c.args, c.build, fake.host());
        EXPECT_EQ(outcome.status, 1);
        EXPECT_EQ(outcome.out, "");
        EXPECT_EQ(outcome.err, c.err);
    }
    EXPECT_EQ(fake.runs, 0);
}

// With a GPU, the default CUDA backend runs on device 0, or on --device.
TEST(Cli, RunsOnTheCudaDeviceChosen) {
    FakeHost fake;
    fake.devices = 2;
    for (const Args& args : {Args{}, Args{"--backend", "cuda"}, Args{"--device", "1"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, cuda_build(), fake.host());
        EXPECT_EQ(outcome.status, 3);
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.run_devices, (std::vector<std::optional<int>>{0, 0, 1}));
    EXPECT_EQ(fake.run_serial, (std::vector<bool>{false, false, false}));
}

// cuda-serial runs the CUDA backend's serial mode, on device 0 or on --device.
TEST(Cli, RunsTheSerialModeForCudaSerial) {
    FakeHost fake;
    fake.devices = 2;
    for (const Args& args :
         {Args{"--backend", "cuda-serial"}, Args{"--device", "1", "--backend", "cuda-serial"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, cuda_build(), fake.host());
        EXPECT_EQ(outcome.status, 3);
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.run_devices, (std::vector<std::optional<int>>{0, 1}));
    EXPECT_EQ(fake.run_serial, (std::vector<bool>{true, true}));
    // Like cuda, it needs a GPU.
    fake.devices = 0;
    const Outcome outcome = run_with({"--backend", "cuda-serial"}, cuda_build(), fake.host());
    EXPECT_EQ(outcome.status, 1);
    EXPECT_EQ(outcome.err, "bcuda: no CUDA device was found. Run with --backend cpu.\n");
    EXPECT_EQ(fake.runs, 2);
}

TEST(Cli, RejectsBadOptionValues) {
    FakeHost fake;
    struct Case {
        Args args;
        std::string err;
    };
    for (const Case& c : std::vector<Case>{
             {{"--backend", "gpu"},
              "bcuda: unknown backend 'gpu'. Choose --backend cuda, cuda-serial or cpu.\n"},
             {{"--backend", "CPU"},
              "bcuda: unknown backend 'CPU'. Choose --backend cuda, cuda-serial or cpu.\n"},
             {{"--device", "x"}, "bcuda: --device needs a device number, such as 0, not 'x'.\n"},
             {{"--device", "-1"}, "bcuda: --device needs a device number, such as 0, not '-1'.\n"},
             {{"--device", "1x"}, "bcuda: --device needs a device number, such as 0, not '1x'.\n"},
             {{"--device", ""}, "bcuda: --device needs a device number, such as 0, not ''.\n"},
             {{"--device", "99999999999"},
              "bcuda: --device needs a device number, such as 0, not '99999999999'.\n"},
             {{"--backend"}, "bcuda: --backend needs a value.\n"},
             {{"--device"}, "bcuda: --device needs a value.\n"},
             {{"--backend", "cpu", "--device"}, "bcuda: --device needs a value.\n"},
             {{"--backend", "cpu", "--device", "0"},
              "bcuda: --device chooses a CUDA device, so it needs --backend cuda.\n"},
         }) {
        SCOPED_TRACE(::testing::PrintToString(c.args));
        const Outcome outcome = run_with(c.args, cuda_build(), fake.host());
        EXPECT_EQ(outcome.status, 1);
        EXPECT_EQ(outcome.out, "");
        EXPECT_EQ(outcome.err, c.err);
    }
    EXPECT_EQ(fake.runs, 0);
}

TEST(Cli, RejectsOmpAndMpiNamingTheBackendOption) {
    FakeHost fake;
    for (const Args& args : {Args{"-omp", "4"}, Args{"-mpi", "2"}, Args{"-omp"}, Args{"-mpi"},
                             Args{"-input", "case", "-mpi", "2"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, {}, fake.host());
        EXPECT_EQ(outcome.status, 1);
        EXPECT_EQ(outcome.out, "");
        EXPECT_EQ(outcome.err, "bcuda: " + std::string(args[args.size() > 2 ? 2 : 0]) +
                                   " is not supported. bcuda runs SWAN on a GPU or on one CPU "
                                   "core: choose with --backend cuda|cpu.\n");
    }
    EXPECT_EQ(fake.runs, 0);
}

// swanrun reads its arguments in pairs and stops at the first it does not
// know, with exit status 0.
TEST(Cli, AnUnknownParameterPrintsSwanrunsUsageAndSucceeds) {
    FakeHost fake;
    for (const Args& args :
         {Args{"--verbose", "1"}, Args{"--version", "--help"},
          Args{"-input", "case", "--verbose", "x"}, Args{"--verbose", "1", "-omp", "4"},
          Args{"--verbose", "1", "--backend"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, {}, fake.host());
        EXPECT_EQ(outcome.status, 0);
        EXPECT_EQ(outcome.out,
                  "unknown parameter: " + std::string(args[args[0] == "-input" ? 2 : 0]) + "\n" +
                      kUsage + "\n");
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.runs, 0);
}

// Without a name, or with an argument left over, bcuda runs as swanrun, which
// asks for the name first.
TEST(Cli, AMissingNamePrintsSwanrunsError) {
    FakeHost fake;
    for (const Args& args :
         {Args{"-input"}, Args{"case"}, Args{""}, Args{"-input", ""},
          Args{"--backend", "cpu", "-input"}, Args{"--backend", "cpu", "--help"}}) {
        SCOPED_TRACE(::testing::PrintToString(args));
        const Outcome outcome = run_with(args, {}, fake.host());
        EXPECT_EQ(outcome.status, 1);
        EXPECT_EQ(outcome.out,
                  std::string("\n***ERROR: no name SWAN input file given!\n\n") + kUsage + "\n");
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.runs, 0);
}

// -input takes the name as basename(1) does, so the command file is looked
// for in the working directory.
TEST(Cli, InputNamesTheSwnFileAsBasenameDoes) {
    FakeHost fake;
    struct Case {
        std::string_view name;
        std::string swn;
    };
    for (const Case& c : std::vector<Case>{
             {"bcuda-no-such-case", "bcuda-no-such-case.swn"},
             {"bcuda-no-such-case.swn", "bcuda-no-such-case.swn"},
             {"dir/sub/bcuda-no-such-case.swn", "bcuda-no-such-case.swn"},
             {"/abs/bcuda-no-such-case", "bcuda-no-such-case.swn"},
             {"bcuda-no-such-case.swn/", "bcuda-no-such-case.swn"},
             {"bcuda-no-such-case.swn.swn", "bcuda-no-such-case.swn.swn"},
             {".swn", ".swn.swn"},
             {"/", "/.swn"},
             {"//", "/.swn"},
         }) {
        SCOPED_TRACE(c.name);
        const Outcome outcome = run_with({"-input", c.name, "--backend", "cpu"}, {}, fake.host());
        EXPECT_EQ(outcome.status, 1);
        EXPECT_EQ(outcome.out,
                  "bcuda is /opt/bcuda/bin/bcuda\nfile " + c.swn + " does not exist\n");
        EXPECT_EQ(outcome.err, "");
    }
    EXPECT_EQ(fake.runs, 0);
}

}  // namespace
}  // namespace barracuda::app
