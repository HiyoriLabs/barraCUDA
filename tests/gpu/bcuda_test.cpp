// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// bcuda itself on the CUDA backend: a run under -input, where SWAN runs in a
// child process, a run that the CUDA backend refuses, one that only its
// serial mode runs, and runs that a device guard stops after its message.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gpu/guard_stop.hpp"

namespace {

namespace fs = std::filesystem;

struct Outcome {
    int status = -1;
    std::string out;
    std::string err;
};

std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// Runs the built bcuda with args in dir, its output to files there.
Outcome run_bcuda(std::vector<std::string> args, const fs::path& dir) {
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addchdir_np(&actions, dir.c_str());
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "bcuda.out",
                                     O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "bcuda.err",
                                     O_WRONLY | O_CREAT | O_TRUNC, 0644);
    std::string program = BCUDA_PATH;
    std::vector<char*> argv{program.data()};
    for (std::string& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int error = posix_spawn(&pid, program.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    Outcome outcome;
    if (error != 0) {
        ADD_FAILURE() << "cannot run " << program << ": " << std::strerror(error);
        return outcome;
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    outcome.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    outcome.out = read_file(dir / "bcuda.out");
    outcome.err = read_file(dir / "bcuda.err");
    return outcome;
}

// Each test in a directory of its own, with a copy of a corpus case.
class BcudaOnTheGpu : public ::testing::Test {
protected:
    void SetUp() override {
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    // bcuda_test/ stays: tests in other processes may be creating their
    // directories in it.
    void TearDown() override {
        if (!HasFailure()) {
            fs::remove_all(dir_);
        }
    }

    // The files of corpus case name in the test's directory, its INPUT as
    // input, under another name if given.
    void copy_case(const std::string& name, const std::string& input = "INPUT") const {
        for (const fs::directory_entry& entry :
             fs::directory_iterator(fs::path(BARRACUDA_CORPUS_DIR) / name)) {
            const fs::path file = entry.path().filename();
            fs::copy_file(entry.path(), dir_ / (file == "INPUT" ? fs::path(input) : file));
        }
    }

    // Runs a case on which SWBIDW's guard stops the device's sweep
    // (gpu/guard_stop.hpp) with backend: bcuda writes the guard's message to
    // PRINT, from the ring of the serial mode or of the split sweep's
    // writers, and stops the run.
    void expect_the_guards_message_then_a_stop(const std::string& backend, bool mesh) const {
        fs::remove_all(dir_);
        barracuda::test::stage_guard_stop(dir_, mesh);
        const Outcome outcome = run_bcuda({"--backend", backend}, dir_);
        EXPECT_EQ(outcome.status, 1);
        EXPECT_NE(outcome.err.find("a sweep stopped on the device"), std::string::npos)
            << outcome.err;
        EXPECT_TRUE(read_file(dir_ / "PRINT").ends_with(barracuda::test::kSwbidwStop));
    }

    const fs::path dir_ = fs::current_path() / "bcuda_test" /
                          ::testing::UnitTest::GetInstance()->current_test_info()->name();
};

// Under -input, bcuda runs SWAN in a child process, which must be the first
// to start CUDA.
TEST_F(BcudaOnTheGpu, RunsACorpusCaseUnderInput) {
    copy_case("synthetic/transect", "transect.swn");
    const Outcome outcome = run_bcuda({"--backend", "cuda", "-input", "transect"}, dir_);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.err, "");
    EXPECT_TRUE(fs::exists(dir_ / "transect.prt"));
    EXPECT_TRUE(outcome.out.ends_with(read_file(dir_ / "norm_end"))) << outcome.out;
    EXPECT_NE(read_file(dir_ / "norm_end").find("Normal end of run"), std::string::npos);
}

// SWPREP allocates the diffraction parameters only for IDIFFR 1, and DIFPAR
// writes them at every grid point, so the CUDA backend stops a run with
// another IDIFFR at its computation and names the option.
TEST_F(BcudaOnTheGpu, NamesAnOptionOnlyTheCpuRuns) {
    copy_case("synthetic/outer");
    std::string input = read_file(dir_ / "INPUT");
    input.insert(input.find("COMPUTE"), "DIFFRACTION 2\n");
    std::ofstream(dir_ / "INPUT", std::ios::binary) << input;
    const Outcome outcome = run_bcuda({"--backend", "cuda"}, dir_);
    EXPECT_EQ(outcome.status, 1);
    EXPECT_EQ(outcome.err,
              "bcuda: the CUDA backend cannot run this computation: diffraction other than "
              "IDIFFR 1 with its parameters at every point. Run with --backend cpu.\n");
}

// A computation with TRACE writes from every point of its sweeps, which the
// CUDA backend runs only in its serial mode: --backend cuda refuses it, and
// --backend cuda-serial runs it.
TEST_F(BcudaOnTheGpu, RunsTheSweepsThatWriteWithCudaSerial) {
    copy_case("outputs/trace");
    const Outcome refused = run_bcuda({"--backend", "cuda"}, dir_);
    EXPECT_EQ(refused.status, 1);
    EXPECT_EQ(refused.err,
              "bcuda: the CUDA backend cannot run this computation: TRACE. Run with "
              "--backend cpu.\n");
    fs::remove(dir_ / "norm_end");
    const Outcome serial = run_bcuda({"--backend", "cuda-serial"}, dir_);
    EXPECT_EQ(serial.status, 0);
    EXPECT_EQ(serial.err, "");
    EXPECT_NE(read_file(dir_ / "norm_end").find("Normal end of run"), std::string::npos);
}

// Where SWAN reads outside SWBIDW's tables, the device stops after the
// guard's message: in the serial mode, on a regular grid and on a mesh, and
// at a writer of the split sweep, which the CUDA backend runs for test points.
TEST_F(BcudaOnTheGpu, PassesOnTheGuardsMessageInTheSerialMode) {
    expect_the_guards_message_then_a_stop("cuda-serial", false);
}
TEST_F(BcudaOnTheGpu, PassesOnTheGuardsMessageInAMeshsSerialMode) {
    expect_the_guards_message_then_a_stop("cuda-serial", true);
}
TEST_F(BcudaOnTheGpu, PassesOnTheGuardsMessageAtASplitWriter) {
    expect_the_guards_message_then_a_stop("cuda", false);
}

}  // namespace
