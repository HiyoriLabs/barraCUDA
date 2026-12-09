// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "app/cli.hpp"

#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Outcome {
    int status = -1;
    std::string out;
    std::string err;
};

// Reads everything the child wrote to a capture file, then closes it.
std::string read_and_close(int fd) {
    std::string text;
    std::array<char, 4096> buffer{};
    ssize_t n = 0;
    while ((n = pread(fd, buffer.data(), buffer.size(), static_cast<off_t>(text.size()))) > 0) {
        text.append(buffer.data(), static_cast<std::size_t>(n));
    }
    EXPECT_EQ(n, 0) << std::strerror(errno);
    EXPECT_EQ(close(fd), 0);
    return text;
}

// Runs the built bcuda with args in dir, with the variables of env ("NAME=value")
// in place of the environment's of those names, and captures its exit status
// and output.
Outcome run_bcuda(std::vector<std::string> args, const fs::path& dir = ".",
                  std::vector<std::string> env = {}) {
    // In-memory capture files. Close-on-exec keeps these descriptors out of
    // the child; the copies that dup2 puts on stdout and stderr stay open.
    const int out = memfd_create("stdout", MFD_CLOEXEC);
    const int err = memfd_create("stderr", MFD_CLOEXEC);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, out, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err, STDERR_FILENO);
    posix_spawn_file_actions_addchdir_np(&actions, dir.c_str());

    std::string program = BCUDA_PATH;
    std::vector<char*> argv{program.data()};
    for (std::string& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    std::vector<char*> envp;
    for (char** entry = environ; *entry != nullptr; ++entry) {
        const std::string_view variable(*entry);
        const std::string_view name = variable.substr(0, variable.find('=') + 1);
        if (std::none_of(env.begin(), env.end(),
                         [&](const std::string& set) { return set.starts_with(name); })) {
            envp.push_back(*entry);
        }
    }
    for (std::string& set : env) {
        envp.push_back(set.data());
    }
    envp.push_back(nullptr);

    pid_t pid = 0;
    const int spawn_error =
        posix_spawn(&pid, program.c_str(), &actions, nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&actions);
    Outcome outcome;
    if (spawn_error != 0) {
        ADD_FAILURE() << "cannot run " << program << ": " << std::strerror(spawn_error);
    } else {
        int status = 0;
        waitpid(pid, &status, 0);
        // A shell reports a process killed by a signal as 128 + the signal.
        outcome.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    outcome.out = read_and_close(out);
    outcome.err = read_and_close(err);
    return outcome;
}

TEST(BcudaProcess, VersionReportsTheLinkedCudaRuntime) {
    const Outcome outcome = run_bcuda({"--version"});
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, "bcuda " BARRACUDA_VERSION
                           " (SWAN 41.51)\nCUDA runtime: " BARRACUDA_EXPECTED_CUDA_RUNTIME "\n");
    EXPECT_EQ(outcome.err, "");
}

TEST(BcudaProcess, HelpGoesToStdout) {
    const Outcome outcome = run_bcuda({"--help"});
    EXPECT_EQ(outcome.status, 0);
    EXPECT_TRUE(outcome.out.starts_with("Usage: bcuda")) << outcome.out;
    EXPECT_EQ(outcome.err, "");
}

// The CUDA backend is the default, and bcuda never falls back to the CPU:
// without a CUDA device to run on, here hidden from it, it asks for the CPU.
TEST(BcudaProcess, NoArgumentsAsksForTheCpuBackendOnStderr) {
    const Outcome outcome = run_bcuda({}, ".", {"CUDA_VISIBLE_DEVICES="});
    EXPECT_EQ(outcome.status, 1);
    EXPECT_EQ(outcome.out, "");
    EXPECT_TRUE(outcome.err.starts_with("bcuda: ")) << outcome.err;
    EXPECT_TRUE(outcome.err.ends_with(" Run with --backend cpu.\n")) << outcome.err;
}

std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

void write_file(const fs::path& path, std::string_view text) {
    std::ofstream(path, std::ios::binary) << text;
}

// The names in the working directory.
std::set<std::string> files() {
    std::set<std::string> names;
    for (const fs::directory_entry& entry : fs::directory_iterator(".")) {
        names.insert(entry.path().filename().string());
    }
    return names;
}

// What SWAN does to the files that swanrun handles: it reads INPUT, which this
// fake copies to INPUT.seen, and writes PRINT, Errfile, ERRPTS and norm_end.
// Its exit status, 7, is one that swanrun ignores.
int swan_writing_everything() {
    std::error_code error;
    fs::copy_file("INPUT", "INPUT.seen", error);
    write_file("PRINT", "print\n");
    write_file("Errfile", "errfile\n");
    write_file("ERRPTS", "errpts\n");
    write_file("norm_end", " Normal end of run case");
    return 7;
}

constexpr std::array<std::string_view, 4> kArgs = {"-input", "case", "--backend", "cpu"};
constexpr std::string_view kType = "bcuda is /opt/bcuda/bin/bcuda\n";

// Runs each test in a directory of its own, under the one the tests start in.
class Swanrun : public ::testing::Test {
protected:
    void SetUp() override {
        fs::remove_all(dir_);
        fs::create_directories(dir_);
        fs::current_path(dir_);
    }

    void TearDown() override {
        fs::current_path(start_);
        // cli_test/ stays: tests in other processes may be creating their
        // directories in it.
        fs::remove_all(dir_);
    }

    // Runs bcuda with args in this process, with swan in place of SWAN.
    static Outcome bcuda(std::span<const std::string_view> args, std::function<int()> swan) {
        std::ostringstream out;
        std::ostringstream err;
        const barracuda::app::Host host{
            .executable = "/opt/bcuda/bin/bcuda",
            .cuda_devices = {},
            .swan = [swan = std::move(swan)](std::optional<int> /*cuda_device*/, bool /*serial*/) {
                return swan();
            }};
        const int status = barracuda::app::run(args, {}, host, out, err);
        return {status, out.str(), err.str()};
    }

    const fs::path start_ = fs::current_path();
    const fs::path dir_ =
        start_ / "cli_test" / ::testing::UnitTest::GetInstance()->current_test_info()->name();
};

TEST_F(Swanrun, RunsSwanOnACopyOfTheSwnFileAndRenamesItsFiles) {
    write_file("case.swn", "PROJECT 'case'\nSTOP\n");
    const Outcome outcome = bcuda(kArgs, swan_writing_everything);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, std::string(kType) + " Normal end of run case");
    EXPECT_EQ(outcome.err, "");
    EXPECT_EQ(files(), (std::set<std::string>{"INPUT.seen", "case.erf", "case.erp", "case.prt",
                                              "case.swn", "norm_end"}));
    EXPECT_EQ(read_file("INPUT.seen"), "PROJECT 'case'\nSTOP\n");
    EXPECT_EQ(read_file("case.prt"), "print\n");
    EXPECT_EQ(read_file("case.erf"), "errfile\n");
    EXPECT_EQ(read_file("case.erp"), "errpts\n");
    EXPECT_EQ(read_file("case.swn"), "PROJECT 'case'\nSTOP\n");
}

TEST_F(Swanrun, FindsTheSwnFileInTheWorkingDirectoryAsBasenameNamesIt) {
    write_file("case.swn", "commands");
    constexpr std::array<std::string_view, 4> args = {"-input", "elsewhere/case.swn", "--backend",
                                                      "cpu"};
    const Outcome outcome = bcuda(args, swan_writing_everything);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(read_file("INPUT.seen"), "commands");
    EXPECT_EQ(files(), (std::set<std::string>{"INPUT.seen", "case.erf", "case.erp", "case.prt",
                                              "case.swn", "norm_end"}));
}

TEST_F(Swanrun, AMissingSwnFileStopsBeforeSwan) {
    write_file("other.swn", "commands");
    const Outcome outcome = bcuda(kArgs, swan_writing_everything);
    EXPECT_EQ(outcome.status, 1);
    EXPECT_EQ(outcome.out, std::string(kType) + "file case.swn does not exist\n");
    EXPECT_EQ(outcome.err, "");
    EXPECT_EQ(files(), (std::set<std::string>{"other.swn"}));
}

TEST_F(Swanrun, ReplacesAnExistingInput) {
    write_file("case.swn", "new");
    write_file("INPUT", "old and longer");
    const Outcome outcome = bcuda(kArgs, swan_writing_everything);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(read_file("INPUT.seen"), "new");
    EXPECT_FALSE(fs::exists("INPUT"));
}

TEST_F(Swanrun, LeavesAloneWhatSwanDidNotWrite) {
    write_file("case.swn", "commands");
    const Outcome outcome = bcuda(kArgs, [] { return 0; });
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, kType);
    EXPECT_EQ(outcome.err, "");
    EXPECT_EQ(files(), (std::set<std::string>{"case.swn"}));
}

// swanrun moves PRINT and prints norm_end only when they are regular files
// (test -f), but moves Errfile and ERRPTS whenever they are readable (test -r).
TEST_F(Swanrun, TestsEachFileAsSwanrunDoes) {
    write_file("case.swn", "commands");
    const Outcome outcome = bcuda(kArgs, [] {
        std::error_code error;
        for (const char* name : {"PRINT", "Errfile", "ERRPTS", "norm_end"}) {
            fs::create_directory(name, error);
        }
        return 0;
    });
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, kType);
    EXPECT_EQ(outcome.err, "");
    EXPECT_EQ(files(),
              (std::set<std::string>{"PRINT", "case.erf", "case.erp", "case.swn", "norm_end"}));
}

// cp and mv put a file into a target that is a directory, and rm -f cannot
// remove a directory, which makes the exit status 1.
TEST_F(Swanrun, CopiesAndMovesIntoDirectoriesAsCpAndMvDo) {
    write_file("case.swn", "commands");
    fs::create_directory("INPUT");
    fs::create_directory("case.prt");
    const Outcome outcome = bcuda(kArgs, swan_writing_everything);
    EXPECT_EQ(outcome.status, 1);
    EXPECT_EQ(outcome.out, std::string(kType) + " Normal end of run case");
    EXPECT_EQ(outcome.err, "bcuda: cannot remove 'INPUT': Is a directory\n");
    EXPECT_EQ(read_file("INPUT/case.swn"), "commands");
    EXPECT_EQ(read_file("case.prt/PRINT"), "print\n");
    EXPECT_FALSE(fs::exists("INPUT.seen"));
}

TEST_F(Swanrun, ReportsWhatItCannotCopyOrMoveAndCarriesOn) {
    fs::create_directory("case.swn");
    fs::create_directories("case.prt/PRINT/full");
    const Outcome outcome = bcuda(kArgs, swan_writing_everything);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, std::string(kType) + " Normal end of run case");
    EXPECT_TRUE(outcome.err.starts_with("bcuda: cannot copy 'case.swn' to 'INPUT': "))
        << outcome.err;
    EXPECT_NE(outcome.err.find("\nbcuda: cannot move 'PRINT' to 'case.prt/PRINT': "),
              std::string::npos)
        << outcome.err;
    EXPECT_EQ(read_file("PRINT"), "print\n");
    EXPECT_EQ(read_file("case.erf"), "errfile\n");
    EXPECT_EQ(read_file("case.erp"), "errpts\n");
}

// Like dash, bcuda reports a SWAN that a signal killed, unless the signal was
// SIGINT or SIGPIPE, and carries on.
TEST_F(Swanrun, ReportsASwanThatASignalKilledAndCarriesOn) {
    struct Case {
        int signal;
        std::string err;
    };
    for (const Case& c : {Case{SIGTERM, "Terminated\n"}, Case{SIGKILL, "Killed\n"},
                          Case{SIGINT, ""}, Case{SIGPIPE, ""}}) {
        SCOPED_TRACE(c.signal);
        write_file("case.swn", "commands");
        const Outcome outcome = bcuda(kArgs, [&c] {
            write_file("PRINT", "print\n");
            (void)std::signal(c.signal, SIG_DFL);
            (void)std::raise(c.signal);
            return 0;
        });
        EXPECT_EQ(outcome.status, 0);
        EXPECT_EQ(outcome.out, kType);
        EXPECT_EQ(outcome.err, c.err);
        EXPECT_EQ(files(), (std::set<std::string>{"case.prt", "case.swn"}));
        fs::remove("case.prt");
    }
}

// An exception out of SWAN ends the child, never the tests it was forked from.
TEST_F(Swanrun, AnExceptionOutOfSwanAbortsTheChild) {
    write_file("case.swn", "commands");
    const Outcome outcome = bcuda(kArgs, []() -> int {
        rlimit core{};
        (void)getrlimit(RLIMIT_CORE, &core);
        core.rlim_cur = 0;
        (void)setrlimit(RLIMIT_CORE, &core);
        throw std::runtime_error("out of SWAN");
    });
    EXPECT_EQ(outcome.status, 0);
    EXPECT_EQ(outcome.out, kType);
    // A core_pattern that pipes to a handler, as on GitHub's runners, ignores
    // RLIMIT_CORE, so the kernel may still report a core dump.
    EXPECT_TRUE(outcome.err == "Aborted\n" || outcome.err == "Aborted (core dumped)\n")
        << outcome.err;
}

// The real bcuda runs SWAN on a corpus case. While the run reaches a SWAN
// routine that is not ported yet, the test is skipped.
TEST_F(Swanrun, RunsTheRealSwanOnACorpusCase) {
    for (const fs::directory_entry& entry :
         fs::directory_iterator(fs::path(BARRACUDA_CORPUS_DIR) / "synthetic" / "transect")) {
        const fs::path name = entry.path().filename();
        fs::copy_file(entry.path(), name == "INPUT" ? fs::path("transect.swn") : name);
    }
    // An unported routine aborts SWAN; keep the core out of the directory.
    rlimit core{};
    ASSERT_EQ(getrlimit(RLIMIT_CORE, &core), 0);
    core.rlim_cur = 0;
    ASSERT_EQ(setrlimit(RLIMIT_CORE, &core), 0);

    const Outcome outcome = run_bcuda({"--backend", "cpu", "-input", "transect"}, dir_);
    EXPECT_EQ(outcome.status, 0);
    EXPECT_TRUE(outcome.out.starts_with("bcuda is " + fs::canonical(BCUDA_PATH).string() + "\n"))
        << outcome.out;
    EXPECT_FALSE(fs::exists("INPUT"));
    if (outcome.err.find(" is not ported yet\n") != std::string::npos) {
        GTEST_SKIP() << outcome.err;
    }
    EXPECT_EQ(outcome.err, "");
    EXPECT_TRUE(fs::exists("transect.prt"));
    EXPECT_TRUE(outcome.out.ends_with(read_file("norm_end"))) << outcome.out;
}

}  // namespace
