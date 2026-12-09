// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend against the CPU backend on the corpus. PROGRAM SWAN of the
// port runs each case twice, once with each backend, each in a fresh process
// and a directory of its own, on one pinned time. Every file the two runs
// leave, their standard output and standard error, and their exit status must
// agree byte for byte, with each computation's MEMNL4 among the files where
// it has the exact quadruplets (RecordsMemnl4). The CPU backend runs the
// corpus as the reference does (tests/differential/program). The
// quasi-coherent model's scattering runs so too on decks of this file's own.
//
// A case whose CPU run reaches a routine not ported yet is skipped, naming
// it, as the program tests skip it. A case that the CUDA backend refuses
// holds a file cuda-refuses with the reason the backend gives
// (backend/cuda/unsupported.hpp): the CUDA run must stop with that refusal,
// so the file goes when the refusal does. In the serial mode, which runs
// what the sweeps write, a case refused for that runs and must agree, as
// must the split sweep's cases (outputs/split-*), which the backend runs in
// its split sweep otherwise.
//
// An unstructured case that the CUDA backend runs must run its sweeps'
// levels on the device, as the count of their launches beside the run's
// directory shows, unless it stops at an input error before any computation,
// and, but in the serial mode, leave the same files when it runs again, with
// another CUDA backend's every step on the device just before its own.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "backend/cuda/cuda_backend.hpp"
#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "gpu/guard_stop.hpp"
#include "model/modules.hpp"
#include "program/program.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda {
namespace {

namespace fs = std::filesystem;

// The time both runs read, as the program tests give their runs.
constexpr swan::LocalTime kRunTime = {2026, 11, 29, 21, 4, 38, 417};

class FixedClock final : public swan::Clock {
public:
    [[nodiscard]] swan::LocalTime now() const override { return kRunTime; }
};

enum class Backend : std::uint8_t { kCpu, kCuda, kInterleaved, kCudaFirstSweepPointByPoint };

// Two CUDA backends on one device: each call reaches the intruder first, then
// the backend whose results the run keeps, so that each of its steps on the
// device follows another backend's, as it may in a program that runs two.
// The intruder's results, which are the same, it drops.
class Interleaved final : public swan::ComputeBackend {
public:
    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        intruder_.admit_quasi_coherent(m, after);
        kept_.admit_quasi_coherent(m, after);
    }
    void start(const model::Modules& m, const swan::Computation& computation) override {
        intruder_.start(m, computation);
        kept_.start(m, computation);
    }
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        intruder_.admit_exact_quadruplets(m, io, depth, ndepth);
        kept_.admit_exact_quadruplets(m, io, depth, ndepth);
    }
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        intruder_.prepare_exact_quadruplets(m, io, ierror);
        kept_.prepare_exact_quadruplets(m, io, ierror);
    }
    void start_iteration(const model::Modules& m) override {
        intruder_.start_iteration(m);
        kept_.start_iteration(m);
    }
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        intruder_.smooth_biphase(m, io, hsibc);
        kept_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        intruder_.diffraction_parameters(m, io);
        kept_.diffraction_parameters(m, io);
    }
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        intruder_.setup(m, io, mstpda, setpda);
        kept_.setup(m, io, mstpda, setpda);
    }
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        int dropped = 0;
        intruder_.sweep(m, io, call, dropped);
        kept_.sweep(m, io, call, inocnt);
    }
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        int dropped = 0;
        intruder_.sweep_vertices(m, io, call, dropped);
        kept_.sweep_vertices(m, io, call, inocnt);
    }
    void start_vertex_iteration(const model::Modules& m) override {
        intruder_.start_vertex_iteration(m);
        kept_.start_vertex_iteration(m);
    }
    void tag_vertices(model::Modules& m) override {
        intruder_.tag_vertices(m);
        kept_.tag_vertices(m);
    }
    void fetch_action_density() override {
        intruder_.fetch_action_density();
        kept_.fetch_action_density();
    }
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override {
        (void)intruder_.stopping_criterion(m, io, criterion);
        return kept_.stopping_criterion(m, io, criterion);
    }
    void fetch() override {
        intruder_.fetch();
        kept_.fetch();
    }

private:
    backend::cuda::CudaBackend intruder_;
    backend::cuda::CudaBackend kept_;
};

// The CUDA backend with the first sweep of each computation run a point at a
// time: each point its own diagonal, in SWAN's order, which any sweep allows.
// The first sweep then holds one warp's work arrays, and the next one, which
// runs a diagonal's points at once, grows them.
class FirstSweepPointByPoint final : public swan::ComputeBackend {
public:
    explicit FirstSweepPointByPoint(swan::ComputeBackend& backend) : backend_(backend) {}

    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        backend_.admit_quasi_coherent(m, after);
    }
    void start(const model::Modules& m, const swan::Computation& computation) override {
        first_ = true;
        backend_.start(m, computation);
    }
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        backend_.admit_exact_quadruplets(m, io, depth, ndepth);
    }
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        backend_.prepare_exact_quadruplets(m, io, ierror);
    }
    void start_iteration(const model::Modules& m) override { backend_.start_iteration(m); }
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        backend_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        backend_.diffraction_parameters(m, io);
    }
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        backend_.setup(m, io, mstpda, setpda);
    }
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        if (!first_) {
            backend_.sweep(m, io, call, inocnt);
            return;
        }
        first_ = false;
        std::vector<swan::SweepPoint> points(call.points.begin(), call.points.end());
        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i].diagonal = static_cast<int>(i);
        }
        swan::SweepCall one_by_one = call;
        one_by_one.points = points;
        backend_.sweep(m, io, one_by_one, inocnt);
    }
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        backend_.sweep_vertices(m, io, call, inocnt);
    }
    void start_vertex_iteration(const model::Modules& m) override {
        backend_.start_vertex_iteration(m);
    }
    void tag_vertices(model::Modules& m) override { backend_.tag_vertices(m); }
    void fetch_action_density() override { backend_.fetch_action_density(); }
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override {
        return backend_.stopping_criterion(m, io, criterion);
    }
    void fetch() override { backend_.fetch(); }

private:
    swan::ComputeBackend& backend_;
    bool first_ = false;
};

// A backend that writes the MEMNL4 of each computation with the exact
// quadruplets (QUAD 51 to 53) as fetch() leaves it, each point's transfer
// from its last SOURCE, to memnl4-<n>.bin for the n-th, among the files that
// the runs compare: tables that a device kept from an earlier computation
// would change its bits where no output shows them.
class RecordsMemnl4 final : public swan::ComputeBackend {
public:
    explicit RecordsMemnl4(swan::ComputeBackend& backend) : backend_(backend) {}

    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        backend_.admit_quasi_coherent(m, after);
    }
    void start(const model::Modules& m, const swan::Computation& computation) override {
        const model::Swcomm3& c3 = m.swcomm3;
        memnl4_ = c3.iquad >= 51 && c3.iquad <= 53 ? computation.memnl4 : nullptr;
        size_ = static_cast<std::size_t>(c3.mdc) * static_cast<std::size_t>(c3.msc) *
                static_cast<std::size_t>(c3.mcgrd);
        backend_.start(m, computation);
    }
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        backend_.admit_exact_quadruplets(m, io, depth, ndepth);
    }
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        backend_.prepare_exact_quadruplets(m, io, ierror);
    }
    void start_iteration(const model::Modules& m) override { backend_.start_iteration(m); }
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        backend_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        backend_.diffraction_parameters(m, io);
    }
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        backend_.setup(m, io, mstpda, setpda);
    }
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        backend_.sweep(m, io, call, inocnt);
    }
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        backend_.sweep_vertices(m, io, call, inocnt);
    }
    void start_vertex_iteration(const model::Modules& m) override {
        backend_.start_vertex_iteration(m);
    }
    void tag_vertices(model::Modules& m) override { backend_.tag_vertices(m); }
    void fetch_action_density() override { backend_.fetch_action_density(); }
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override {
        return backend_.stopping_criterion(m, io, criterion);
    }
    void fetch() override {
        backend_.fetch();
        if (memnl4_ != nullptr) {
            ++computations_;
            std::ofstream("memnl4-" + std::to_string(computations_) + ".bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(memnl4_),  // NOLINT
                       static_cast<std::streamsize>(size_ * sizeof(float)));
        }
    }

private:
    swan::ComputeBackend& backend_;
    const float* memnl4_ = nullptr;
    std::size_t size_ = 0;
    int computations_ = 0;
};

std::string bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// The environment that tells ConformanceProcess.DISABLED_Run what to run.
constexpr const char* kBackendVariable = "BARRACUDA_CONFORMANCE_BACKEND";
constexpr const char* kDirVariable = "BARRACUDA_CONFORMANCE_DIR";
// Set to "diagnostic" or "serial" (tests/CMakeLists.txt), the CUDA runs run
// the backend's diagnostic device image, or its serial mode, which must run
// every case as the normal image does.
constexpr const char* kImageVariable = "BARRACUDA_CONFORMANCE_IMAGE";

backend::cuda::DeviceImage image() {
    const char* name = std::getenv(kImageVariable);
    if (name != nullptr && std::string_view(name) == "diagnostic") {
        return backend::cuda::DeviceImage::kDiagnostic;
    }
    if (name != nullptr && std::string_view(name) == "serial") {
        return backend::cuda::DeviceImage::kSerial;
    }
    return backend::cuda::DeviceImage::kFastest;
}

// PROGRAM SWAN of the port in dir, in a fresh process: this test program
// again, running only ConformanceProcess.DISABLED_Run. A fork would not do,
// as CUDA does not work in a child forked after it started. The run's
// standard output and error go to files beside the case's, out.txt and
// err.txt, and its exit status to status.txt. Returns how the process ended
// abnormally, or nothing if it exited normally. image, if given, is the CUDA
// backend's device image in place of the test's: "serial", "diagnostic", or
// empty for the fastest.
std::string run_program(Backend backend, const fs::path& dir,
                        std::optional<std::string_view> image = std::nullopt) {
    std::vector<std::string> args = {"/proc/self/exe",
                                     "--gtest_filter=ConformanceProcess.DISABLED_Run",
                                     "--gtest_also_run_disabled_tests"};
    std::vector<std::string> env;
    const std::string image_entry = std::string(kImageVariable) + "=";
    for (char** entry = environ; *entry != nullptr; ++entry) {
        if (!image || !std::string_view(*entry).starts_with(image_entry)) {
            env.emplace_back(*entry);
        }
    }
    if (image && !image->empty()) {
        env.push_back(image_entry + std::string(*image));
    }
    env.push_back(std::string(kBackendVariable) +
                  (backend == Backend::kCuda                         ? "=cuda"
                   : backend == Backend::kInterleaved                ? "=interleaved"
                   : backend == Backend::kCudaFirstSweepPointByPoint ? "=cuda-first-point-by-point"
                                                                     : "=cpu"));
    env.push_back(std::string(kDirVariable) + "=" + dir.string());
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    std::vector<char*> envp;
    envp.reserve(env.size() + 1);
    for (std::string& variable : env) {
        envp.push_back(variable.data());
    }
    envp.push_back(nullptr);
    // The test program's own messages go nowhere.
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    pid_t child = 0;
    const int error = posix_spawn(&child, argv[0], &actions, nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&actions);
    if (error != 0) {
        return std::string("posix_spawn: ") + std::strerror(error);
    }
    int status = 0;
    while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return {};
    }
    return "the run in " + dir.string() + " ended abnormally: " +
           (WIFSIGNALED(status) ? "signal " + std::to_string(WTERMSIG(status))
                                : "exit " + std::to_string(WEXITSTATUS(status)));
}

// A run's backend, which after each sweep of a computation with the multiple
// DIA (QUAD 4) writes to mdia.txt the module state that SOURCE's loop over
// its lambdas leaves: PQUAD(1), which a later computation's FAC4WW reads, and
// MSC4MI to MDC4MA and AF11, which the next SWCOMP's FAC4WW replaces. These
// must be SWAN's on either backend after every sweep, whichever of the
// sweep's points ran the loop, if any. It notes too whether the run started a
// computation, which a case that stops at an input error doesn't.
class MdiaRecorder final : public swan::ComputeBackend {
public:
    explicit MdiaRecorder(swan::ComputeBackend& backend) : backend_(backend) {}

    void admit_quasi_coherent(const model::Modules& m, bool after) override {
        backend_.admit_quasi_coherent(m, after);
    }
    void start(const model::Modules& m, const swan::Computation& computation) override {
        mdia_ = m.swcomm3.iquad == 4;
        started_ = true;
        backend_.start(m, computation);
    }
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override {
        backend_.admit_exact_quadruplets(m, io, depth, ndepth);
    }
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override {
        backend_.prepare_exact_quadruplets(m, io, ierror);
    }
    void start_iteration(const model::Modules& m) override { backend_.start_iteration(m); }
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        backend_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        backend_.diffraction_parameters(m, io);
    }
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override {
        backend_.setup(m, io, mstpda, setpda);
    }
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override {
        backend_.sweep(m, io, call, inocnt);
        record(m, call.iter, call.swpdir);
    }
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        backend_.sweep_vertices(m, io, call, inocnt);
        record(m, call.iter, call.swpdir);
    }
    void start_vertex_iteration(const model::Modules& m) override {
        backend_.start_vertex_iteration(m);
    }
    void tag_vertices(model::Modules& m) override { backend_.tag_vertices(m); }
    void fetch_action_density() override { backend_.fetch_action_density(); }
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override {
        return backend_.stopping_criterion(m, io, criterion);
    }
    void fetch() override { backend_.fetch(); }

    [[nodiscard]] bool started() const { return started_; }

private:
    static std::string bits(float x) {
        std::array<char, 9> hex{};
        (void)std::snprintf(hex.data(), hex.size(), "%08x", std::bit_cast<std::uint32_t>(x));
        return hex.data();
    }

    void record(const model::Modules& m, int iter, int swpdir) {
        if (!mdia_) {
            return;
        }
        if (!out_.is_open()) {
            out_.open("mdia.txt");
        }
        const model::Swcomm3& c3 = m.swcomm3;
        out_ << "iteration " << iter << ", sweep " << swpdir << ": PQUAD(1) " << bits(c3.pquad(1))
             << ", MSC4MI to MDC4MA " << c3.msc4mi << ' ' << c3.msc4ma << ' ' << c3.mdc4mi << ' '
             << c3.mdc4ma << ", AF11";
        const fortran::Array<float, 1>& af11 = m.m_snl4.af11;
        if (af11.allocated()) {
            out_ << '(' << af11.lbound() << ':' << af11.ubound() << ')';
            for (std::ptrdiff_t i = 0; i < af11.size(); ++i) {
                out_ << ' ' << bits(af11.data()[i]);
            }
        }
        out_ << '\n';
    }

    swan::ComputeBackend& backend_;
    bool mdia_ = false;
    bool started_ = false;
    std::ofstream out_;
};

// The process of run_program, which no ordinary run of the tests runs.
TEST(ConformanceProcess, DISABLED_Run) {
    const char* backend = std::getenv(kBackendVariable);
    const char* dir = std::getenv(kDirVariable);
    if (backend == nullptr || dir == nullptr) {
        GTEST_SKIP() << "runs only in the processes of run_program";
    }
    fs::current_path(dir);
    (void)std::fflush(nullptr);
    for (const auto& [fd, name] :
         {std::pair{STDOUT_FILENO, "out.txt"}, std::pair{STDERR_FILENO, "err.txt"}}) {
        const int file = ::open(name, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        ASSERT_GE(file, 0);
        ASSERT_GE(::dup2(file, fd), 0);
        (void)::close(file);
    }
    int status = 0;
    {
        const auto m = std::make_unique<model::Modules>();
        fortran::Io io;
        const FixedClock clock;
        try {
            if (std::string_view(backend) == "cuda") {
                backend::cuda::CudaBackend cuda(0, image());
                MdiaRecorder recorder(cuda);
                RecordsMemnl4 recorded(recorder);
                status = swan::program(*m, io, clock, {.backend = &recorded});
                std::ofstream(std::string(dir) + ".launches")
                    << (recorder.started() ? std::to_string(cuda.vertex_launches()) : "none");
            } else if (std::string_view(backend) == "interleaved") {
                Interleaved interleaved;
                MdiaRecorder recorder(interleaved);
                RecordsMemnl4 recorded(recorder);
                status = swan::program(*m, io, clock, {.backend = &recorded});
            } else if (std::string_view(backend) == "cuda-first-point-by-point") {
                backend::cuda::CudaBackend cuda(0);
                FirstSweepPointByPoint first(cuda);
                MdiaRecorder recorder(first);
                RecordsMemnl4 recorded(recorder);
                status = swan::program(*m, io, clock, {.backend = &recorded});
            } else {
                backend::cpu::CpuBackend cpu;
                MdiaRecorder recorder(cpu);
                RecordsMemnl4 recorded(recorder);
                status = swan::program(*m, io, clock, {.backend = &recorded});
            }
        } catch (const std::exception& error) {
            (void)std::fprintf(stderr, "%s\n", error.what());
            status = 99;
        }
        // SWMATR's plane numbers as the run leaves them, which must be SWAN's
        // on either backend, whatever the device does with them meanwhile.
        const model::Swcomm3& c3 = m->swcomm3;
        std::ofstream("planes.txt")
            << c3.jdis0 << ' ' << c3.jdis1 << ' ' << c3.jgen0 << ' ' << c3.jgen1 << ' ' << c3.jred0
            << ' ' << c3.jred1 << ' ' << c3.jtra0 << ' ' << c3.jtra1 << ' ' << c3.jaold << ' '
            << c3.jlek1 << '\n';
    }
    std::ofstream("status.txt") << status;
    std::exit(0);
}

// The files under dir, by their path relative to it, with their bytes.
std::map<std::string, std::string> files(const fs::path& dir) {
    std::map<std::string, std::string> found;
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.is_regular_file()) {
            found[fs::relative(entry.path(), dir).string()] = bytes(entry.path());
        }
    }
    return found;
}

// Where two texts first differ, by line, or empty if they agree.
std::string first_difference(const std::string& cpu, const std::string& cuda) {
    if (cpu == cuda) {
        return {};
    }
    const auto at = static_cast<std::size_t>(
        std::mismatch(cpu.begin(), cpu.end(), cuda.begin(), cuda.end()).first - cpu.begin());
    const auto line = std::count(cpu.begin(), cpu.begin() + static_cast<std::ptrdiff_t>(at), '\n');
    const auto line_of = [at](const std::string& text) {
        const std::size_t start = text.rfind('\n', at == 0 ? 0 : at - 1);
        const std::size_t from = start == std::string::npos ? 0 : start + 1;
        return text.substr(from, text.find('\n', from) - from);
    };
    return "line " + std::to_string(line + 1) + ": cpu \"" + line_of(cpu) + "\", cuda \"" +
           line_of(cuda) + "\"";
}

// The routine that fortran::unported names in err, or "" if it names none.
std::string unported_routine(const std::string& err) {
    constexpr std::string_view kBefore = "barracuda: SWAN routine ";
    constexpr std::string_view kAfter = " is not ported yet";
    const std::size_t at = err.find(kBefore);
    if (at == std::string::npos) {
        return "";
    }
    const std::size_t start = at + kBefore.size();
    const std::size_t end = err.find(kAfter, start);
    return end == std::string::npos ? "" : err.substr(start, end - start);
}

// Every case of every set under tests/corpus/, such as "upstream/a11refr".
std::vector<std::string> corpus_cases() {
    std::vector<std::string> names;
    for (const auto& set : fs::directory_iterator(BARRACUDA_CORPUS_DIR)) {
        if (!set.is_directory()) {
            continue;
        }
        for (const auto& entry : fs::directory_iterator(set.path())) {
            if (entry.is_directory()) {
                names.push_back(set.path().filename().string() + "/" +
                                entry.path().filename().string());
            }
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

// Why the CUDA backend refuses the case, from its cuda-refuses file, or
// nothing if the case has none.
std::optional<std::string> refusal(const std::string& name) {
    const fs::path marker = fs::path(BARRACUDA_CORPUS_DIR) / name / "cuda-refuses";
    if (!fs::exists(marker)) {
        return std::nullopt;
    }
    std::string reason = bytes(marker);
    while (!reason.empty() && reason.back() == '\n') {
        reason.pop_back();
    }
    return reason;
}

// The option that the diagnostic image refused in the run in dir, one that
// its cases don't verify yet although the normal image runs it
// (backend/cuda/unsupported.hpp), or "" if it refused none. Forced on a
// case, the image names why it runs: for the image, or for what the case's
// sweeps write.
std::string image_refusal(const fs::path& dir) {
    constexpr std::string_view kBefore = "the CUDA backend cannot run this computation: ";
    const std::string err = bytes(dir / "err.txt");
    const std::size_t at = err.rfind(kBefore);
    if (image() == backend::cuda::DeviceImage::kFastest || at == std::string::npos) {
        return "";
    }
    for (const std::string_view after :
         {" in the diagnostic device image. Run with --backend cpu.\n",
          " in a computation whose sweeps write. Run with --backend cpu.\n"}) {
        if (err.ends_with(after)) {
            const std::size_t start = at + kBefore.size();
            return err.substr(start, err.size() - after.size() - start);
        }
    }
    return "";
}

// Whether the CUDA backend refuses a case for reason only where it doesn't run
// the serial mode: for what the case's sweeps write (backend::cuda::sweep_output).
// A regular grid's test points and dams of d'Angremond and Van der Meer run
// in the split sweep, a mesh's in the serial mode only.
bool sweep_output(std::string_view reason) {
    return reason.starts_with("TEST level ") || reason == "TRACE" ||
           reason == "the ERRPTS file of TEST" ||
           reason == "the output of SIGIMPL's solver (OUTP above 0)" || reason == "test points" ||
           reason == "the transmission of d'Angremond and Van der Meer";
}

class Conformance : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        std::string name = GetParam();
        std::replace(name.begin(), name.end(), '/', '_');
        root_ = fs::current_path() /
                (image() == backend::cuda::DeviceImage::kFastest
                     ? "conformance_test"
                     : std::string("conformance_test_") + std::getenv(kImageVariable)) /
                name;
        fs::remove_all(root_);
        fs::create_directories(root_);
    }
    // A failing case's directories stay for inspection. conformance_test/
    // stays too: tests in other processes may be creating their directories
    // in it.
    void TearDown() override {
        if (!HasFailure()) {
            fs::remove_all(root_);
        }
    }

    // A fresh copy of the case in a directory named for the backend, with the
    // files it reads from another case's run.
    fs::path stage(const std::string& name, const std::string& label) {
        const fs::path dir = root_ / label;
        fs::copy(fs::path(BARRACUDA_CORPUS_DIR) / name, dir, fs::copy_options::recursive);
        if (name == "synthetic/inner") {
            // The nested grid's boundary comes from the outer run's NESTOUT
            // file, from the CPU.
            const fs::path outer = root_ / (label + "-outer");
            fs::copy(fs::path(BARRACUDA_CORPUS_DIR) / "synthetic/outer", outer,
                     fs::copy_options::recursive);
            EXPECT_EQ(run_program(Backend::kCpu, outer), "");
            fs::copy_file(outer / "inner.nst", dir / "inner.nst");
        }
        return dir;
    }

private:
    fs::path root_;
};

TEST_P(Conformance, CudaRunsLikeTheCpu) {
    const std::optional<std::string> reason = refusal(GetParam());
    // The serial mode takes about 4 ms a point for each sweep, so it runs the
    // transects, the cases whose sweeps write, which only it runs, and the
    // split sweep's, whose test points write.
    const bool serial = image() == backend::cuda::DeviceImage::kSerial;
    if (serial && !GetParam().starts_with("synthetic/transect") &&
        !GetParam().starts_with("outputs/split-") && !(reason && sweep_output(*reason))) {
        GTEST_SKIP() << "the serial mode runs the transects and the cases whose sweeps write";
    }
    const fs::path cpu = stage(GetParam(), "cpu");
    const std::string cpu_ended = run_program(Backend::kCpu, cpu);
    if (const std::string routine = unported_routine(bytes(cpu / "err.txt")); !routine.empty()) {
        GTEST_SKIP() << "the port reaches " << routine << ", which is not ported yet";
    }
    EXPECT_EQ(cpu_ended, "");
    const fs::path cuda = stage(GetParam(), "cuda");
    EXPECT_EQ(run_program(Backend::kCuda, cuda), "");
    if (const std::string option = image_refusal(cuda); !option.empty()) {
        GTEST_SKIP() << "the diagnostic image doesn't run " << option << " yet";
    }
    if (reason && !(serial && sweep_output(*reason))) {
        const std::string err = bytes(cuda / "err.txt");
        EXPECT_TRUE(err.ends_with("the CUDA backend cannot run this computation: " + *reason +
                                  ". Run with --backend cpu.\n"))
            << "cuda-refuses expects the CUDA backend to refuse the case for " << *reason
            << ", but its run's standard error is:\n"
            << err << "If the CUDA backend runs the case now, delete cuda-refuses.";
        EXPECT_EQ(bytes(cuda / "status.txt"), "99");
        return;
    }
    const std::map<std::string, std::string> cpu_files = files(cpu);
    const auto same_as_cpu = [&](const fs::path& run) {
        EXPECT_EQ(bytes(run / "err.txt"), bytes(cpu / "err.txt"));
        EXPECT_EQ(bytes(run / "status.txt"), bytes(cpu / "status.txt"));
        const std::map<std::string, std::string> cuda_files = files(run);
        for (const auto& [name, text] : cpu_files) {
            const auto other = cuda_files.find(name);
            if (other == cuda_files.end()) {
                ADD_FAILURE() << name << ": only the CPU run wrote it";
            } else {
                EXPECT_EQ(first_difference(text, other->second), "") << name;
            }
        }
        for (const auto& [name, text] : cuda_files) {
            if (!cpu_files.contains(name)) {
                ADD_FAILURE() << name << ": only the CUDA run wrote it";
            }
        }
    };
    same_as_cpu(cuda);
    if (GetParam().starts_with("unstructured/")) {
        if (const std::string launches = bytes(cuda.string() + ".launches"); launches != "none") {
            EXPECT_GT(std::stoll(launches), 0)
                << "the CUDA run ran no level of the sweeps on the device";
        }
        // In the serial mode, the case's sweeps write, which the other
        // backend's sweeps would write again.
        if (!serial) {
            const fs::path again = stage(GetParam(), "interleaved");
            EXPECT_EQ(run_program(Backend::kInterleaved, again), "");
            same_as_cpu(again);
        }
    }
}

// QC scattering on a 5 by 4 grid of 50 m cells with a shoal: by depth (SCAT 1)
// without a current, whose UXFT and UYFT stay SWCOMP's zeros, or with one,
// where SWQCSCAT's sums take terms of both SIGFT and the current; or by
// current (SCAT 2), whose SIGFT and CGFT stay zeros. Diagonals of up to 4
// points run at once. Or GEN4 with SCAT -1 and no breaking, with which SWOMPU
// still calls QCSOURCE, which then clears the point's matrix and holds only
// its W, DWDX and DWDY.
std::string qc_deck(int iqcm, bool current) {
    return std::string(
               "PROJECT 'BCU' 'QCGP'\n"
               "SET LEVEL 0.0\n"
               "MODE STATIONARY TWODIMENSIONAL\n"
               "COORDINATES CARTESIAN\n"
               "CGRID REGULAR 0. 0. 0. 250.0 200.0 5 4 SECTOR -45. 45. 18 0.06 0.25 16\n"
               "INPGRID BOTTOM REGULAR 0. 0. 0. 5 4 50.0 50.0\n"
               "READINP BOTTOM 1.0 'qc.bot' 3 0 FREE\n") +
           (current ? "INPGRID CURRENT REGULAR 0. 0. 0. 5 4 50.0 50.0\n"
                      "READINP CURRENT 1.0 'qc.cur' 3 0 FREE\n"
                    : "") +
           "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
           "BOUNDSPEC SIDE WEST CONSTANT PAR 1.0 10.0 0.0 10.0\n" +
           (iqcm < 0 ? "GEN4\n" : "") +
           "OFF QUAD\n"
           "OFF WCAP\n"
           "OFF BREAK\n" +
           (iqcm == 2  ? "SCAT 2 GRID K -0.3 -0.3 0.6 0.6 24 24 TRUNC 3.\n"
            : iqcm < 0 ? "SCAT -1 GRID K -0.25 -0.25 0.5 0.5 24 24 TRUNC 3.\n"
                       : "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 24 24 TRUNC 3.\n") +
           "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 3\n"
           "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 HSIGN TM01 DIR\n"
           "COMPUTE\n"
           "STOP\n";
}

// The decks' bottom, a shoal of 6 to 12 m, and current, along x and across.
void write_qc_inputs(const fs::path& dir) {
    std::ofstream bottom(dir / "qc.bot");
    std::ofstream current(dir / "qc.cur");
    for (int iy = 0; iy <= 4; ++iy) {
        for (int ix = 0; ix <= 5; ++ix) {
            const int r2 = ((ix - 3) * (ix - 3)) + ((iy - 2) * (iy - 2));
            bottom << (12.0 - (6.0 / (1.0 + r2))) << (ix < 5 ? " " : "\n");
        }
    }
    for (const int component : {0, 1}) {
        for (int iy = 0; iy <= 4; ++iy) {
            for (int ix = 0; ix <= 5; ++ix) {
                current << (component == 0 ? 0.1 * (iy - 2) : 0.05 * (ix - 2))
                        << (ix < 5 ? " " : "\n");
            }
        }
    }
}

TEST(ConformanceQc, ScattersAsTheCpu) {
    for (const auto& [iqcm, current] :
         {std::pair{1, false}, std::pair{1, true}, std::pair{2, true}, std::pair{-1, false}}) {
        const std::string deck = std::to_string(iqcm) + (current ? " with a current" : "");
        const fs::path root =
            fs::current_path() / "conformance_test" /
            ("qc_scattering_" + std::to_string(iqcm) + (current ? "_current" : ""));
        fs::remove_all(root);
        for (const char* label : {"cpu", "cuda"}) {
            fs::create_directories(root / label);
            std::ofstream(root / label / "INPUT") << qc_deck(iqcm, current);
            write_qc_inputs(root / label);
        }
        EXPECT_EQ(run_program(Backend::kCpu, root / "cpu"), "") << "SCAT " << deck;
        EXPECT_EQ(run_program(Backend::kCudaFirstSweepPointByPoint, root / "cuda"), "")
            << "SCAT " << deck;
        EXPECT_EQ(bytes(root / "cuda" / "status.txt"), "0") << "SCAT " << deck;
        const std::map<std::string, std::string> cpu_files = files(root / "cpu");
        const std::map<std::string, std::string> cuda_files = files(root / "cuda");
        EXPECT_EQ(cuda_files.size(), cpu_files.size()) << "SCAT " << deck;
        for (const auto& [name, text] : cpu_files) {
            const auto other = cuda_files.find(name);
            if (other == cuda_files.end()) {
                ADD_FAILURE() << name << ": only the CPU run wrote it, SCAT " << deck;
            } else {
                EXPECT_EQ(first_difference(text, other->second), "") << name << ", SCAT " << deck;
            }
        }
        if (!HasFailure()) {
            fs::remove_all(root);
        }
    }
}

// A device guard where SWAN is undefined, here SWBIDW's at its tables' last
// period, stops a sweep after its MSGERR, which the ring of the serial mode,
// of a mesh too, and of the split sweep's writers holds. The run's PRINT must
// be the CPU backend's up to the guard, then the guard's message, and the run
// must stop there: on a regular grid in the serial mode and in the split
// sweep, and on a mesh in the serial mode. The CPU backend keeps SWAN's read
// outside the tables, which ArrayView's assertions stop in a build without
// NDEBUG, so that only the CUDA run's end is checked there.
TEST(ConformanceGuardStop, WritesTheCpuBackendsPrintThenTheGuardsMessage) {
    struct Run {
        const char* label;
        const char* image;
        bool mesh;
    };
    for (const Run& run : {Run{"serial", "serial", false}, Run{"split", "", false},
                           Run{"mesh_serial", "serial", true}}) {
        SCOPED_TRACE(run.label);
        const fs::path root =
            fs::current_path() / "conformance_test" / (std::string("guard_stop_") + run.label);
        fs::remove_all(root);
        barracuda::test::stage_guard_stop(root / "cuda", run.mesh);
        EXPECT_EQ(run_program(Backend::kCuda, root / "cuda", run.image), "");
        EXPECT_EQ(bytes(root / "cuda" / "status.txt"), "99");
        EXPECT_NE(bytes(root / "cuda" / "err.txt").find("a sweep stopped on the device"),
                  std::string::npos);
        const std::string cuda = bytes(root / "cuda" / "PRINT");
        if (!cuda.ends_with(barracuda::test::kSwbidwStop)) {
            ADD_FAILURE() << "PRINT ends "
                          << cuda.substr(cuda.size() - std::min<std::size_t>(cuda.size(), 400));
        }
#ifdef NDEBUG
        barracuda::test::stage_guard_stop(root / "cpu", run.mesh);
        EXPECT_EQ(run_program(Backend::kCpu, root / "cpu", ""), "");
        EXPECT_EQ(bytes(root / "cpu" / "status.txt"), "0");
        const std::string upto = cuda.substr(
            0, cuda.size() - std::min(cuda.size(), barracuda::test::kSwbidwStop.size()));
        const std::string cpu = bytes(root / "cpu" / "PRINT");
        EXPECT_GT(cpu.size(), upto.size());
        EXPECT_EQ(first_difference(cpu.substr(0, upto.size()), upto), "");
#endif
        if (!HasFailure()) {
            fs::remove_all(root);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Corpus, Conformance, ::testing::ValuesIn(corpus_cases()),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             for (char& c : name) {
                                 c = c == '/' || c == '-' ? '_' : c;
                             }
                             return name;
                         });

}  // namespace
}  // namespace barracuda
