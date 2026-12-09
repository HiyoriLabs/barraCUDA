// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/cli.hpp"
#include "app/system_clock.hpp"
#include "backend/cpu/cpu_backend.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "program/program.hpp"
#ifdef BARRACUDA_CUDA
#include "backend/cuda/cuda_backend.hpp"
#include "backend/cuda/runtime.hpp"
#endif

namespace {

// The path of this executable, or the name it was run by if Linux cannot say.
std::string executable(const char* name) {
    std::error_code error;
    const std::filesystem::path path = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::string(name) : path.string();
}

// swan.exe: SWAN from fresh state, on the system's clock, computing on CUDA
// device cuda_device, in the serial mode if serial, or on the CPU without one.
int swan(std::optional<int> cuda_device, [[maybe_unused]] bool serial) {
    const auto modules = std::make_unique<barracuda::model::Modules>();
    barracuda::fortran::Io io;
    const barracuda::app::SystemClock clock;
    if (!cuda_device) {
        barracuda::backend::cpu::CpuBackend backend;
        return barracuda::swan::program(*modules, io, clock, {.backend = &backend});
    }
#ifdef BARRACUDA_CUDA
    // The CUDA backend stops a run that it cannot compute, such as one with an
    // option whose code only the CPU runs.
    try {
        using barracuda::backend::cuda::DeviceImage;
        barracuda::backend::cuda::CudaBackend backend(
            *cuda_device, serial ? DeviceImage::kSerial : DeviceImage::kFastest);
        return barracuda::swan::program(*modules, io, clock, {.backend = &backend});
    } catch (const std::runtime_error& error) {
        io.flush_all();
        std::cerr << "bcuda: " << error.what() << '\n';
        return 1;
    }
#else
    return 1;
#endif
}

#ifdef BARRACUDA_CUDA
// The CUDA devices this process can use, counted in a child process: a child
// that a process forks after CUDA starts there cannot use CUDA, and bcuda
// runs SWAN in a child under -input.
int cuda_devices() {
    int fds[2];
    if (::pipe(fds) != 0) {
        return 0;
    }
    const pid_t child = ::fork();
    if (child == 0) {
        ::close(fds[0]);
        const int found = barracuda::backend::cuda::device_count();
        const bool written = ::write(fds[1], &found, sizeof found) == sizeof found;
        ::_exit(written ? 0 : 1);
    }
    ::close(fds[1]);
    int found = 0;
    if (child < 0 || ::read(fds[0], &found, sizeof found) != sizeof found) {
        found = 0;
    }
    ::close(fds[0]);
    if (child > 0) {
        while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
        }
    }
    return found;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string_view> args(argv + (argc > 0 ? 1 : 0), argv + argc);
    const barracuda::app::Build build{
#ifdef BARRACUDA_CUDA
        .cuda_runtime = barracuda::backend::cuda::runtime_version(),
#endif
    };
    const barracuda::app::Host host{
        .executable = executable(argc > 0 ? argv[0] : "bcuda"),
#ifdef BARRACUDA_CUDA
        .cuda_devices = cuda_devices,
#else
        .cuda_devices = {},
#endif
        .swan = swan,
    };
    return barracuda::app::run(args, build, host, std::cout, std::cerr);
}
