#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <functional>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace barracuda::app {

// What this binary was built with.
struct Build {
    // The CUDA runtime version, such as "13.5", or none without the CUDA backend.
    std::optional<std::string> cuda_runtime;
};

// What bcuda runs on and what it runs.
struct Host {
    // The path of this executable, which -input reports as swanrun's
    // `type swan.exe` does.
    std::string executable;
    // The number of CUDA devices this process can use. Builds without the CUDA
    // backend leave it empty.
    std::function<int()> cuda_devices;
    // Runs SWAN in the working directory, as swan.exe does, and returns its
    // exit status: on CUDA device cuda_device, with its sweeps' points one at
    // a time if serial, or on one CPU core without one.
    std::function<int(std::optional<int> cuda_device, bool serial)> swan;
};

// Runs bcuda with its arguments, excluding the program name, and returns the
// exit status. With -input, SWAN runs in a child process, as swan.exe runs
// under swanrun.
int run(std::span<const std::string_view> args, const Build& build, const Host& host,
        std::ostream& out, std::ostream& err);

}  // namespace barracuda::app
