// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// bcuda's command line. Without -input, bcuda runs SWAN as swan.exe does.
// With -input, it runs SWAN as SWAN 41.51's swanrun script does, and the code
// from swanrun() down is a port of that script without its OpenMP and MPI
// branches.

#include "app/cli.hpp"

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ostream>
#include <string>
#include <system_error>

namespace barracuda::app {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kHelp = R"(Usage: bcuda [--backend cuda|cuda-serial|cpu] [--device id]
       bcuda -input file [--backend cuda|cuda-serial|cpu] [--device id]
       bcuda --version | --help

BarraCUDA is a CUDA port of SWAN 41.51 with bitwise parity.

Without -input, bcuda runs like swan.exe: SWAN reads the command file INPUT in
the working directory and writes its output files there.

With -input, bcuda runs like SWAN's swanrun script: it copies file.swn to
INPUT, runs SWAN, renames PRINT, Errfile and ERRPTS to file.prt, file.erf and
file.erp, prints norm_end and removes INPUT. The .swn suffix is optional. Like
swanrun, it then exits with the status of its last step, removing INPUT, and
not with SWAN's: look in file.prt, file.erf and norm_end for SWAN's outcome.

Options:
  -input file          run the command file file.swn
  --backend cuda|cuda-serial|cpu
                       run SWAN on a GPU (cuda, the default) or on one CPU
                       core (cpu). The GPU runs most options; with others,
                       SWAN stops at its computation and names them.
                       cuda-serial runs the GPU's sweeps one point at a
                       time, in SWAN's order, so that it also runs the
                       computations whose sweeps write: test points, TEST
                       from level 10, TRACE, ERRPTS and SIGIMPL's output.
                       It is exact, but far slower than cpu.
  --device id          the number of the CUDA device to run on
  --version            print the version and the CUDA runtime
  --help               print this help

bcuda has no -omp or -mpi: --backend takes their place.
)";

// swanrun's usage line, with bcuda's options.
constexpr std::string_view kUsage =
    " Usage: bcuda -input file [--backend cuda|cuda-serial|cpu] [--device id]";

enum class Backend : std::uint8_t { kCuda, kCudaSerial, kCpu };

struct Options {
    // Whether bcuda runs as swanrun rather than as swan.exe.
    bool swanrun = false;
    // swanrun's $input.
    std::string input;
    Backend backend = Backend::kCuda;
    std::optional<int> device;
};

// basename name suffix, as GNU coreutils prints it: the last component of
// name, without trailing slashes, and without suffix unless that is all of it.
std::string base_name(std::string_view name, std::string_view suffix) {
    if (name.empty()) {
        return {};
    }
    const std::size_t last = name.find_last_not_of('/');
    if (last == std::string_view::npos) {
        return "/";
    }
    name = name.substr(0, last + 1);
    // Without a slash, rfind gives npos, and npos + 1 is 0.
    name.remove_prefix(name.rfind('/') + 1);
    if (name.size() > suffix.size() && name.ends_with(suffix)) {
        name.remove_suffix(suffix.size());
    }
    return std::string(name);
}

// The device number in text, if text is one.
std::optional<int> device_number(std::string_view text) {
    const std::string digits(text);
    const char* const begin = digits.c_str();
    const char* const end = begin + digits.size();
    int device = -1;
    const auto [stop, error] = std::from_chars(begin, end, device);
    if (error != std::errc() || stop != end || device < 0) {
        return std::nullopt;
    }
    return device;
}

int parallel_rejected(std::string_view option, std::ostream& err) {
    err << "bcuda: " << option
        << " is not supported. bcuda runs SWAN on a GPU or on one CPU core: choose with "
           "--backend cuda|cpu.\n";
    return 1;
}

// Whether the backend can run here. It never falls back to another one.
bool backend_ready(const Options& options, const Build& build, const Host& host,
                   std::ostream& err) {
    if (options.backend == Backend::kCpu) {
        if (options.device) {
            err << "bcuda: --device chooses a CUDA device, so it needs --backend cuda.\n";
            return false;
        }
        return true;
    }
    if (!build.cuda_runtime) {
        err << "bcuda: this bcuda was built without the CUDA backend. Run with --backend cpu.\n";
        return false;
    }
    const int devices = host.cuda_devices();
    if (devices == 0) {
        err << "bcuda: no CUDA device was found. Run with --backend cpu.\n";
        return false;
    }
    if (options.device && *options.device >= devices) {
        err << "bcuda: there is no CUDA device " << *options.device << ". Found " << devices
            << ", numbered from 0.\n";
        return false;
    }
    return true;
}

// The CUDA device a run computes on, or none for the CPU.
std::optional<int> cuda_device(const Options& options) {
    if (options.backend == Backend::kCpu) {
        return std::nullopt;
    }
    return options.device.value_or(0);
}

std::string error_text(int error) {
    return std::generic_category().message(error);
}

// test -r path
bool test_r(const std::string& path) {
    return ::faccessat(AT_FDCWD, path.c_str(), R_OK, AT_EACCESS) == 0;
}

// test -f path
bool test_f(const std::string& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

// Where cp and mv put source for target: into target if it is a directory.
fs::path destination(const fs::path& source, const fs::path& target) {
    std::error_code error;
    return fs::is_directory(target, error) ? target / source.filename() : target;
}

// cp source target
void cp(const fs::path& source, const fs::path& target, std::ostream& err) {
    const fs::path to = destination(source, target);
    std::error_code error;
    fs::copy_file(source, to, fs::copy_options::overwrite_existing, error);
    if (error) {
        err << "bcuda: cannot copy '" << source.string() << "' to '" << to.string()
            << "': " << error.message() << '\n';
    }
}

// mv source target
void mv(const fs::path& source, const fs::path& target, std::ostream& err) {
    const fs::path to = destination(source, target);
    std::error_code error;
    fs::rename(source, to, error);
    if (error) {
        err << "bcuda: cannot move '" << source.string() << "' to '" << to.string()
            << "': " << error.message() << '\n';
    }
}

// cat path
void cat(const std::string& path, std::ostream& out, std::ostream& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        const int error = errno;
        err << "bcuda: " << path << ": " << error_text(error) << '\n';
        return;
    }
    out << std::string(std::istreambuf_iterator<char>(file), {});
}

// rm -f path, and its exit status
int rm_f(const std::string& path, std::ostream& err) {
    if (::unlink(path.c_str()) == 0 || errno == ENOENT) {
        return 0;
    }
    const int error = errno;
    err << "bcuda: cannot remove '" << path << "': " << error_text(error) << '\n';
    return 1;
}

// swan.exe, as a command of the script: SWAN runs in a child process, so bcuda
// carries on whatever happens to it. Like dash, bcuda reports a child that a
// signal killed, unless the signal was SIGINT or SIGPIPE.
void swan_exe(const Host& host, std::optional<int> device, bool serial, std::ostream& out,
              std::ostream& err) {
    out.flush();
    err.flush();
    (void)std::fflush(nullptr);
    const pid_t child = ::fork();
    if (child == 0) {
        int status = 0;
        try {
            status = host.swan(device, serial);
        } catch (...) {
            std::terminate();
        }
        std::exit(status);
    }
    if (child < 0) {
        const int error = errno;
        err << "bcuda: cannot run SWAN: " << error_text(error) << '\n';
        return;
    }
    int status = 0;
    while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) != SIGINT && WTERMSIG(status) != SIGPIPE) {
        err << ::strsignal(WTERMSIG(status)) << (WCOREDUMP(status) ? " (core dumped)" : "") << '\n';
    }
}

int swanrun(const Options& options, const Build& build, const Host& host, std::ostream& out,
            std::ostream& err) {
    const std::string& input = options.input;

    // if input file is not given, produce error
    if (input.empty()) {
        out << "\n***ERROR: no name SWAN input file given!\n\n" << kUsage << "\n\n";
        return 1;
    }

    // check whether the backend is available, where swanrun checks for MPI
    if (!backend_ready(options, build, host, err)) {
        return 1;
    }

    // run SWAN

    // type swan.exe
    out << "bcuda is " << host.executable << '\n';
    if (test_r(input + ".swn")) {
        cp(input + ".swn", "INPUT", err);
        swan_exe(host, cuda_device(options), options.backend == Backend::kCudaSerial, out, err);
        if (test_f("PRINT")) {
            mv("PRINT", input + ".prt", err);
        }
        if (test_r("Errfile")) {
            mv("Errfile", input + ".erf", err);
        }
        if (test_r("ERRPTS")) {
            mv("ERRPTS", input + ".erp", err);
        }
        if (test_f("norm_end")) {
            cat("norm_end", out, err);
        }
        return rm_f("INPUT", err);
    }
    out << "file " << input << ".swn does not exist\n";
    return 1;
}

}  // namespace

int run(std::span<const std::string_view> args, const Build& build, const Host& host,
        std::ostream& out, std::ostream& err) {
    if (args.size() == 1 && args[0] == "--version") {
        out << "bcuda " BARRACUDA_VERSION " (SWAN 41.51)\n"
            << "CUDA runtime: "
            << build.cuda_runtime.value_or("none (built without the CUDA backend)") << '\n';
        return 0;
    }
    if (args.size() == 1 && args[0] == "--help") {
        out << kHelp;
        return 0;
    }

    // read procedure parameters from run call, two at a time as swanrun does
    Options options;
    std::span<const std::string_view> rest = args;
    while (rest.size() >= 2) {
        const std::string_view key = rest[0];
        const std::string_view value = rest[1];
        if (key == "-input") {
            options.swanrun = true;
            options.input = base_name(value, ".swn");
        } else if (key == "-omp" || key == "-mpi") {
            return parallel_rejected(key, err);
        } else if (key == "--backend") {
            if (value == "cuda") {
                options.backend = Backend::kCuda;
            } else if (value == "cuda-serial") {
                options.backend = Backend::kCudaSerial;
            } else if (value == "cpu") {
                options.backend = Backend::kCpu;
            } else {
                err << "bcuda: unknown backend '" << value
                    << "'. Choose --backend cuda, cuda-serial or cpu.\n";
                return 1;
            }
        } else if (key == "--device") {
            options.device = device_number(value);
            if (!options.device) {
                err << "bcuda: --device needs a device number, such as 0, not '" << value << "'.\n";
                return 1;
            }
        } else {
            out << "unknown parameter: " << key << '\n' << kUsage << "\n\n";
            return 0;
        }
        rest = rest.subspan(2);
    }

    // swanrun ignores a last argument without a value, but runs as swanrun.
    if (!rest.empty()) {
        if (rest[0] == "-omp" || rest[0] == "-mpi") {
            return parallel_rejected(rest[0], err);
        }
        if (rest[0] == "--backend" || rest[0] == "--device") {
            err << "bcuda: " << rest[0] << " needs a value.\n";
            return 1;
        }
        options.swanrun = true;
    }

    if (options.swanrun) {
        return swanrun(options, build, host, out, err);
    }
    if (!backend_ready(options, build, host, err)) {
        return 1;
    }
    return host.swan(cuda_device(options), options.backend == Backend::kCudaSerial);
}

}  // namespace barracuda::app
