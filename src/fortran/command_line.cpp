#include "fortran/command_line.hpp"

#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>

namespace barracuda::fortran {
namespace {

// libgfortran's EXEC_* values for CMDSTAT, and its cmdmsg_values.
constexpr int kSystemFailed = 1;
constexpr int kInvalidCommand = 3;
constexpr std::array<std::string_view, 4> kMessages = {
    "",
    "Termination status of the command-language interpreter cannot be obtained",
    "Execution of child process impossible",
    "Invalid command line",
};

// The shell's exit status when it cannot run the command.
constexpr int kNotExecutable = 126;
constexpr int kNotFound = 127;

}  // namespace

void execute_command_line(Io& io, std::string_view command, int& exitstat, int& cmdstat,
                          std::span<char> cmdmsg) {
    // fc_strdup: without trailing blanks, then up to the first NUL.
    std::size_t length = command.size();
    while (length > 0 && command[length - 1] == ' ') {
        --length;
    }
    command = command.substr(0, length);
    command = command.substr(0, std::min(command.find('\0'), command.size()));
    const std::string cmd(command);

    io.flush_all();

    // NOLINTNEXTLINE(cert-env33-c,concurrency-mt-unsafe): the intrinsic's semantics
    const int res = std::system(cmd.c_str());
    if (res == -1) {
        cmdstat = kSystemFailed;
    } else if (res == kNotFound || res == kNotExecutable ||
               (WIFEXITED(res) && WEXITSTATUS(res) == kNotFound) ||
               (WIFEXITED(res) && WEXITSTATUS(res) == kNotExecutable)) {
        cmdstat = kInvalidCommand;
    } else {
        cmdstat = 0;
    }
    if (res != -1) {
        exitstat = WIFEXITED(res) ? WEXITSTATUS(res) : res;
    }

    // fstrcpy: the message, padded with blanks or cut to cmdmsg's length.
    if (cmdstat > 0) {
        const std::string_view message = kMessages.at(static_cast<std::size_t>(cmdstat));
        const std::size_t n = std::min(message.size(), cmdmsg.size());
        std::copy_n(message.begin(), n, cmdmsg.begin());
        std::fill(cmdmsg.begin() + static_cast<std::ptrdiff_t>(n), cmdmsg.end(), ' ');
    }
}

}  // namespace barracuda::fortran
