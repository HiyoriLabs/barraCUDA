#pragma once

// EXECUTE_COMMAND_LINE with WAIT=.TRUE., as libgfortran's
// intrinsics/execute_command_line.c runs it:
//
//     CALL EXECUTE_COMMAND_LINE ('mkdir '//TRIM(PATH), EXITSTAT=ESTAT,
//    &                           CMDSTAT=CSTAT, CMDMSG=CMSG)
//
//     fortran::execute_command_line(io, "mkdir " + std::string(path), estat, cstat,
//                                   cmsg.span());

#include <span>
#include <string_view>

#include "fortran/io.hpp"

namespace barracuda::fortran {

// Every unit's stream writes its buffer to its file, then system() runs the
// command up to its first NUL and without trailing blanks. cmdstat becomes 1
// when system() fails, 3 when the shell cannot run the command (exit status
// 126 or 127), and 0 otherwise. Unless system() failed, exitstat becomes the
// shell's exit status, or system()'s result when the shell did not exit.
// cmdmsg receives the message, padded with blanks, only when cmdstat is
// positive.
void execute_command_line(Io& io, std::string_view command, int& exitstat, int& cmdstat,
                          std::span<char> cmdmsg);

}  // namespace barracuda::fortran
