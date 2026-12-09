# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Moves PROGRAM SWAN, the first program unit of the generated swanmain.f, into
# its own file, so the rest of swanmain.f can go into a library without a
# main() of its own. The unit ends at its first END line.
#
#   cmake -DSWANMAIN=<swanmain.f> -DSWANPROG=<swanprog.f> -P SplitSwanProgram.cmake

file(READ "${SWANMAIN}" content)
string(FIND "${content}" "\n      END\n" end)
math(EXPR split "${end} + 11")
string(SUBSTRING "${content}" 0 ${split} program)
string(SUBSTRING "${content}" ${split} -1 rest)
file(WRITE "${SWANPROG}" "${program}")
file(WRITE "${SWANMAIN}" "${rest}")
