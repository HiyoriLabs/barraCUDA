# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Adds the oracle's hooks to the reference's switched swancom1.f. SWCOMP then
# reports, to the BCUDA_ORACLE_ routines that a test links:
#
# - each point after SWOMPU updates it (BCUDA_ORACLE_POINT);
# - the action density and computed quantities at the end of each sweep
#   (BCUDA_ORACLE_SWEEP);
# - the same at the end of each iteration, after the accuracy check, with the
#   accuracy (BCUDA_ORACLE_ITERATION).
#
# These are the moments at which the port's SWCOMP reports to its Snapshots
# port (src/solver/snapshots.hpp). The hooks only read, so the oracle computes
# exactly as the reference does.
#
#     cmake -DIN=<switched swancom1.f> -DOUT=<oracle's swancom1.f> -P SwanOracle.cmake

file(READ "${IN}" text)

# Inserts the fixed-form lines statement before the line that starts with
# anchor, which must start exactly one line.
function(insert_before anchor statement)
    string(FIND "${text}" "\n${anchor}" first)
    string(FIND "${text}" "\n${anchor}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "SwanOracle: no single line of ${IN} starts with: ${anchor}")
    endif()
    string(SUBSTRING "${text}" 0 ${first} before)
    string(SUBSTRING "${text}" ${first} -1 after)
    set(text "${before}\n${statement}${after}" PARENT_SCOPE)
endfunction()

insert_before("!TIMG                CALL SWTSTO(104)"
    "                CALL BCUDA_ORACLE_POINT (ITER, SWPDIR, IX, IY,\n     &                                KGRPNT(IX,IY))")
insert_before(" 410    CONTINUE"
    "        CALL BCUDA_ORACLE_SWEEP (ITER, SWPDIR, AC2, COMPDA)")
insert_before("        IF (MODGAM .AND. ACCUR.GE.PNUMS(37)) MODGAM = .FALSE."
    "        CALL BCUDA_ORACLE_ITERATION (ITER, ACCUR, AC2, COMPDA)")

file(WRITE "${OUT}" "${text}")
