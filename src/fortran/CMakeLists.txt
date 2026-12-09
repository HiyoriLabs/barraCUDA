# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Fortran semantics for ported code: arrays, CHARACTER, intrinsics and I/O.
# The I/O runtime follows libgfortran's io/ sources, file by file.
add_library(barracuda_fortran STATIC
    command_line.cpp
    file_statements.cpp
    format.cpp
    format_buffer.cpp
    formatted_transfer.cpp
    io.cpp
    io_error.cpp
    io_stream.cpp
    list_read.cpp
    list_write.cpp
    read_edit.cpp
    stop.cpp
    transfer.cpp
    transfer_read.cpp
    transfer_unformatted.cpp
    unit.cpp
    write_edit.cpp
    write_float.cpp)
target_include_directories(barracuda_fortran PUBLIC "${PROJECT_SOURCE_DIR}/src")
# NINT rounds with the shim's lround.
target_link_libraries(barracuda_fortran PUBLIC barracuda_mathlib)
