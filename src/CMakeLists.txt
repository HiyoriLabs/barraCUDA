# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

barracuda_strict_warnings()

# Device code links only into the executables that launch kernels. Otherwise
# CMake gives every static library whose dependencies hold device code a
# device link of its own, before its dependencies exist where they form a
# cycle (command, boundary and input).
set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS OFF)

add_subdirectory(fortran)
add_subdirectory(mathlib)
add_subdirectory(model)
add_subdirectory(command)
add_subdirectory(kinematics)
add_subdirectory(numerics)
add_subdirectory(physics)
add_subdirectory(service)
add_subdirectory(solver)
add_subdirectory(backend/cpu)
add_subdirectory(grid)
add_subdirectory(output)
add_subdirectory(input)
add_subdirectory(boundary)
add_subdirectory(program)

if(BARRACUDA_CUDA)
    add_subdirectory(backend/cuda)
endif()
add_subdirectory(app)
