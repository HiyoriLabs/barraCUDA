# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The CPU backend: SWCOMP's sweeps in SWAN's own order, on one core.
add_library(barracuda_backend_cpu STATIC cpu_backend.cpp)
target_link_libraries(barracuda_backend_cpu PUBLIC barracuda_solver)
