# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# SWAN's module variables as plain structs.
add_library(barracuda_model INTERFACE)
target_link_libraries(barracuda_model INTERFACE barracuda_fortran)
