# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the input fields.
target_sources(differential_objects PRIVATE
    flfile_test.cpp
    inar2d_test.cpp
    sinpgr_test.cpp
    sredep_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_input)
