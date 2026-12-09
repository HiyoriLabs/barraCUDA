# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(differential_objects PRIVATE kscip1_test.cpp kscip2_test.cpp ng_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_kinematics)
