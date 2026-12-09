# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(barracuda_app STATIC cli.cpp system_clock.cpp)
target_include_directories(barracuda_app PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(barracuda_app PUBLIC "BARRACUDA_VERSION=\"${PROJECT_VERSION}\"")

add_executable(bcuda main.cpp)
target_link_libraries(bcuda PRIVATE barracuda_app barracuda_program barracuda_backend_cpu)
if(BARRACUDA_CUDA)
    target_compile_definitions(bcuda PRIVATE BARRACUDA_CUDA)
    target_link_libraries(bcuda PRIVATE barracuda_backend_cuda)
    # The kernels of the CUDA backend call the sweep's routines in the other
    # libraries: bcuda links their device code.
    set_target_properties(bcuda PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    target_link_libraries(bcuda PRIVATE barracuda_cuda_mesh_image)
    if(BARRACUDA_DIAGNOSTIC_IMAGE)
        target_link_libraries(bcuda PRIVATE barracuda_cuda_diagnostic_image
            barracuda_cuda_mesh_diagnostic_image)
    endif()
endif()
