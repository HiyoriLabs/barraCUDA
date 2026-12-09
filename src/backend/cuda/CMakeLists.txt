# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The CUDA backend: the runtime's version and devices, and SWCOMP's work at
# the grid points on a GPU. Its kernels call the sweep's routines and their
# math functions, whose device code the executables that link it
# device-link.
add_library(barracuda_backend_cuda STATIC
    cuda_backend.cu diagnostic_unsupported.cpp mdia.cpp ring.cu runtime.cu scratch.cu
    sweep_arrays.cu unsupported.cpp vertex_sweep.cu wave_cache.cu)
target_include_directories(barracuda_backend_cuda PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(barracuda_backend_cuda PUBLIC barracuda_solver barracuda_mathlib_device)
set_target_properties(barracuda_backend_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Device-links the objects of the OBJECT library objects, with the device code
# of the libraries after it, into the device image name: a fatbinary, which
# the backend loads with cudaLibraryLoadData and finds the kernels of by their
# names. After SHARE, an OBJECT library whose objects the link takes too, but
# those whose paths match the regular expression after EXCEPT. The link has
# the executables' device link options and link pool (CMakeLists.txt):
# CMAKE_JOB_POOL_LINK doesn't reach a custom command. The OBJECT library
# barracuda_cuda_<name>_image embeds the image as barracuda_<name>_image.
# Only the programs that run the image carry it (src/app, tests), so that the
# others' device links don't wait for it.
function(barracuda_device_image name objects)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "SHARE;EXCEPT" "")
    set(image "${CMAKE_CURRENT_BINARY_DIR}/${name}_image.fatbin")
    set(libraries "")
    foreach(library IN LISTS arg_UNPARSED_ARGUMENTS)
        list(APPEND libraries "$<TARGET_FILE:${library}>")
    endforeach()
    set(shared "")
    if(arg_SHARE)
        set(shared "$<FILTER:$<TARGET_OBJECTS:${arg_SHARE}>,EXCLUDE,${arg_EXCEPT}>")
    endif()
    add_custom_command(
        OUTPUT "${image}"
        COMMAND "${CMAKE_CUDA_COMPILER}" -dlink -dlto ${device_link_code}
            -Xnvlink=-Xnvvm=-fma=0 -fatbin $<TARGET_OBJECTS:${objects}> ${shared} ${libraries}
            -o "${image}"
        DEPENDS ${objects} ${arg_SHARE} ${arg_UNPARSED_ARGUMENTS} $<TARGET_OBJECTS:${objects}>
            ${shared}
        COMMENT "Linking the CUDA backend's ${name} device image"
        JOB_POOL link
        COMMAND_EXPAND_LISTS
        VERBATIM)
    set(symbol "barracuda_${name}_image")
    configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/device_image.S.in" "${name}_image.S" @ONLY)
    set(embedded "${CMAKE_CURRENT_BINARY_DIR}/${name}_image.S")
    set_source_files_properties("${embedded}" PROPERTIES OBJECT_DEPENDS "${image}")
    add_library(barracuda_cuda_${name}_image OBJECT "${embedded}")
endfunction()

# The mesh image (vertex_sweep.hpp): the kernels of an unstructured grid's
# sweeps, and the image's own scratch and module arrays, device-linked with
# the device code of the sweep's libraries, the objects that the programs'
# device link takes too. A kernel that shares sweep_diagonal's routines goes
# into an image of its own (docs/DEVELOPING.md): in the programs' device
# link, it would change what the optimiser inlines into sweep_diagonal.
add_library(barracuda_cuda_mesh_objects OBJECT scratch.cu sweep_arrays.cu vertex_kernels.cu)
target_include_directories(barracuda_cuda_mesh_objects PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(barracuda_cuda_mesh_objects PRIVATE BARRACUDA_MESH_IMAGE)
set_target_properties(barracuda_cuda_mesh_objects PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_FATBIN_COMPILATION ON)
barracuda_device_image(mesh barracuda_cuda_mesh_objects
    barracuda_solver barracuda_numerics barracuda_physics barracuda_kinematics barracuda_grid
    barracuda_service barracuda_mathlib_device)

if(BARRACUDA_DIAGNOSTIC_IMAGE)
    # The diagnostic image (cuda_backend.hpp): every source of the sweep's
    # libraries that compiles for the device, or that only this image runs
    # there, as its own directory marks it, and the backend's kernels,
    # scratch, module arrays and its serial mode's ring, compiled again for
    # the device alone with BARRACUDA_DEVICE_DIAGNOSTICS, then device-linked
    # on their own with the device's math functions into a fatbinary. It
    # alone runs the sweep's heavy routines (model/sweep.hpp).
    set(diagnostic_sources cuda_backend.cu ring.cu scratch.cu sweep_arrays.cu)
    foreach(library IN ITEMS barracuda_grid barracuda_kinematics barracuda_numerics
                             barracuda_physics barracuda_service barracuda_solver)
        get_target_property(directory ${library} SOURCE_DIR)
        get_target_property(sources ${library} SOURCES)
        foreach(source IN LISTS sources)
            cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${directory}")
            get_source_file_property(language "${source}" DIRECTORY "${directory}" LANGUAGE)
            get_source_file_property(diagnostic "${source}" DIRECTORY "${directory}"
                BARRACUDA_DIAGNOSTIC_DEVICE)
            if(language STREQUAL "CUDA" OR diagnostic)
                list(APPEND diagnostic_sources "${source}")
            endif()
        endforeach()
    endforeach()
    set_source_files_properties(${diagnostic_sources} PROPERTIES LANGUAGE CUDA)
    add_library(barracuda_cuda_diagnostic_objects OBJECT ${diagnostic_sources})
    target_include_directories(barracuda_cuda_diagnostic_objects PRIVATE
        "${PROJECT_SOURCE_DIR}/src")
    target_compile_definitions(barracuda_cuda_diagnostic_objects PRIVATE
        BARRACUDA_DEVICE_DIAGNOSTICS)
    set_target_properties(barracuda_cuda_diagnostic_objects PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_FATBIN_COMPILATION ON)
    barracuda_device_image(diagnostic barracuda_cuda_diagnostic_objects
        barracuda_mathlib_device)

    # The mesh diagnostic image (vertex_sweep.hpp): the mesh image's kernels,
    # compiled with BARRACUDA_DEVICE_DIAGNOSTICS, device-linked with the
    # diagnostic image's objects but its kernels' (cuda_backend.cu): the
    # libraries', and the image's own scratch, module arrays and ring, which
    # the image never attaches, so that a record stops the device.
    add_library(barracuda_cuda_mesh_diagnostic_objects OBJECT vertex_kernels.cu)
    target_include_directories(barracuda_cuda_mesh_diagnostic_objects PRIVATE
        "${PROJECT_SOURCE_DIR}/src")
    target_compile_definitions(barracuda_cuda_mesh_diagnostic_objects PRIVATE
        BARRACUDA_DEVICE_DIAGNOSTICS)
    set_target_properties(barracuda_cuda_mesh_diagnostic_objects PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_FATBIN_COMPILATION ON)
    barracuda_device_image(mesh_diagnostic barracuda_cuda_mesh_diagnostic_objects
        barracuda_mathlib_device
        SHARE barracuda_cuda_diagnostic_objects EXCEPT "/cuda_backend[.]")
endif()
