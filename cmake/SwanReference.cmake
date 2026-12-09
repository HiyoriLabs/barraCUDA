# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The reference SWAN 41.51 build: the parity oracle that BarraCUDA's output
# must match bit for bit. The top-level CMakeLists.txt includes this file when
# BARRACUDA_SWAN_SOURCE_DIR names an extracted swan4151 source tree.
#
# - swan_ref: a static library with every SWAN program unit except PROGRAM
#   SWAN, so tests can call SWAN's routines directly.
# - swan-ref: the reference executable, SWAN's swan.exe.
# - swan_oracle: the oracle, the object of SWCOMP's file swancom1.f with hooks
#   that report each point, sweep and iteration (cmake/SwanOracle.cmake).
#
# Sources go through upstream's switch.pl with -unix, the switch set of SWAN's
# own Makefile for gfortran on Linux, and with -netcdf when BARRACUDA_NETCDF
# is on, as that Makefile adds it when NETCDFROOT is set. The flags are the
# stock gfortran flags plus the parity contract: no FMA contraction, no
# fast-math, local variables that start at zero, and one fixed optimisation
# level whatever the build type.
# Every math-library function SWAN calls comes from BarraCUDA's correctly
# rounded math shim (src/mathlib), not from libm.

enable_language(Fortran)
find_program(PERL_EXECUTABLE perl REQUIRED)

set(BARRACUDA_SWAN_OPT "-O2" CACHE STRING "Optimisation level of the reference SWAN build")

set(swan_src "${BARRACUDA_SWAN_SOURCE_DIR}")
set(swan_gen "${PROJECT_BINARY_DIR}/swan")
file(GLOB swan_ftn RELATIVE "${swan_src}" CONFIGURE_DEPENDS
    "${swan_src}/*.ftn" "${swan_src}/*.ftn90")

# The units SWAN's Makefile leaves out of a serial swan.exe without METIS or
# ADCIRC coupling, and without NetCDF unless BARRACUDA_NETCDF is on. swanhcat
# is a separate program.
set(swan_excluded SwanParallel couple2adcirc swanhcat)
set(swan_switches -unix)
if(BARRACUDA_NETCDF)
    list(APPEND swan_switches -netcdf)
else()
    list(APPEND swan_excluded agioncmd nctablemd swn_outnc)
endif()
string(JOIN " " swan_switches_text ${swan_switches})
set(swan_generated "${swan_gen}/swanprog.f")
set(swan_library_sources)
set(swan_free_form_sources)
foreach(file IN LISTS swan_ftn)
    string(REGEX REPLACE "\\.ftn(90)?$" "" stem "${file}")
    if(file MATCHES "90$")
        set(out "${swan_gen}/${stem}.f90")
        list(APPEND swan_free_form_sources "${out}")
    else()
        set(out "${swan_gen}/${stem}.f")
    endif()
    list(APPEND swan_generated "${out}")
    if(NOT stem IN_LIST swan_excluded)
        list(APPEND swan_library_sources "${out}")
    endif()
endforeach()

add_custom_command(
    OUTPUT ${swan_generated}
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${swan_gen}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${swan_gen}"
    COMMAND "${PERL_EXECUTABLE}" switch.pl ${swan_switches} -outdir "${swan_gen}" ${swan_ftn}
    COMMAND "${CMAKE_COMMAND}" "-DSWANMAIN=${swan_gen}/swanmain.f"
            "-DSWANPROG=${swan_gen}/swanprog.f"
            -P "${PROJECT_SOURCE_DIR}/cmake/SplitSwanProgram.cmake"
    WORKING_DIRECTORY "${swan_src}"
    DEPENDS "${PROJECT_SOURCE_DIR}/cmake/SplitSwanProgram.cmake"
    COMMENT "Generating the reference SWAN sources with switch.pl ${swan_switches_text}"
    VERBATIM)

# -finit-local-zero: SWAN reads some locals unset, such as SWOMPU's KTETA with breaking off.
set(swan_options
    ${BARRACUDA_SWAN_OPT} -ffp-contract=off -fno-fast-math -finit-local-zero
    -w -fno-second-underscore -fallow-argument-mismatch)
set_source_files_properties(${swan_free_form_sources} PROPERTIES
    COMPILE_OPTIONS -ffree-line-length-none)

# Fortran_PREPROCESS OFF compiles the generated sources as they are, as SWAN's
# Makefile does. Otherwise CMake's Ninja generator compiles their cpp output.
add_library(swan_ref STATIC ${swan_library_sources})
target_compile_options(swan_ref PRIVATE ${swan_options})
if(BARRACUDA_NETCDF)
    # The NetCDF Fortran library, whose netcdf module SWAN's NetCDF units use,
    # and the C library it calls.
    find_library(BARRACUDA_NETCDFF_LIBRARY netcdff REQUIRED)
    find_path(BARRACUDA_NETCDFF_MODULES netcdf.mod REQUIRED)
    # A compile option, not an include directory: CMake leaves out a directory
    # it takes for the compiler's own, such as /usr/include, but gfortran
    # looks for modules only where -I says.
    target_compile_options(swan_ref PRIVATE "-I${BARRACUDA_NETCDFF_MODULES}")
    target_link_libraries(swan_ref INTERFACE "${BARRACUDA_NETCDFF_LIBRARY}" netCDF::netcdf)
endif()
# The shim's C library names come after swan_ref on every link line that has
# it, ahead of the libm that the compiler adds last, so they serve SWAN's calls.
target_link_libraries(swan_ref INTERFACE barracuda_libm)
set_target_properties(swan_ref PROPERTIES
    Fortran_PREPROCESS OFF
    Fortran_MODULE_DIRECTORY "${PROJECT_BINARY_DIR}/swan-modules")

add_executable(swan-ref "${swan_gen}/swanprog.f")
target_compile_options(swan-ref PRIVATE ${swan_options})
set_target_properties(swan-ref PROPERTIES Fortran_PREPROCESS OFF)
target_link_libraries(swan-ref PRIVATE swan_ref)

# The oracle defines every symbol of swan_ref's swancom1.o, so an executable
# that links its object and swan_ref gets the oracle's SWCOMP and SWOMPU, and
# the reference's other routines.
set(swan_oracle_source "${swan_gen}/oracle/swancom1.f")
add_custom_command(
    OUTPUT "${swan_oracle_source}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${swan_gen}/swancom1.f" "-DOUT=${swan_oracle_source}"
            -P "${PROJECT_SOURCE_DIR}/cmake/SwanOracle.cmake"
    DEPENDS "${swan_gen}/swancom1.f" "${PROJECT_SOURCE_DIR}/cmake/SwanOracle.cmake"
    COMMENT "Adding the oracle's hooks to the reference's SWCOMP"
    VERBATIM)
add_library(swan_oracle OBJECT "${swan_oracle_source}")
target_compile_options(swan_oracle PRIVATE ${swan_options})
target_include_directories(swan_oracle PRIVATE "${PROJECT_BINARY_DIR}/swan-modules")
target_link_libraries(swan_oracle PRIVATE swan_ref)
set_target_properties(swan_oracle PROPERTIES
    Fortran_PREPROCESS OFF
    Fortran_MODULE_DIRECTORY "${PROJECT_BINARY_DIR}/swan-oracle-modules")
