# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(differential_support PRIVATE io_probe.cpp)
target_sources(differential_objects PRIVATE
    intrinsics_test.cpp
    io_file_test.cpp
    io_read_test.cpp
    io_write_test.cpp
    stop_test.cpp
    swan_formats.cpp
    swan_formats_test.cpp)

if(TARGET differential_fortran)
    # The switched SWAN sources, whose formats swan_formats_test.cpp checks.
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/swan_formats_test.cpp"
        TARGET_DIRECTORY differential_objects
        PROPERTIES COMPILE_DEFINITIONS "BARRACUDA_SWAN_SOURCES=\"${swan_gen}\"")
    # The item list of every data transfer in io_probe.f90.in.
    set(io_list "&
                ((t(first(j):last(j)), k = 1, merge(1, 0, types(j) == kCharacter)), &
                 (ints(j), k = 1, merge(1, 0, types(j) == kInteger)), &
                 (reals(j), k = 1, merge(1, 0, types(j) == kReal)), &
                 (doubles(j), k = 1, merge(1, 0, types(j) == kDouble)), &
                 (flags(j), k = 1, merge(1, 0, types(j) == kLogical)), j = 1, n)")
    # One OPEN for each subset of the specifiers, the bits of io_probe_open's
    # mask, since an omitted specifier and its default value differ.
    set(open_specifiers file=fi status=st form=fm access=ac action=at position=ps recl=rl)
    set(open_handled "")
    set(open_unhandled "")
    foreach(mask RANGE 127)
        set(specifiers "")
        set(bit 1)
        foreach(specifier IN LISTS open_specifiers)
            math(EXPR present "${mask} & ${bit}")
            if(present)
                string(APPEND specifiers ", ${specifier}")
            endif()
            math(EXPR bit "${bit} * 2")
        endforeach()
        string(APPEND open_handled "            case (${mask})\n"
            "                open (unit${specifiers}, &\n"
            "                      iostat=iostat, iomsg=m)\n")
        string(APPEND open_unhandled "            case (${mask})\n"
            "                open (unit${specifiers})\n")
    endforeach()
    configure_file(io_probe.f90.in io_probe.f90 @ONLY)
    target_sources(differential_fortran PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/io_probe.f90"
        stop_probe.f90)
endif()
