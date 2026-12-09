// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from m_fileio.f90.

#include "physics/m_fileio.hpp"

#include <array>
#include <string_view>

#include "fortran/character.hpp"

namespace barracuda::swan {

namespace {

constexpr int i_print = model::MFileio::i_print;
constexpr int i_out = model::MFileio::i_out;

std::string_view view(std::span<const char> text) {
    return {text.data(), text.size()};
}

}  // namespace

void z_fileio(model::Modules& m, fortran::Io& io, std::span<char> filename, std::string_view qual,
              int iufind, int& iunit, int& iostat) {
    const auto& par = m.m_parall;
    // -finit-local-zero starts the CHARACTER locals as NUL bytes; every path
    // that reads them sets them first.
    fortran::Character<7> cstat{};
    fortran::Character<11> cform{};
    int junit = 0;
    int iuerr = 0;

    // The statements up to label 9999, which each GOTO 9999 leaves.
    const auto body = [&] {
        iostat = 0;
        if (iufind == 1) {
            iunit = -1;
        }

        if (iufind != 0 && iufind != 1) {
            if constexpr (i_print > 0) {
                io.write(i_out, "*") << "Z_FILEIO: Incorrect value for IUFIND:" << iufind;
            }
            iostat = -5;
            return;
        }

        if (par.parll && iunit <= 0) {
            const int ilpos = fortran::index(view(filename), " ") - 1;
            // 33 format('-',i3.3)
            fortran::write_internal(filename.subspan(static_cast<std::size_t>(ilpos), 4),
                                    "('-',i3.3)")
                << par.inode;
        }

        if constexpr (i_print >= 1) {
            io.write(i_out, "*") << "Z_FILEIO/A:" << fortran::trim(view(filename)) << " " << qual
                                 << iunit << iostat;
        }

        if (fortran::index("ORSUD", qual.substr(0, 1)) == 0 ||
            fortran::index("FUB", qual.substr(1, 1)) == 0) {
            if constexpr (i_print > 0) {
                io.write(i_out, "*") << "Incorrect file qualifier";
            }
            iostat = -1;
            return;
        }
        if (qual[0] == 'O') {
            cstat = "old";
        }
        if (qual[0] == 'R') {
            cstat = "replace";
        }
        if (qual[0] == 'S') {
            cstat = "scratch";
        }
        if (qual[0] == 'U') {
            cstat = "unknown";
        }
        if (qual[0] == 'D') {
            cstat = "delete";
        }

        if (qual[1] == 'F') {
            cform = "formatted";
        }
        if (qual[1] == 'U') {
            cform = "unformatted";
        }
        // FORM='binary' is an extension that gfortran refuses at OPEN.
        if (qual[1] == 'B') {
            cform = "binary";
        }
        if (qual[1] == 'R') {
            cform = "unformatted";
        }

        const bool lexist = io.inquire_file(view(filename)).exist;
        if constexpr (i_print >= 2) {
            io.write(i_out, "*") << "Z_FILEIO  file exists?:" << fortran::trim(view(filename))
                                 << ":" << lexist;
        }

        // Delete the file if it exists and qual is D.
        if (lexist && qual[0] == 'D') {
            const bool lopen = io.inquire_file(view(filename)).opened;
            if (lopen) {
                junit = io.inquire_file(view(filename)).number;
            } else {
                if (iufind == 1) {
                    z_flunit(io, iunit, iuerr);
                }
                junit = iunit;
                if (junit > 0) {
                    iostat = io.open({.unit = junit,
                                      .file = view(filename),
                                      .form = cform.view(),
                                      .handles = fortran::kIostat});
                    if (iostat != 0) {
                        iostat = -4;
                        return;
                    }
                }
            }
            (void)io.close(junit, cstat.view());
            return;
        }

        if (lexist) {
            if constexpr (i_print >= 2) {
                io.write(i_out, "*") << "Z_FILEIO: File exists:" << fortran::trim(view(filename));
            }
            const bool lopen = io.inquire_file(view(filename)).opened;
            if (lopen) {
                if constexpr (i_print >= 2) {
                    io.write(i_out, "*")
                        << "Z_FILEIO: File is opened:" << fortran::trim(view(filename));
                }
                // The unit the file is connected to.
                junit = io.inquire_file(view(filename)).number;
                if constexpr (i_print >= 2) {
                    io.write(i_out, "*") << "Z_FILEIO: File is connected to unit:" << junit;
                }
                iunit = junit;
            } else {
                // The file exists but no unit is connected to it.
                if constexpr (i_print >= 2) {
                    io.write(i_out, "*") << "Z_FILEIO: File is not connected to a unit number";
                }
                if (iufind == 0) {
                    if constexpr (i_print >= 2) {
                        io.write(i_out, "*")
                            << "Z_FILEIO: Assign user defined unit number:" << iunit;
                    }
                } else if (iufind == 1) {
                    z_flunit(io, iunit, iuerr);
                    if constexpr (i_print >= 2) {
                        io.write(i_out, "*") << "Z_FILEIO: New unit number IUNIT:" << iunit;
                    }
                }
                junit = iunit;

                if (junit > 0) {
                    (void)io.open({.unit = junit,
                                   .file = view(filename),
                                   .status = cstat.view(),
                                   .form = cform.view()});
                } else {
                    iostat = -2;
                }
            }
            return;
        }

        // The file does not exist: create it on a free unit.
        if constexpr (i_print >= 2) {
            io.write(i_out, "*") << "Z_FILEIO: File does not exist !";
            io.write(i_out, "*") << "Z_FILEIO: Qual:" << qual.substr(0, 1);
        }

        if (fortran::index("SRU", qual.substr(0, 1)) > 0) {
            if (iufind == 1) {
                z_flunit(io, iunit, iuerr);
                if constexpr (i_print >= 1) {
                    io.write(i_out, "*") << "Z_FILEIO: New unit number IUNIT:" << iunit;
                }
            }
            junit = iunit;

            if (junit > 0) {
                iuerr = io.open({.unit = junit,
                                 .file = view(filename),
                                 .form = cform.view(),
                                 .handles = fortran::kIostat});
                // The path may be invalid.
                if (iuerr != 0) {
                    iunit = -1;
                    iostat = -6;
                }
            } else {
                iostat = -2;
            }
        } else if (qual[0] == 'O') {
            // The file should exist.
            if constexpr (i_print >= 2) {
                io.write(i_out, "*") << "Z_FILEIO: File cannot be opened because it does not exist";
            }
            iostat = -3;
        }
    };
    body();

    if constexpr (i_print >= 1) {
        io.write(i_out, "*") << "Z_FILEIO/Z:" << fortran::trim(view(filename)) << " " << qual
                             << iunit << iostat;
    }
}

void z_fclose(fortran::Io& io, int& iunit) {
    (void)io.close(iunit);
    iunit = -1;
}

void z_flunit(fortran::Io& io, int& iunit, int& ierr) {
    // The range of units to search, and those it skips.
    constexpr int lu_min = 60;
    constexpr int lu_max = 200;
    constexpr int lu_nr = 3;
    const std::array<int, lu_nr> lu_not{100, 101, 102};

    ierr = 0;

    if constexpr (i_print >= 2) {
        io.write(i_out, "*") << "Z_FLUNIT: forbidden     :" << lu_not[0] << lu_not[1] << lu_not[2];
        io.write(i_out, "*") << "Z_FLUNIT: lu_min lu_max :" << lu_min << lu_max;
    }

    if constexpr (lu_min >= lu_max) {
        ierr = 1;
        io.write(i_out, "*") << "Z_FLUNIT: Incorrect boundaries for LU_MIN & LU_MAX:" << lu_min
                             << lu_max;
    }

    int junit = lu_min;

    iunit = -1;

    while (iunit == -1) {
        // Whether a file is connected to the unit.
        const bool lopen = io.inquire_unit(junit).opened;

        // Whether the unit is one to skip.
        bool lnot = false;
        for (int i_not = 1; i_not <= lu_nr; ++i_not) {
            if (lu_not[static_cast<std::size_t>(i_not - 1)] == junit) {
                lnot = true;
                if constexpr (i_print >= 1) {
                    io.write(i_out, "*")
                        << "Z_FLUNIT: a forbidden unit number was encountered:" << junit;
                }
            }
        }

        if (lopen || lnot) {
            junit = junit + 1;
        } else {
            iunit = junit;
        }
        if (junit > lu_max) {
            break;
        }
    }

    if (iunit < 0) {
        io.write(i_out, "*") << "ERROR in Z_FLUNIT: No free unit number could be found";
    }
}

}  // namespace barracuda::swan
