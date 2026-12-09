// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "input/inar2d.hpp"

#include <string>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {
namespace {

// The unit's name, as INQUIRE (UNIT=unit, NAME=FILENM) after
// FILENM='UNKNOWN_FILE' leaves it.
void inquire_name(model::Modules& m, const fortran::Io& io, int unit) {
    m.ocpcomm2.filenm = "UNKNOWN_FILE";
    const fortran::Inquiry inquiry = io.inquire_unit(unit);
    if (inquiry.named) {
        m.ocpcomm2.filenm = inquiry.name;
    }
}

}  // namespace

void inar2d(model::Modules& m, fortran::Io& io, float* arr_, int mxa, int mya, int ndsl, int& ndsd,
            int idfm, std::string_view rform, int& idla, float vfac, int nhed, int nhedf) {
    static int ient = 0;
    strace(m, io, ient, "INAR2D");
    if (ndsd < 0) {
        return;
    }
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    auto& filenm = m.ocpcomm2.filenm;
    const fortran::ArrayView<float, 2> arr(arr_, {mxa, mya});
    fortran::Character<80> hedlin;

    int numfil = 0;
    if (c4.itest >= 100) {
        io.write(c4.printf, "(' * TEST INAR2D *', 4I4, 1X, A16, I3, 1X, E12.4, I3)")
            << mxa << mya << ndsd << idfm << rform << idla << vfac << nhed;
    }

    // From label 11: the heading lines and the array. Returns the IOSTAT of
    // the READ that ended early: negative at the end of the file (label
    // 910), positive after a read error (label 920), and 0 otherwise.
    const auto read_file = [&]() -> int {
        if (nhed > 0) {
            if (idfm < 0) {
                if (c4.itest >= 30) {
                    io.write(c4.printf, "(I3,A)") << nhed << " Heading lines";
                }
                for (int ih = 1; ih <= nhed; ++ih) {
                    if (io.read_unformatted(ndsd, {.end = true}).finish() < 0) {
                        return fortran::kIostatEnd;
                    }
                }
            } else {
                for (int ih = 1; ih <= nhed; ++ih) {
                    fortran::Transfer read = io.read(ndsd, "(A80)", {.end = true});
                    read >> hedlin;
                    if (read.finish() < 0) {
                        return fortran::kIostatEnd;
                    }
                    if (ih == 1) {
                        io.write(c4.printf, "(A)") << " **  Heading lines  **";
                    }
                    io.write(c4.printf, "(A4,A80)") << " -> " << hedlin;
                }
            }
        }

        // Divide the existing values by vfac, so that the points the file
        // leaves out keep their values.
        for (int iy = 1; iy <= mya; ++iy) {
            for (int ix = 1; ix <= mxa; ++ix) {
                arr(ix, iy) = arr(ix, iy) / vfac;
            }
        }

        // The three formats read the same layouts: free format, fixed
        // format and unformatted.
        const auto start = [&]() {
            if (idfm == 0) {
                return io.read(ndsd, "*", fortran::kIostat);
            }
            if (idfm > 0) {
                return io.read(ndsd, rform, fortran::kIostat);
            }
            return io.read_unformatted(ndsd, fortran::kIostat);
        };
        switch (idla) {
            case 1:
                for (int iy = mya; iy >= 1; --iy) {
                    fortran::Transfer read = start();
                    for (int ix = 1; ix <= mxa; ++ix) {
                        read >> arr(ix, iy);
                    }
                    if (const int ierr = read.finish(); ierr != 0) {
                        return ierr;
                    }
                }
                break;
            case 2: {
                fortran::Transfer read = start();
                for (int iy = mya; iy >= 1; --iy) {
                    for (int ix = 1; ix <= mxa; ++ix) {
                        read >> arr(ix, iy);
                    }
                }
                return read.finish();
            }
            case 3:
                for (int iy = 1; iy <= mya; ++iy) {
                    fortran::Transfer read = start();
                    for (int ix = 1; ix <= mxa; ++ix) {
                        read >> arr(ix, iy);
                    }
                    if (const int ierr = read.finish(); ierr != 0) {
                        return ierr;
                    }
                }
                break;
            case 4: {
                fortran::Transfer read = start();
                for (int iy = 1; iy <= mya; ++iy) {
                    for (int ix = 1; ix <= mxa; ++ix) {
                        read >> arr(ix, iy);
                    }
                }
                return read.finish();
            }
            case 5:
                for (int ix = 1; ix <= mxa; ++ix) {
                    fortran::Transfer read = start();
                    for (int iy = 1; iy <= mya; ++iy) {
                        read >> arr(ix, iy);
                    }
                    if (const int ierr = read.finish(); ierr != 0) {
                        return ierr;
                    }
                }
                break;
            case 6: {
                fortran::Transfer read = start();
                for (int ix = 1; ix <= mxa; ++ix) {
                    for (int iy = 1; iy <= mya; ++iy) {
                        read >> arr(ix, iy);
                    }
                }
                return read.finish();
            }
            default:
                break;
        }
        return 0;
    };

    int ierr = 0;
    for (;;) {
        ierr = read_file();
        if (ierr >= 0) {
            break;
        }
        // Label 910: the end of the data file. In a series, it is closed
        // and the next one opened.
        io.close(ndsd);
        numfil = numfil + 1;
        if (numfil >= 2 || ndsl <= 0) {
            break;
        }
        {
            fortran::Transfer read = io.read(ndsl, "(A)", {.end = true});
            read >> filenm;
            if (read.finish() < 0) {
                // Label 930: no more files in the series.
                inquire_name(m, io, ndsl);
                msgerr(m, io, 2, "Series of input files ended in " + std::string(filenm.trimmed()));
                return;
            }
        }
        int ioerr = 0;
        if (idfm != -1) {
            for_(m, io, ndsd, filenm, "OF", ioerr);
        } else {
            for_(m, io, ndsd, filenm, "OU", ioerr);
        }
        if (stpnow(m, io)) {
            return;
        }
        // The heading lines at the start of the file.
        if (nhedf > 0) {
            if (idfm < 0) {
                if (c4.itest >= 30) {
                    io.write(c4.printf, "(I3,A,A)")
                        << nhedf << " Heading lines at begin of file " << filenm.trimmed();
                }
                for (int ih = 1; ih <= nhedf; ++ih) {
                    io.read_unformatted(ndsd).finish();
                }
            } else {
                io.write(c4.printf, "(A,A,A)")
                    << " **  Heading lines file " << filenm.trimmed() << " **";
                for (int ih = 1; ih <= nhedf; ++ih) {
                    {
                        fortran::Transfer read = io.read(ndsd, "(A80)");
                        read >> hedlin;
                    }
                    io.write(c4.printf, "(A4,A80)") << " -> " << hedlin;
                }
            }
        }
    }

    if (ierr < 0) {
        // Label 911: the data ended. INQUIRE finds the unit closed, so
        // FILENM stays UNKNOWN_FILE.
        inquire_name(m, io, ndsd);
        msgerr(m, io, 2, "Unexpected end of file while reading " + std::string(filenm.trimmed()));
        ndsd = 0;
        idla = -1;
    } else if (ierr > 0) {
        // Label 920: a read error.
        inquire_name(m, io, ndsd);
        msgerr(m, io, 2, "Error while reading file " + std::string(filenm.trimmed()));
        io.write(c4.printf, "(' i/o status ', I6)") << ierr;
        idla = -2;
    }

    // Label 900: multiply all values by vfac.
    for (int iy = 1; iy <= mya; ++iy) {
        for (int ix = 1; ix <= mxa; ++ix) {
            arr(ix, iy) = arr(ix, iy) * vfac;
        }
    }

    if (c4.itest >= 100 || idla < 0) {
        for (int iy = mya; iy >= 1; --iy) {
            fortran::Transfer write = io.write(c4.printf, "((1X, 10E12.4))");
            for (int ix = 1; ix <= mxa; ++ix) {
                write << arr(ix, iy);
            }
        }
    }
}

}  // namespace barracuda::swan
