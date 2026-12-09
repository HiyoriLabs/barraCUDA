// Ported from fftpack51.ftn90.

#include "service/xerfft.hpp"

#include "fortran/character.hpp"
#include "fortran/stop.hpp"

namespace barracuda::swan {

void xerfft(fortran::Io& io, std::string_view srname, int info) {
    // WRITE (*, ...) writes to unit 6.
    constexpr int out = 6;
    io.write(out, "(a)") << " ";
    io.write(out, "(a)") << "XERFFT - Fatal error!";

    if (1 <= info) {
        io.write(out, "(a,a,a,i3,a)") << "  On entry to " << fortran::trim(srname)
                                      << " parameter number " << info << " had an illegal value.";
    } else if (info == -1) {
        io.write(out, "(a,a,a,a)") << "  On entry to " << fortran::trim(srname)
                                   << " parameters LOT, JUMP, N and INC are inconsistent.";
    } else if (info == -2) {
        io.write(out, "(a,a,a,a)")
            << "  On entry to " << fortran::trim(srname) << " parameter L is greater than LDIM.";
    } else if (info == -3) {
        io.write(out, "(a,a,a,a)")
            << "  On entry to " << fortran::trim(srname) << " parameter M is greater than MDIM.";
    } else if (info == -5) {
        io.write(out, "(a,a,a,a)") << "  Within " << fortran::trim(srname)
                                   << " input error returned by lower level routine.";
    } else if (info == -6) {
        io.write(out, "(a,a,a,a)") << "  On entry to " << fortran::trim(srname)
                                   << " parameter LDIM is less than 2*(L/2+1).";
    }

    throw fortran::Stop();
}

}  // namespace barracuda::swan
