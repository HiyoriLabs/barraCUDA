#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What SWQCDFT and SWQCUFT (SwanQCM.ftn90) do to the forward Fourier
// transform cft(n,n) of a modulation over the coherent region, with ish =
// n/2, to make its spectrum:
//
//     CFT = CSHIFT(CFT, SHIFT=ISH, DIM=2)
//     CFT = CSHIFT(CFT, SHIFT=ISH, DIM=1)
//     DO I = 1, NCOZ
//        DO J = 1, NCOZ
//           CFT(I,J) = (-1.)**(I+J) * CFT(I,J)
//
// gfortran shifts through a temporary, which only moves elements. The factor
// is a REAL that the multiplication takes as the COMPLEX(KIND=8) (s, 0), and
// gfortran multiplies in full: (s re - im 0, re 0 + s im), with the zeros'
// products kept, so the signs of zeros, and infinities and NaNs, come out as
// in the reference.
//
// qc_transform is what each of them does to a modulation before that: the
// Tukey window, and the transform of its values as a default COMPLEX.
//
// Both backends run them, the lanes of a warp sharing out the elements
// (fortran/concurrent.hpp).

#include <complex>
#include <type_traits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/character.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "physics/tukeywin.hpp"
#include "service/cfft2.hpp"

namespace barracuda::swan {

BARRACUDA_HD inline void qc_spectrum(std::complex<double>* cft_, int n) {
    const fortran::ArrayView<std::complex<double>, 2> cft(cft_, {n, n});
    const int ish = n / 2;
    fortran::Automatic<std::complex<double>, 2> tmp({n, n});

    fortran::do_concurrent(1, n, 1, n, [&](int i, int j) {
        const int js = fortran::modulo(j - 1 + ish, n) + 1;
        tmp(i, j) = cft(i, js);
    });
    fortran::do_concurrent(1, n, 1, n, [&](int i, int j) { cft(i, j) = tmp(i, j); });

    fortran::do_concurrent(1, n, 1, n, [&](int i, int j) {
        const int is = fortran::modulo(i - 1 + ish, n) + 1;
        tmp(i, j) = cft(is, j);
    });
    fortran::do_concurrent(1, n, 1, n, [&](int i, int j) { cft(i, j) = tmp(i, j); });

    // the phase of spectrum is altered owing to the shift of coherent zone
    fortran::do_concurrent(1, n, 1, n, [&](int j, int i) {
        const auto s = static_cast<double>(fortran::powi(-1.F, i + j));
        const double re = cft(i, j).real();
        const double im = cft(i, j).imag();
        cft(i, j) = {(s * re) - (im * 0.0), (re * 0.0) + (s * im)};
    });
}

// The modulation a(n,n) over the coherent region, through the Tukey window,
// transformed by CFFT2F into cft(n,n) and made a spectrum, with the work
// arrays wsave(lensav), which CFFT2I set up, and wft(lenwft); false if
// CFFT2F failed, with its error in ierr (GOTO 10). A template on the module
// type, as the bodies of its callers are, for TUKEYWIN.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD bool qc_transform(M& m, fortran::Io& io, double* a_, int n, std::complex<double>* cft_,
                               const double* wsave_, int lensav, double* wft_, int lenwft,
                               int& ierr) {
    const fortran::ArrayView<const double, 2> a(a_, {n, n});
    const fortran::ArrayView<std::complex<double>, 2> cft(cft_, {n, n});

    // to avoid discontinuities at boundaries of coherent zone apply Tukey
    // window
    tukeywin(m, io, a_, n);

    // compute Fourier components. CMPLX of a REAL(KIND=8) without KIND is a
    // default COMPLEX, so the input is rounded to REAL first.
    fortran::do_concurrent(1, n, 1, n, [&](int i, int j) {
        cft(i, j) = {static_cast<double>(static_cast<float>(a(i, j))), 0.0};
    });

    cfft2f(io, n, n, n, cft_, wsave_, lensav, wft_, lenwft, ierr);
    if (ierr != 0) {
        return false;
    }

    // compute spectrum
    qc_spectrum(cft_, n);
    return true;
}

// Where SWQCDFT and SWQCUFT centre the coherent region on an unstructured
// mesh: vertex VS(1). Only the host computes on such a mesh. It takes the
// module state as BARRACUDA_HOST_ONLY's `full` names it, not const, so that
// clang-tidy doesn't ask for `full` to be const.
inline void qc_vertex(model::Modules& m, float& xp, float& yp) {
    xp = m.swangriddata.xcugrd(m.swancompdata.vs(1));
    yp = m.swangriddata.ycugrd(m.swancompdata.vs(1));
}

// SWQCDFT's and SWQCUFT's message when CFFT2F fails, which only the host
// writes: on a device the transforms trap instead (service/cfft2.hpp).
inline void qc_transform_failed(model::Modules& m, fortran::Io& io, int ierr) {
    fortran::Character<80> msgstr;
    fortran::write_internal(msgstr.span(), "(a,i6)")
        << "something went wrong with the Fourier transform - return code is " << ierr;
    msgerr(m, io, 4, msgstr.trimmed());
}

}  // namespace barracuda::swan
