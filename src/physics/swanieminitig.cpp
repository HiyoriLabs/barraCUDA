// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanIEM.ftn90.

#include "physics/swanieminitig.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/chgbas.hpp"

namespace barracuda::swan {

void swanieminitig(model::Modules& m, fortran::Io& io) {
    using fortran::Bounds;
    auto& c3 = m.swcomm3;
    auto& iem = m.swaniem;
    auto& spcsig = m.m_genarr.spcsig;
    auto& ac2 = m.m_genarr.ac2;
    const auto& kgrpnt = m.m_genarr.kgrpnt;
    auto& sigpow = m.m_wcap.sigpow;
    const int mdc = c3.mdc;
    const int mcgrd = c3.mcgrd;
    const int ntf = iem.ntf;

    fortran::Array<float, 1> freqs({Bounds(ntf)});
    fortran::Array<float, 1> spec1({Bounds(ntf)});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanIEMinitig");
    }

    // refill arrays SPCSIG and AC2 with ig waves
    //
    // Note: distribution of ig frequencies may either be uniform or logarithmic (user defined)
    //       hence, redistribute ig wave energy accordingly
    const float df = c3.pi2 * iem.dfiem;

    if (!iem.sflog) {
        c3.msc = ntf;
        const int msc = c3.msc;

        // reallocate SPCSIG to be filled with ig frequencies
        if (spcsig.allocated()) {
            spcsig.deallocate();
        }
        spcsig.allocate({Bounds(msc)});

        // fill SPCSIG (uniform distribution)
        spcsig(1) = df;
        for (int is = 2; is <= msc; ++is) {
            spcsig(is) = spcsig(is - 1) + df;
        }

        // reallocate AC2 to be filled with ig components
        if (ac2.allocated()) {
            ac2.deallocate();
        }
        ac2.allocate({Bounds(mdc), Bounds(msc), Bounds(mcgrd)});

        // copy ig components to AC2
        for (int indx = 1; indx <= mcgrd; ++indx) {
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    ac2(id, is, indx) = (iem.ebig(id, is, indx) / spcsig(is)) / (df * c3.ddir);
                }
            }
        }
    } else {
        const float slow = df;
        const float shig = spcsig(1);
        c3.msc = fortran::nint(math::log(shig / slow) / c3.frintf) + 1;
        const int msc = c3.msc;

        c3.frintf = math::log(shig / slow) / static_cast<float>(msc - 1);
        const float sfac = math::exp(c3.frintf);
        c3.frinth = math::sqrt(sfac);

        // reallocate SPCSIG to be filled with ig frequencies
        if (spcsig.allocated()) {
            spcsig.deallocate();
        }
        spcsig.allocate({Bounds(msc)});

        // fill SPCSIG (logarithmic distribution)
        spcsig(1) = slow;
        for (int is = 2; is <= msc; ++is) {
            spcsig(is) = spcsig(is - 1) * sfac;
        }

        // reallocate AC2 to be filled with ig components
        if (ac2.allocated()) {
            ac2.deallocate();
        }
        ac2.allocate({Bounds(mdc), Bounds(msc), Bounds(mcgrd)});

        // determine uniformly distributed ig frequencies for interpolation purposes
        freqs(1) = df;
        for (int is = 2; is <= ntf; ++is) {
            freqs(is) = freqs(is - 1) + df;
        }

        fortran::Array<float, 1> spec2({Bounds(msc)});

        // copy ig components to AC2
        for (int indx = 1; indx <= mcgrd; ++indx) {
            // for each direction, interpolate over logarithmic distributed
            // frequencies while keeping energy constant
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= ntf; ++is) {
                    spec1(is) = (iem.ebig(id, is, indx) / freqs(is)) / (df * c3.ddir);
                }

                // SWAN passes the short-wave frequencies FREQ, not FREQS
                chgbas(m, io, iem.freq.data(), spcsig.data(), 0.F, spec1.data(), spec2.data(), ntf,
                       msc, m.ocpcomm4.itest, m.ocpcomm4.prtest);

                for (int is = 1; is <= msc; ++is) {
                    ac2(id, is, indx) = spec2(is);
                }
            }
        }
    }

    const int msc = c3.msc;

    // reallocate SIGPOW
    if (sigpow.allocated()) {
        sigpow.deallocate();
    }
    sigpow.allocate({Bounds(msc), Bounds(6)});

    // calculate powers of sigma and store in array
    for (int is = 1; is <= msc; ++is) {
        sigpow(is, 1) = spcsig(is);
        sigpow(is, 2) = spcsig(is) * spcsig(is);
        sigpow(is, 3) = spcsig(is) * sigpow(is, 2);
        sigpow(is, 4) = spcsig(is) * sigpow(is, 3);
        sigpow(is, 5) = spcsig(is) * sigpow(is, 4);
        sigpow(is, 6) = spcsig(is) * sigpow(is, 5);
    }

    // reallocate and refill Ebig to be used as boundary condition at obstacle
    // (see routine SWTRCF)
    if (iem.ebig.allocated()) {
        iem.ebig.deallocate();
    }
    iem.ebig.allocate({Bounds(mdc), Bounds(msc), Bounds(mcgrd)});

    // note: Ebig has only the function of storing AC2 during second COMPUTE
    std::copy_n(ac2.data(), ac2.size(), iem.ebig.data());

    // remove incoming short-wave boundary conditions
    m.swcomm2.nbgrpt = 0;
    m.m_parall.nbggl = 0;

    // during the second COMPUTE we keep the reflected ig wave components at
    // east boundary and set all other boundaries to zero
    const auto clear = [&ac2, mdc, msc](int indx) {
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                ac2(id, is, indx) = 0.F;
            }
        }
    };

    for (int iy = 1; iy <= c3.myc; ++iy) {
        // west boundary
        clear(kgrpnt(1, iy));
    }

    for (int ix = 1; ix <= c3.mxc; ++ix) {
        // south boundary
        clear(kgrpnt(ix, 1));

        // north boundary
        clear(kgrpnt(ix, c3.myc));
    }
}

}  // namespace barracuda::swan
