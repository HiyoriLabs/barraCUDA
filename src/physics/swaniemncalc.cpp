// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanIEM.ftn90.

#include "physics/swaniemncalc.hpp"

#include <cstddef>
#include <limits>
#include <span>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {
namespace {

// MAXVAL of a REAL array as gfortran 13 expands it inline: the scan starts at
// the first element not below -Inf, so leading NaNs are skipped and later
// ones never win; an array of NaNs gives NaN, an empty one -HUGE.
float maxval(std::span<const float> array) {
    float limit = -std::numeric_limits<float>::infinity();
    bool fast = false;
    for (const float a : array) {
        if (fast) {
            if (a > limit) {
                limit = a;
            }
        } else if (a >= limit) {
            limit = a;
            fast = true;
        }
    }
    if (!fast) {
        limit = array.empty() ? -std::numeric_limits<float>::max()
                              : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

}  // namespace

void swaniemncalc(model::Modules& m, fortran::Io& io) {
    using fortran::Bounds;
    auto& iem = m.swaniem;
    const int mdc = m.swcomm3.mdc;
    constexpr float d_trs = 0.01F;  // increment of energy level

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanIEMncalc");
    }

    const float flow = iem.freq(1) / m.swcomm3.pi2;
    const float fhig = iem.freq(iem.nf) / m.swcomm3.pi2;

    iem.ntf = fortran::ceiling(flow / iem.dfiem);
    const int nnf = fortran::ceiling(fhig / iem.dfiem);

    const fortran::Index npts = static_cast<fortran::Index>(mdc) * iem.nf;
    fortran::Array<int, 1> iwtt({Bounds(npts)});
    fortran::Array<int, 1> ittt({Bounds(npts)});
    fortran::Array<int, 1> iw({Bounds(nnf)});

    // compute maximum energy level
    const float emax = maxval({iem.e0.data(), static_cast<std::size_t>(iem.e0.size())});

    // initialize number of short-wave pairs and energy level
    int nic = 1000000;
    float e_trs = 0.01F;

    while (nic > iem.nmax || e_trs < iem.e_trsh) {
        // ENL = (E0 > E_TRS*EMAX) on ENL's shape, (MDC,NF), which E0 shares;
        // NIF = COUNT(ENL), and the indices of ENL's true elements
        const float level = e_trs * emax;
        int k = 0;
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= iem.nf; ++is) {
                if (iem.e0(id, is) > level) {
                    k = k + 1;
                    iwtt(k) = is;
                    ittt(k) = id;
                }
            }
        }
        iem.nif = k;

        // IW(J) = COUNT(IWTT(1:NIF) == J)
        for (int j = 1; j <= nnf; ++j) {
            int count = 0;
            for (int i = 1; i <= iem.nif; ++i) {
                if (iwtt(i) == j) {
                    ++count;
                }
            }
            iw(j) = count;
        }

        nic = 0;
        for (int j = 1; j <= nnf - 1; ++j) {
            // SUM(IW(J+1:J+NTF)), or SUM(IW(J+1:NNF)) near the end
            const int last = j + iem.ntf < nnf ? j + iem.ntf : nnf;
            int sum = 0;
            for (int i = j + 1; i <= last; ++i) {
                sum = sum + iw(i);
            }
            nic = nic + (iw(j) * sum);
        }

        e_trs = e_trs + d_trs;
    }

    if (e_trs > 0.1F) {
        msgerr(m, io, 4, "too much energy missing to compute surfbeat");
        msgerr(m, io, 0, "please reduce directional resolution");
    }

    if (!iem.iwt.allocated()) {
        iem.iwt.allocate({Bounds(iem.nif)});
    }
    if (!iem.itt.allocated()) {
        iem.itt.allocate({Bounds(iem.nif)});
    }

    for (int i = 1; i <= iem.nif; ++i) {
        iem.iwt(i) = iwtt(i);
    }
    for (int i = 1; i <= iem.nif; ++i) {
        iem.itt(i) = ittt(i);
    }

    // ISL = (IW > 0), NFF = COUNT(ISL)
    iem.nff = 0;
    for (int j = 1; j <= nnf; ++j) {
        if (iw(j) > 0) {
            iem.nff = iem.nff + 1;
        }
    }

    if (!iem.iss.allocated()) {
        iem.iss.allocate({Bounds(iem.nff)});
    }

    int k = 0;
    for (int j = 1; j <= nnf; ++j) {
        if (iw(j) > 0) {
            k = k + 1;
            iem.iss(k) = iw(j);
        }
    }
}

}  // namespace barracuda::swan
