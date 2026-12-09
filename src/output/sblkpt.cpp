// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/sblkpt.hpp"

#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void sblkpt(model::Modules& m, fortran::Io& io, int ipd, int nref, float dfac,
            std::string_view psname, std::string_view qunit, int mxk, int myk, int idla,
            std::string_view string, float* oqvals_) {
    // SAVEd formats; each block writes DEC_BLOCK into their widths first.
    static fortran::Character<20> wform1 = "(A1, 2X, 151(I6))";
    static fortran::Character<21> wform2 = "(1X,I4,1X, 151(F6.0))";
    static fortran::Character<20> wform3 = "(5X, 151(F6.0))";
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SBLKPT");
    }
    const auto& c4 = m.ocpcomm4;
    const auto& od = m.outp_data;
    const fortran::ArrayView<float, 1> oqvals(oqvals_, {fortran::Bounds(1, fortran::kAssumedSize)});

    if (c4.itest >= 150) {
        io.write(c4.prtest, "(' SBLKPT', 4(I6))") << nref << ipd << mxk << myk;
    }

    if (std::abs(dfac - 1.F) > 0.001F) {
        const float rpdfac = 1.F / dfac;
        for (int ip = 1; ip <= mxk * myk; ++ip) {
            oqvals(ip) = oqvals(ip) * rpdfac;
        }
    }

    if (ipd == 1) {
        io.write(nref, "(A)") << od.out_comment;
        io.write(nref, "(A)") << od.out_comment;
        io.write(nref, "(A,' Run:', A4, '  Frame:  ',A8,' **  ',A,', Unit:', E12.4, 1X, A)")
            << od.out_comment << m.ocpcomm2.projnr << psname << string << dfac << qunit;
        if (m.swcomm3.nstatm > 0) {
            io.write(nref, "(A,' Time:', A)") << od.out_comment << m.swcomm1.chtime;
        } else {
            io.write(nref, "(A)") << od.out_comment;
        }
        io.write(nref, "(A)") << od.out_comment;
        const int isp = 151;
        for (int ixp1 = 1; ixp1 <= mxk; ixp1 += isp) {
            int ixp2 = ixp1 + isp - 1;
            if (ixp2 > mxk) {
                ixp2 = mxk;
            }
            fortran::write_internal(wform1.span(15, 15), "(I1)") << od.dec_block;
            fortran::write_internal(wform2.span(17, 17), "(I1)") << od.dec_block;
            fortran::write_internal(wform3.span(11, 11), "(I1)") << od.dec_block;
            if (c4.itest >= 80) {
                io.write(c4.prtest, "(' SBLKPT Formats: ', A, /, 17X, A, /, 17X, A)")
                    << wform1 << wform2 << wform3;
            }
            io.write(nref, "(A1,'         X --->')") << od.out_comment;
            io.write(nref, "(A)") << od.out_comment;
            {
                auto line = io.write(nref, wform1.view());
                line << od.out_comment;
                for (int ii = ixp1; ii <= ixp2; ++ii) {
                    line << (ii - 1);
                }
            }
            io.write(nref, "(A1, 'Y')") << od.out_comment;
            // SWAN's alternation of the two row formats is commented out.
            const bool bprn = true;
            for (int iyk = myk; iyk >= 1; --iyk) {
                const int ip = (iyk - 1) * mxk;
                if (bprn) {
                    auto line = io.write(nref, wform2.view());
                    line << (iyk - 1);
                    for (int ixk = ixp1; ixk <= ixp2; ++ixk) {
                        line << oqvals(ip + ixk);
                    }
                } else {
                    auto line = io.write(nref, wform3.view());
                    for (int ixk = ixp1; ixk <= ixp2; ++ixk) {
                        line << oqvals(ip + ixk);
                    }
                }
            }
        }
    } else {
        if (idla == 4) {
            auto line = io.write(nref, od.flt_block.view());
            for (int ip = 1; ip <= mxk * myk; ++ip) {
                line << oqvals(ip);
            }
        } else {
            for (int iyk = 1; iyk <= myk; ++iyk) {
                int ip = 0;
                if (idla == 3) {
                    ip = (iyk - 1) * mxk;
                } else {
                    ip = (myk - iyk) * mxk;
                }
                auto line = io.write(nref, od.flt_block.view());
                for (int ixk = 1; ixk <= mxk; ++ixk) {
                    line << oqvals(ip + ixk);
                }
            }
        }
    }
}

}  // namespace barracuda::swan
