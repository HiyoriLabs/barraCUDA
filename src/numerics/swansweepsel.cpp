// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanSweepSel.ftn90.

#include "numerics/swansweepsel.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

BARRACUDA_HD void sweepsel(model::Sweep& m, fortran::Io& io, int* idcmin_, int* idcmax_,
                           bool* anybin_, int* iscmin_, int* iscmax_, int& iddlow, int& iddtop,
                           int& idtot, int& isslow, int& isstop, int& istot, const float* cax_,
                           const float* cay_, const float* rdx_, const float* rdy_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanSweepSel");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<int, 1> iscmax(iscmax_, {mdc});
    const fortran::ArrayView<int, 1> iscmin(iscmin_, {mdc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {2});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {2});
    const fortran::ArrayView<bool, 2> anybin(anybin_, {mdc, msc});

    // initialize parameters and arrays
    iddlow = 9999;
    iddtop = -9999;
    idtot = 1;

    isslow = 9999;
    isstop = -9999;
    istot = 1;

    for (int is = 1; is <= msc; ++is) {
        idcmin(is) = 0;
    }
    for (int is = 1; is <= msc; ++is) {
        idcmax(is) = 0;
    }
    for (int is = 1; is <= msc; ++is) {
        for (int id = 1; id <= mdc; ++id) {
            anybin(id, is) = false;
        }
    }

    for (int id = 1; id <= mdc; ++id) {
        iscmin(id) = 1;
    }
    for (int id = 1; id <= mdc; ++id) {
        iscmax(id) = 1;
    }

    // loop over all frequency bins
    for (int is = 1; is <= msc; ++is) {
        // determine which bin belongs to considered sweep for propagation
        int idsum = 0;

        if (is == 1 || c3.icur != 0) {
            for (int id = 1; id <= mdc; ++id) {
                const float caxloc = (cax(id, is, 1) * rdx(1)) + (cay(id, is, 1) * rdy(1));
                const float cayloc = (cax(id, is, 1) * rdx(2)) + (cay(id, is, 1) * rdy(2));

                if (caxloc >= 0.F && cayloc >= 0.F) {
                    anybin(id, is) = true;
                    idsum = idsum + 1;
                    isslow = std::min(is, isslow);
                    isstop = std::max(is, isstop);
                }
            }
        } else {
            for (int id = 1; id <= mdc; ++id) {
                // in case of no current, when first frequency bin is in
                // considered sweep, other bins for given direction are in this
                // sweep as well
                anybin(id, is) = anybin(id, 1);

                if (anybin(id, 1)) {
                    idsum = idsum + 1;
                    isstop = std::max(is, isstop);
                }
            }
        }

        // determine sector enclosure in directional space for considered sweep
        int idclow = 0;
        int idchgh = 0;

        for (int id = 1; id <= mdc; ++id) {
            bool lowbin = false;
            bool hghbin = false;

            if (anybin(id, is)) {
                if (id == 1) {
                    if (c3.fulcir) {
                        if (!anybin(mdc, is)) {
                            lowbin = true;
                        }
                    } else {
                        lowbin = true;
                    }
                } else {
                    if (!anybin(id - 1, is)) {
                        lowbin = true;
                    }
                }

                if (id == mdc) {
                    if (c3.fulcir) {
                        if (!anybin(1, is)) {
                            hghbin = true;
                        }
                    } else {
                        hghbin = true;
                    }
                } else {
                    if (!anybin(id + 1, is)) {
                        hghbin = true;
                    }
                }
            }

            if (lowbin) {
                idclow = id;
            }
            if (hghbin) {
                idchgh = id;
            }
        }

        // set minimum and maximum counters in directional space for
        // considered sweep
        idcmin(is) = 1;
        idcmax(is) = mdc;

        if (idsum == 0) {
            idcmin(is) = 9;
            idcmax(is) = -9;
        } else if (idsum != mdc) {
            if (idclow > idchgh) {
                idclow = idclow - mdc;
            }
            idcmin(is) = idclow;
            idcmax(is) = idchgh;
        }

        if (idsum != 0) {
            iddlow = std::min(iddlow, idcmin(is));
            iddtop = std::max(iddtop, idcmax(is));
        }
    }

    // compute maximum number of bins in directional space for considered
    // sweep
    if (iddlow != 9999) {
        if (iddtop == -9999) {
            msgerr(m, io, 4, "inconsistency found in SwanSweepSel: no maximum direction bin ");
            return;
        }

        idtot = (iddtop - iddlow) + 1;

        if (c3.icur > 0) {
            if (idtot < 3) {
                iddtop = iddtop + 1;
                if (idtot == 1) {
                    iddlow = iddlow - 1;
                }
                idtot = 3;
            }
        }
    } else {
        if (iddtop != -9999) {
            msgerr(m, io, 4, "inconsistency found in SwanSweepSel: no minimum direction bin ");
            return;
        }

        idtot = 0;
    }

    if (idtot > mdc) {
        iddlow = 1;
        iddtop = mdc;
        idtot = mdc;
    }

    // compute maximum number of bins in frequency space for considered sweep
    if (isslow != 9999) {
        if (isstop == -9999) {
            msgerr(m, io, 4, "inconsistency found in SwanSweepSel: no maximum frequency bin ");
            return;
        }

        isslow = 1;

        if (c3.icur > 0) {
            isstop = std::max(std::min(4, msc), isstop);
        }

        istot = (isstop - isslow) + 1;
    } else {
        if (isstop != -9999) {
            msgerr(m, io, 4, "inconsistency found in SwanSweepSel: no minimum frequency bin ");
            return;
        }

        istot = 0;

        if (idtot != 0) {
            msgerr(m, io, 4, "inconsistency found in SwanSweepSel: istot = 0 and idtot <> 0 ");
            return;
        }
    }

    // loop over all direction bins
    for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

        // ISCLOW and ISCHGH are read only once a bin sets them.
        bool lowbin = false;
        int isclow = 0;
        int ischgh = 0;

        for (int is = 1; is <= msc; ++is) {
            if (anybin(id, is)) {
                if (!lowbin) {
                    isclow = is;
                    lowbin = true;
                }
                ischgh = is;
            }
        }

        // set minimum and maximum counters in frequency space for considered
        // sweep
        if (lowbin) {
            if (isclow < isslow || ischgh > isstop) {
                msgerr(m, io, 4,
                       "inconsistency found in SwanSweepSel: minimum and maximum counters of "
                       "frequencies not correct ");
                return;
            }

            iscmin(id) = isclow;
            iscmax(id) = ischgh;
        } else {
            // no frequency bins fall within considered sweep
            iscmin(id) = 0;
            iscmax(id) = 0;
        }
    }
}

}  // namespace

BARRACUDA_HD void swansweepsel(model::Sweep& m, fortran::Io& io, int* idcmin_, int* idcmax_,
                               bool* anybin_, int* iscmin_, int* iscmax_, int& iddlow, int& iddtop,
                               int& idtot, int& isslow, int& isstop, int& istot, const float* cax_,
                               const float* cay_, const float* rdx_, const float* rdy_,
                               [[maybe_unused]] const float* spcsig_) {
#ifdef __CUDA_ARCH__
    // SWAN's loops set a frequency's IDCMIN and IDCMAX more than once, so lanes
    // that ran them together could read each other's earlier values: on a
    // device one lane runs them, and the others take its counts.
    fortran::on_one_lane([&] {
        sweepsel(m, io, idcmin_, idcmax_, anybin_, iscmin_, iscmax_, iddlow, iddtop, idtot, isslow,
                 isstop, istot, cax_, cay_, rdx_, rdy_);
    });
    iddlow = fortran::broadcast(iddlow);
    iddtop = fortran::broadcast(iddtop);
    idtot = fortran::broadcast(idtot);
    isslow = fortran::broadcast(isslow);
    isstop = fortran::broadcast(isstop);
    istot = fortran::broadcast(istot);
#else
    sweepsel(m, io, idcmin_, idcmax_, anybin_, iscmin_, iscmax_, iddlow, iddtop, idtot, isslow,
             isstop, istot, cax_, cay_, rdx_, rdy_);
#endif
}

}  // namespace barracuda::swan
