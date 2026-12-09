// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/swpsel.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swpsel(model::Sweep& m, fortran::Io& io, int swpdir, int* idcmin_, int* idcmax_,
                         const float* cax_, const float* cay_, bool* anybin_, int* iscmin_,
                         int* iscmax_, int& idtot, int& istot, int& iddlow, int& iddtop,
                         int& isstop, const float* /*dep2_*/, const float* /*ux2_*/,
                         const float* /*uy2_*/, const float* spcdir_, const float* rdx_,
                         const float* rdy_, const int* /*kgrpnt_*/) {
    static int ient = 0;
    strace(m, io, ient, "SWPSEL");
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const int itest = m.ocpcomm4.itest;
    const int printf = m.ocpcomm4.printf;
    const int prtest = m.ocpcomm4.prtest;
    const fortran::ArrayView<int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<int, 1> iscmin(iscmin_, {mdc});
    const fortran::ArrayView<int, 1> iscmax(iscmax_, {mdc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    fortran::Automatic<int, 1> sector({msc});
    fortran::Automatic<int, 1> idsum({msc});

    fortran::do_concurrent(1, msc, [&](int is) {
        idcmin(is) = 0;
        idcmax(is) = 0;
        sector(is) = 0;
    });
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { anybin(id, is) = false; });

    fortran::do_concurrent(1, mdc, [&](int id) {
        iscmin(id) = 1;
        iscmax(id) = 1;
    });

    idtot = 1;
    istot = 1;
    int isslow = 9999;
    isstop = -9999;

    // Which bins the sweep propagates, bin by bin; the loop below counts them
    // in SWAN's order. Without a current, every frequency has the first's.
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        if (is == 1 || c3.icur > 0) {
            const float caxmid = (cax(id, is, 1) * rdx(1)) + (cay(id, is, 1) * rdy(1));
            const float caymid = (cax(id, is, 1) * rdx(2)) + (cay(id, is, 1) * rdy(2));
            if (caxmid >= 0.F && caymid >= 0.F) {
                anybin(id, is) = true;
            }
            if (m.swcomm4.testfl && itest >= 190) {
                io.write(printf, "( ' IS ID CXM CYM ANYBIN :',2(1X,I4),2(1X,E11.4),L2)")
                    << is << id << caxmid << caymid << anybin(id, is);
            }
        }
    });
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        if (!(is == 1 || c3.icur > 0)) {
            anybin(id, is) = anybin(id, 1);
        }
    });

    // Each frequency's sector of directions: how many of its bins the sweep
    // propagates, and the run of directions they form. SWAN also updates
    // ISSLOW and ISSTOP in this loop; the loop after it finds them from idsum.
    fortran::do_concurrent(1, msc, [&](int is) {
        int idclow = 0;
        int idchgh = 0;
        int count = 0;
        for (int id = 1; id <= mdc; ++id) {
            if (is == 1 || c3.icur > 0) {
                if (anybin(id, is)) {
                    count = count + 1;
                }
            } else {
                if (anybin(id, 1)) {
                    count = count + 1;
                }
            }
        }
        idsum(is) = count;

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
                sector(is) = sector(is) + 1;
                idclow = id;
            }
            if (hghbin) {
                sector(is) = sector(is) + 1;
                idchgh = id;
            }
        }

        if (sector(is) == 1 || sector(is) == 3) {
            io.write(prtest, "(' error SWPSEL directions ', 6I6)")
                << swpdir << is << sector(is) << count << idclow << idchgh;
        }

        if (count == mdc) {
            if (c3.fulcir && sector(is) != 0) {
                io.write(prtest, "(' error SWPSEL directions ', 6I6)")
                    << swpdir << is << sector(is) << count << idclow << idchgh;
            }
            idcmin(is) = 1;
            idcmax(is) = mdc;
            sector(is) = 1;
        } else if (count == 0) {
            if (sector(is) != 0) {
                io.write(prtest, "(' error SWPSEL directions ', 6I6)")
                    << swpdir << is << sector(is) << count << idclow << idchgh;
            }
            idcmin(is) = 9;
            idcmax(is) = -9;
            sector(is) = 0;
        } else {
            if (idclow > idchgh) {
                idclow = idclow - mdc;
            }
            idcmin(is) = idclow;
            idcmax(is) = idchgh;
        }

        if (sector(is) > 2) {
            idcmin(is) = 1;
            idcmax(is) = mdc;
        }
    });

    for (int is = 1; is <= msc; ++is) {
        if (idsum(is) > 0) {
            if (is == 1 || c3.icur > 0) {
                isslow = std::min(is, isslow);
            }
            isstop = std::max(is, isstop);
        }
    }

    iddlow = 9999;
    iddtop = -9999;
    for (int is = 1; is <= msc; ++is) {
        if (sector(is) > 0) {
            iddlow = std::min(iddlow, idcmin(is));
            iddtop = std::max(iddtop, idcmax(is));
        }
    }

    // Each direction's lowest and highest frequency in the sweep. A range
    // longer than the circle passes some directions twice, and gives them the
    // same values both times; a device passes each once, so that no two lanes
    // write the same direction.
    {
        const int first = iddlow;
#ifdef __CUDA_ARCH__
        const int last = std::min(iddtop, iddlow + mdc - 1);
#else
        const int last = iddtop;
#endif
        fortran::do_concurrent(first, last, [&](int iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            bool lowest = true;
            int isclow = 0;
            int ischgh = 0;
            for (int is = 1; is <= msc; ++is) {
                if (anybin(id, is)) {
                    if (lowest) {
                        isclow = is;
                        lowest = false;
                    }
                    ischgh = is;
                }
            }
            if (!lowest) {
                iscmin(id) = isclow;
                iscmax(id) = ischgh;
                if (iscmin(id) < isslow) {
                    io.write(printf, "*") << " error SWPSEL, ISSLOW=" << isslow
                                          << "ISCMIN=" << iscmin(id) << " for ID=" << id;
                }
                if (iscmax(id) > isstop) {
                    io.write(printf, "*") << " error SWPSEL, ISSTOP=" << isstop
                                          << "ISCMAX=" << iscmax(id) << " for ID=" << id;
                }
            } else {
                iscmin(id) = 0;
                iscmax(id) = 0;
            }
        });
    }

    if (iddlow != 9999) {
        if (iddtop == -9999) {
            io.write(prtest, "(' error SWPSEL min & max dir ', 5I7)") << iddlow << iddtop;
        }
        idtot = (iddtop - iddlow) + 1;
        if (c3.icur == 1) {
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
            io.write(prtest, "(' error SWPSEL min & max dir ', 5I7)") << iddlow << iddtop;
        }
        idtot = 0;
    }

    if (isslow != 9999) {
        if (itest >= 20) {
            if (isslow != 1 || isstop == -9999) {
                io.write(prtest, "(' error SWPSEL in:', 2I5,',  min & max freq ', 5I7)")
                    << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << isslow << isstop;
            }
        }
        isslow = 1;
        if (c3.icur > 0) {
            isstop = std::max(std::min(4, msc), isstop);
        }
        istot = (isstop - isslow) + 1;
    } else {
        if (isstop != -9999) {
            io.write(prtest, "(' error SWPSEL in:', 2I5,',  min & max freq ', 5I7)")
                << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << isslow << isstop;
        }
        istot = 0;
        if (idtot != 0) {
            io.write(prtest, "(' error SWPSEL in:', 2I5,'  min&max freq&dir ', 5I7)")
                << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << isslow << isstop << iddlow << iddtop;
        }
    }

    if (idtot > mdc) {
        iddlow = 1;
        iddtop = mdc;
        idtot = mdc;
    }

    // SWAN's report of a blocked lowest frequency, for ISSLOW other than 1
    // and 9999, is left out: ISSLOW is one of them here.

    if (m.swcomm4.testfl && itest >= 30) {
        const int ic = 1;
        io.write(prtest, "(' subr SWPSEL: Point  SWPDIR ICUR :',3I5 )")
            << c3.kcgrd(ic) << swpdir << c3.icur;
        io.write(prtest, "('      IDDLOW IDDTOP ISSLOW ISSTOP:',4I4 )")
            << iddlow << iddtop << isslow << isstop;
        io.write(prtest, "('      IDTOT ISTOT                :',4I4 )") << idtot << istot;
        if (itest >= 120) {
            io.write(prtest, "*") << " Counters in directional space ";
            io.write(prtest, "*") << "       IS     IDCMIN  IDCMAX  SECTOR";
            for (int is = isslow; is <= isstop; ++is) {
                io.write(prtest, "(2X,I5,3X,3I8)") << is << idcmin(is) << idcmax(is) << sector(is);
            }
            io.write(prtest, "*") << " Counters in frequency space ";
            io.write(prtest, "*") << "       ID     ISCMIN  ISCMAX  THETA";
            for (int iddum = iddtop; iddum >= iddlow; --iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float thdir = (spcdir(id, 1) * 180.F) / c3.pi;
                io.write(prtest, "(2X,I5,3X,2I8,3X,F8.2)")
                    << id << iscmin(id) << iscmax(id) << thdir;
            }
            io.write(prtest, "*");
        }
        if (idtot > 0) {
            if (itest >= 90) {
                io.write(prtest, "(' Active bins in spectral space -> ID: ',I3,' to ',I3)")
                    << iddlow << iddtop;
                for (int iddum = iddtop + 1; iddum >= iddlow - 1; --iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    auto write = io.write(prtest, "(I4,25L3)");
                    write << id;
                    const int last = std::min(isstop, 25);
                    for (int is = isslow; is <= last; ++is) {
                        write << anybin(id, is);
                    }
                }
                {
                    auto write = io.write(prtest, "(6X,'1',9X,5(I3,12X))");
                    const int last = std::min(isstop, 25);
                    for (int is = isslow + 4; is <= last; is += 5) {
                        write << is;
                    }
                }
                io.write(prtest, "*");
            }
        } else {
            io.write(prtest, "(' No active bins in sweep', I2)") << swpdir;
        }
        if (c3.icur == 0) {
            io.write(prtest, "(' SWPSEL: IDDLOW IDDTOP  :',5(1X,I3))") << iddlow << iddtop;
        }
    }
}

}  // namespace barracuda::swan
