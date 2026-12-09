// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "boundary/respec.hpp"

#include <cmath>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/chgbas.hpp"
#include "service/gammaf.hpp"

namespace barracuda::swan {
namespace {

// RESPEC's statement labels: the normal end, and where a READ's ERR= and
// END= branches go.
constexpr int kDone = 900;
constexpr int kReadError = 920;
constexpr int kInsufficientData = 930;
constexpr int kEndOfFile = 940;

// Ends a READ with END=end and ERR=920, and returns the label it branches
// to, or 0 when it completed.
int branch(fortran::Transfer& read, int end) {
    const int iostat = read.finish();
    if (iostat == 0) {
        return 0;
    }
    if (iostat == fortran::kIostatEnd) {
        return end;
    }
    return kReadError;
}

}  // namespace

void respec(model::Modules& m, fortran::Io& io, const fortran::Character<4>& btype, int ndsd,
            const int* bfiled_, bool unform, int dorder, const float* spcsig_, const float* spcdir_,
            const float* bspfrq_, const float* bspdir_, float* lspec_, float ufac, int& ierr) {
    static int ient = 0;
    strace(m, io, ient, "RESPEC");
    model::Ocpcomm2& c2 = m.ocpcomm2;
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const model::Swcomm3& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const int, 1> bfiled(bfiled_, {fortran::kAssumedSize});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> bspfrq(bspfrq_, {fortran::kAssumedSize});
    const fortran::ArrayView<float, 2> lspec(lspec_, {mdc, msc});
    constexpr fortran::Handles kEndAndError{.end = true, .error = true};

    // INQUIRE (UNIT=NDSD, NAME=FILENM)
    const auto inquire_filenm = [&] {
        const fortran::Inquiry inquiry = io.inquire_unit(ndsd);
        if (inquiry.named) {
            c2.filenm = inquiry.name;
        }
    };

    const int nang = bfiled(10);
    const int nfre = bfiled(12);
    fortran::Array<float, 2> baux0;
    fortran::Array<float, 2> baux1;
    fortran::Array<float, 2> baux2;
    fortran::Array<float, 1> baux3;
    fortran::Array<float, 1> baux4;
    baux0.allocate({nfre, nang});
    baux1.allocate({nang, nfre});
    baux2.allocate({mdc, nfre});
    baux3.allocate({nfre});
    baux4.allocate({msc});

    if (c4.itest >= 60) {
        inquire_filenm();
        io.write(c4.prtest,
                 "(' Entry RESPEC, reading file:', A, /, 6X, I3, ' angles ', I3, "
                 "' freqs; factor ', E12.4, ' dir.def:', I2, ' dir.spr.def:', I2, "
                 "' unform:', L2)")
            << c2.filenm << nang << nfre << ufac << bfiled(18) << bfiled(19) << unform;
    }

    int isigta = msc;

    const int label = [&] {
        if (nang == 0) {
            // 1-D spectral input: energy, mean direction and spreading per
            // frequency.
            for (int ifre = 1; ifre <= nfre; ++ifre) {
                float etot = 0.F;
                float adeg = 0.F;
                float dd = 0.F;
                {
                    fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                    read >> etot >> adeg >> dd;
                    const int to = branch(read, ifre == 1 ? kEndOfFile : kInsufficientData);
                    if (to != 0) {
                        return to;
                    }
                }
                if (eqreal(m, io, etot, static_cast<float>(bfiled(11)))) {
                    etot = 0.F;
                    adeg = 0.F;
                    dd = 180.F / c3.pi;
                }
                float adir = 0.F;
                if (bfiled(18) == 1) {
                    adir = (c3.pi * adeg) / 180.F;
                } else {
                    adir = (c3.pi * ((180.F + c3.dnorth) - adeg)) / 180.F;
                }
                float ms = 0.F;
                if (bfiled(19) == 1) {
                    float fac = 0.F;
                    if (dd > 23.F) {
                        fac = 1.2F;
                    } else if (dd > 17.F) {
                        fac = 1.096F;
                    } else {
                        fac = 1.01F;
                    }
                    const float dspr = (c3.pi * dd) / 180.F;
                    if (dspr != 0.F) {
                        // swanmain.f:8475: maxss, 1. the source.
                        ms = fortran::maxss((fac * fortran::powi<-2>(dspr)) - 2.F, 1.F);
                    } else {
                        ms = 1000.F;
                    }
                } else {
                    ms = dd;
                }
                if (c4.itest >= 80) {
                    io.write(c4.prtest,
                             "(' read freq ', I3, E10.3, '; Cart dir ', F7.1, '; Cos power ', "
                             "F7.2)")
                        << ifre << etot << ((180.F * adir) / c3.pi) << ms;
                }
                float ctot = 0.F;
                if (ms > 10.F) {
                    ctot = math::sqrt(ms / (2.F * c3.pi)) * (1.F + (0.25F / ms));
                } else {
                    ctot = gammaf(m, io, (0.5F * ms) + 1.F) /
                           (math::sqrt(c3.pi) * gammaf(m, io, (0.5F * ms) + 0.5F));
                }
                float dsum = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    const float acos = math::cos(spcdir(id, 1) - adir);
                    float cdir = 0.F;
                    if (acos > 0.F) {
                        // swanmain.f:8500: maxss, 1.E-10 the source.
                        cdir = ctot * fortran::maxss(math::pow(acos, ms), 1.E-10F);
                    } else {
                        cdir = 1.E-10F;
                    }
                    if (c4.itest >= 20) {
                        dsum = dsum + (cdir * c3.ddir);
                    }
                    baux2(id, ifre) = cdir * etot;
                }
                if (c4.itest >= 20) {
                    if (std::abs(dsum - 1.F) > 0.1F) {
                        io.write(c4.prtest,
                                 "(' integral over directions is ', F9.4, ' with CTOT=', F10.3, "
                                 "'; power=', F8.2)")
                            << dsum << ctot << ms;
                    }
                }
            }
        } else {
            // 2-D spectral input.
            if (unform) {
                if (btype == "WW3U") {
                    fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
                    for (int iang = 1; iang <= nang; ++iang) {
                        for (int ifre = 1; ifre <= nfre; ++ifre) {
                            read >> baux0(ifre, iang);
                        }
                    }
                    const int to = branch(read, kInsufficientData);
                    if (to != 0) {
                        return to;
                    }
                    for (int iang = 1; iang <= nang; ++iang) {
                        for (int ifre = 1; ifre <= nfre; ++ifre) {
                            baux1(iang, ifre) = baux0(ifre, iang);
                        }
                    }
                } else {
                    fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
                    for (int ifre = 1; ifre <= nfre; ++ifre) {
                        if (dorder < 0) {
                            for (int iang = nang; iang >= 1; --iang) {
                                read >> baux1(iang, ifre);
                            }
                        } else {
                            for (int iang = 1; iang <= nang; ++iang) {
                                read >> baux1(iang, ifre);
                            }
                        }
                    }
                    const int to = branch(read, kInsufficientData);
                    if (to != 0) {
                        return to;
                    }
                }
            } else if (!unform && btype == "WW3F") {
                {
                    fortran::Transfer read = io.read(ndsd, "(7E11.3)", kEndAndError);
                    for (int iang = 1; iang <= nang; ++iang) {
                        for (int ifre = 1; ifre <= nfre; ++ifre) {
                            read >> baux0(ifre, iang);
                        }
                    }
                    const int to = branch(read, kEndOfFile);
                    if (to != 0) {
                        return to;
                    }
                }
                for (int iang = 1; iang <= nang; ++iang) {
                    for (int ifre = 1; ifre <= nfre; ++ifre) {
                        baux1(iang, ifre) = baux0(ifre, iang);
                    }
                }
            } else {
                fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                for (int ifre = 1; ifre <= nfre; ++ifre) {
                    if (dorder < 0) {
                        for (int iang = nang; iang >= 1; --iang) {
                            read >> baux1(iang, ifre);
                        }
                    } else {
                        for (int iang = 1; iang <= nang; ++iang) {
                            read >> baux1(iang, ifre);
                        }
                    }
                }
                const int to = branch(read, kInsufficientData);
                if (to != 0) {
                    return to;
                }
            }

            if (c4.itest >= 120) {
                io.write(c4.printf, "*") << " Spectra from file";
                for (int ifre = 1; ifre <= nfre; ++ifre) {
                    fortran::Transfer write = io.write(c4.printf, "*");
                    write << ifre;
                    for (int iang = 1; iang <= nang; ++iang) {
                        write << baux1(iang, ifre);
                    }
                }
            }

            // In case of an exception value, no energy.
            for (int iang = 1; iang <= nang; ++iang) {
                for (int ifre = 1; ifre <= nfre; ++ifre) {
                    if (eqreal(m, io, baux1(iang, ifre), static_cast<float>(bfiled(11)))) {
                        baux1(iang, ifre) = 0.F;
                    }
                }
            }

            // To SWAN's directions, in BAUX2(MDC,NFRE).
            for (int ifre = 1; ifre <= nfre; ++ifre) {
                chgbas(m, io, bspdir_, spcdir_, c3.pi2, &baux1(1, ifre), &baux2(1, ifre), nang, mdc,
                       c4.itest, c4.prtest);
            }
        }

        // To SWAN's frequencies.
        if (bspfrq(nfre) < spcsig(msc)) {
            for (int is = msc; is >= 1; --is) {
                if (spcsig(is) < bspfrq(nfre)) {
                    // The last frequency interpolation determines; a tail
                    // gives the higher ones.
                    isigta = is;
                    break;
                }
            }
        } else {
            isigta = msc;
        }

        // UFAC is the factor read from the file times those from energy per
        // Hz to energy per rad/s, and from energy per degree to energy per
        // radian (2-D spectra only).
        for (int id = 1; id <= mdc; ++id) {
            for (int ifre = 1; ifre <= nfre; ++ifre) {
                baux3(ifre) = ufac * baux2(id, ifre);
            }
            // Over frequency, keeping the energy.
            chgbas(m, io, bspfrq_, spcsig_, 0.F, baux3.data(), baux4.data(), nfre, msc, c4.itest,
                   c4.prtest);
            for (int is = 1; is <= msc; ++is) {
                if (is <= isigta) {
                    // Energy density to action density.
                    lspec(id, is) = baux4(is) / spcsig(is);
                } else {
                    lspec(id, is) = lspec(id, isigta) *
                                    math::pow(spcsig(isigta) / spcsig(is), c3.pwtail(1) + 1.F);
                }
                if (c4.itest >= 140) {
                    io.write(c4.prtest, "*") << "ID,IS,LSPEC(ID,IS)" << id << is << lspec(id, is);
                }
            }
        }
        return kDone;
    }();

    switch (label) {
        case kDone:
            ierr = 0;
            return;
        case kReadError:
            inquire_filenm();
            msgerr(m, io, 2, "read error in boundary condition file " + c2.filenm.str());
            return;
        case kInsufficientData:
            inquire_filenm();
            msgerr(m, io, 2, "insufficient data in boundary condition file " + c2.filenm.str());
            // Then on to label 940.
            ierr = 9;
            return;
        default:
            ierr = 9;
            return;
    }
}

}  // namespace barracuda::swan
