// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/swsip.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swsip(model::Sweep& m, fortran::Io& io, float* ac2_, float* imatda_,
                        float* imatra_, const float* imatla_, const float* imatua_,
                        const float* imat5l_, const float* imat6u_, const float* ac2old_,
                        float reps, int maxit, int iamout, int& inocnv, int iddlow, int iddtop,
                        int isstop, const int* idcmin_, const int* idcmax_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSIP");
    }
    // Stone's relaxation parameter is 0 for SWAN, but still enters the
    // arithmetic, where it makes an infinite or NaN coefficient NaN.
    constexpr float alfa = 0.F;
    constexpr float small = 1.E-15F;
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int printf = m.ocpcomm4.printf;
    const float undflw = m.swcomm4.undflw;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imat5l(imat5l_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imat6u(imat6u_, {mdc, msc});
    const fortran::ArrayView<const float, 2> ac2old(ac2old_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const int kcgrd = c3.kcgrd(1);
    const auto direction = [mdc](int iddum) { return fortran::mod(iddum - 1 + mdc, mdc) + 1; };

    fortran::Automatic<float, 2> res({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> cmatda({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> cmatla({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> cmatua({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> cmat5l({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> cmat6u({mdc, msc}, 0.F);
    fortran::Automatic<float, 1> loperi({msc}, 0.F);
    fortran::Automatic<float, 1> upperi({msc}, 0.F);
    fortran::Automatic<int, 1> idmin({msc});
    fortran::Automatic<int, 1> idmax({msc});

    // Over the whole circle, the system has coefficients in its bottom left
    // and top right corners.
    fortran::do_concurrent(1, isstop, [&](int is) {
        if (idcmin(is) == 1 && idcmax(is) == mdc) {
            upperi(is) = imatla(1, is);
            loperi(is) = imatua(mdc, is);
        }
    });
    // An empty sector is solved over the whole circle, whose rows outside
    // the sweep SOLPRE has cleared.
    fortran::do_concurrent(1, isstop, [&](int is) {
        if (idcmin(is) <= idcmax(is)) {
            idmin(is) = idcmin(is);
            idmax(is) = idcmax(is);
        } else {
            idmin(is) = 1;
            idmax(is) = mdc;
        }
    });

    int it = 0;
    int iconv = 0;

    // The incomplete factors L and U. The frequencies run 1..isstop, and
    // SWPSEL makes isstop at least 2: with isstop 1, the substitutions below
    // would read RES at frequency 0, before the start of the array.
    float bnorm = 0.F;
    {
        const int is = 1;
        {
            const int id = direction(idmin(is));
            cmat5l(id, is) = imat5l(id, is);
            cmatla(id, is) = imatla(id, is);
            cmatda(id, is) = 1.F / (imatda(id, is) + small);
            cmat6u(id, is) = imat6u(id, is) * cmatda(id, is);
            cmatua(id, is) = imatua(id, is) * cmatda(id, is);
            bnorm = bnorm + (imatra(id, is) * imatra(id, is));
        }
        for (int iddum = idmin(is) + 1; iddum <= idmax(is); ++iddum) {
            const int id = direction(iddum);
            const int idm = direction(iddum - 1);
            float p2 = alfa * cmat6u(idm, is);
            cmat5l(id, is) = imat5l(id, is);
            cmatla(id, is) = imatla(id, is) / (1.F + p2);
            p2 = p2 * cmatla(id, is);
            const float p3 = ((imatda(id, is) + p2) - (cmatla(id, is) * cmatua(idm, is))) + small;
            cmatda(id, is) = 1.F / p3;
            cmat6u(id, is) = (imat6u(id, is) - p2) * cmatda(id, is);
            cmatua(id, is) = imatua(id, is) * cmatda(id, is);
            bnorm = bnorm + (imatra(id, is) * imatra(id, is));
        }
    }
    for (int is = 2; is <= isstop; ++is) {
        const int ism = is - 1;
        {
            const int id = direction(idmin(is));
            float p1 = alfa * cmatua(id, ism);
            cmat5l(id, is) = imat5l(id, is) / (1.F + p1);
            cmatla(id, is) = imatla(id, is);
            p1 = p1 * cmat5l(id, is);
            const float p3 = ((imatda(id, is) + p1) - (cmat5l(id, is) * cmat6u(id, ism))) + small;
            cmatda(id, is) = 1.F / p3;
            cmat6u(id, is) = imat6u(id, is) * cmatda(id, is);
            cmatua(id, is) = (imatua(id, is) - p1) * cmatda(id, is);
            bnorm = bnorm + (imatra(id, is) * imatra(id, is));
        }
        for (int iddum = idmin(is) + 1; iddum <= idmax(is); ++iddum) {
            const int id = direction(iddum);
            const int idm = direction(iddum - 1);
            float p1 = alfa * cmatua(id, ism);
            float p2 = alfa * cmat6u(idm, is);
            cmat5l(id, is) = imat5l(id, is) / (1.F + p1);
            cmatla(id, is) = imatla(id, is) / (1.F + p2);
            p1 = p1 * cmat5l(id, is);
            p2 = p2 * cmatla(id, is);
            const float p3 = ((((imatda(id, is) + p1) + p2) - (cmat5l(id, is) * cmat6u(id, ism))) -
                              (cmatla(id, is) * cmatua(idm, is))) +
                             small;
            cmatda(id, is) = 1.F / p3;
            cmat6u(id, is) = (imat6u(id, is) - p2) * cmatda(id, is);
            cmatua(id, is) = (imatua(id, is) - p1) * cmatda(id, is);
            bnorm = bnorm + (imatra(id, is) * imatra(id, is));
        }
    }
    bnorm = std::sqrt(bnorm);

    float epslin = reps * bnorm;
    const float ueps = (1000.F * undflw) * bnorm;
    if (epslin < ueps && bnorm > 0.F) {
        if (iamout >= 1) {
            io.write(printf, "(A)") << " ++ SWSIP: the required accuracy is too small";
            io.write(printf, "*") << "           required accuracy    = " << epslin;
            io.write(printf, "*") << "           appropriate accuracy = " << ueps;
        }
        epslin = ueps;
    }

    // RNORM is undefined in the reference if maxit is below 1, and then
    // only reported.
    float rnorm = 0.F;
    float rnrm0 = 0.F;
    while (iconv == 0 && it < maxit) {
        it = it + 1;
        iconv = 1;
        rnorm = 0.F;

        // Forward substitution for the residual, from the lowest frequency.
        {
            const int is = 1;
            const int isp = is + 1;
            {
                const int id = direction(idmin(is));
                const int idp = direction(idmin(is) + 1);
                const int iddt = direction(idmax(is));
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatua(id, is) * ac2(idp, is, kcgrd))) -
                              (upperi(is) * ac2(iddt, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = res(id, is) * cmatda(id, is);
            }
            for (int iddum = idmin(is) + 1; iddum <= idmax(is) - 1; ++iddum) {
                const int id = direction(iddum);
                const int idm = direction(iddum - 1);
                const int idp = direction(iddum + 1);
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (imatua(id, is) * ac2(idp, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = (res(id, is) - (cmatla(id, is) * res(idm, is))) * cmatda(id, is);
            }
            {
                const int id = direction(idmax(is));
                const int idm = direction(idmax(is) - 1);
                const int iddl = direction(idmin(is));
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (loperi(is) * ac2(iddl, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = (res(id, is) - (cmatla(id, is) * res(idm, is))) * cmatda(id, is);
            }
        }

        for (int is = 2; is <= isstop - 1; ++is) {
            const int ism = is - 1;
            const int isp = is + 1;
            {
                const int id = direction(idmin(is));
                const int idp = direction(idmin(is) + 1);
                const int iddt = direction(idmax(is));
                res(id, is) = ((((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                 (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatua(id, is) * ac2(idp, is, kcgrd))) -
                              (upperi(is) * ac2(iddt, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = (res(id, is) - (cmat5l(id, is) * res(id, ism))) * cmatda(id, is);
            }
            for (int iddum = idmin(is) + 1; iddum <= idmax(is) - 1; ++iddum) {
                const int id = direction(iddum);
                const int idm = direction(iddum - 1);
                const int idp = direction(iddum + 1);
                res(id, is) = ((((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                 (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (imatua(id, is) * ac2(idp, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = ((res(id, is) - (cmat5l(id, is) * res(id, ism))) -
                               (cmatla(id, is) * res(idm, is))) *
                              cmatda(id, is);
            }
            {
                const int id = direction(idmax(is));
                const int idm = direction(idmax(is) - 1);
                const int iddl = direction(idmin(is));
                res(id, is) = ((((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                 (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                                (imat6u(id, is) * ac2(id, isp, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (loperi(is) * ac2(iddl, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = ((res(id, is) - (cmat5l(id, is) * res(id, ism))) -
                               (cmatla(id, is) * res(idm, is))) *
                              cmatda(id, is);
            }
        }

        {
            const int is = isstop;
            const int ism = is - 1;
            {
                const int id = direction(idmin(is));
                const int idp = direction(idmin(is) + 1);
                const int iddt = direction(idmax(is));
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                               (imatua(id, is) * ac2(idp, is, kcgrd))) -
                              (upperi(is) * ac2(iddt, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = (res(id, is) - (cmat5l(id, is) * res(id, ism))) * cmatda(id, is);
            }
            for (int iddum = idmin(is) + 1; iddum <= idmax(is) - 1; ++iddum) {
                const int id = direction(iddum);
                const int idm = direction(iddum - 1);
                const int idp = direction(iddum + 1);
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (imatua(id, is) * ac2(idp, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = ((res(id, is) - (cmat5l(id, is) * res(id, ism))) -
                               (cmatla(id, is) * res(idm, is))) *
                              cmatda(id, is);
            }
            {
                const int id = direction(idmax(is));
                const int idm = direction(idmax(is) - 1);
                const int iddl = direction(idmin(is));
                res(id, is) = (((imatra(id, is) - (imatda(id, is) * ac2(id, is, kcgrd))) -
                                (imat5l(id, is) * ac2(id, ism, kcgrd))) -
                               (imatla(id, is) * ac2(idm, is, kcgrd))) -
                              (loperi(is) * ac2(iddl, is, kcgrd));
                rnorm = rnorm + (res(id, is) * res(id, is));
                res(id, is) = ((res(id, is) - (cmat5l(id, is) * res(id, ism))) -
                               (cmatla(id, is) * res(idm, is))) *
                              cmatda(id, is);
            }
        }

        if (rnorm > 1.E8F) {
            it = maxit + 1;
            iconv = 0;
            continue;
        }
        rnorm = std::sqrt(rnorm);
        if (iamout == 3 && it == 1) {
            rnrm0 = rnorm;
        }
        if (iamout == 2) {
            io.write(printf, "(A,I3,A,E12.6)")
                << " ++ SWSIP: iter = " << it << "    res = " << rnorm;
        }

        // Backward substitution, correcting ac2, from the highest frequency.
        {
            const int is = isstop;
            {
                const int id = direction(idmax(is));
                ac2(id, is, kcgrd) = ac2(id, is, kcgrd) + res(id, is);
            }
            for (int iddum = idmax(is) - 1; iddum >= idmin(is); --iddum) {
                const int id = direction(iddum);
                const int idp = direction(iddum + 1);
                res(id, is) = res(id, is) - (cmatua(id, is) * res(idp, is));
                ac2(id, is, kcgrd) = ac2(id, is, kcgrd) + res(id, is);
            }
        }
        for (int is = isstop - 1; is >= 1; --is) {
            const int isp = is + 1;
            {
                const int id = direction(idmax(is));
                res(id, is) = res(id, is) - (cmat6u(id, is) * res(id, isp));
                ac2(id, is, kcgrd) = ac2(id, is, kcgrd) + res(id, is);
            }
            for (int iddum = idmax(is) - 1; iddum >= idmin(is); --iddum) {
                const int id = direction(iddum);
                const int idp = direction(iddum + 1);
                res(id, is) = (res(id, is) - (cmat6u(id, is) * res(id, isp))) -
                              (cmatua(id, is) * res(idp, is));
                ac2(id, is, kcgrd) = ac2(id, is, kcgrd) + res(id, is);
            }
        }

        if (rnorm > undflw * undflw && rnorm > epslin) {
            iconv = 0;
        }
    }

    if (iconv == 0) {
        fortran::do_concurrent(1, mdc, 1, msc,
                               [&](int id, int is) { ac2(id, is, kcgrd) = ac2old(id, is); });
        inocnv = inocnv + 1;
    }
    if (iconv == 0 && iamout >= 1) {
        const int ix = (c3.ixcgrd(1) + m.m_parall.mxf) - 1;
        const int iy = (c3.iycgrd(1) + m.m_parall.myf) - 1;
        if (m.swcomm1.errpts > 0 && m.m_parall.iammaster) {
            io.write(m.swcomm1.errpts, "(I4,1X,I4,1X,I2)") << ix << iy << 2;
        }
        io.write(printf, "(A,I5,A,I5,A)")
            << " ++ SWSIP: no convergence in grid point (" << ix << "," << iy << ")";
        io.write(printf, "(A,I3)") << "           total number of iterations     = " << it;
        io.write(printf, "(A,E12.6)") << "           2-norm of the residual         = " << rnorm;
        io.write(printf, "(A,E12.6)") << "           required accuracy              = " << epslin;
    } else if (iamout == 3) {
        io.write(printf, "(A,E12.6)") << " ++ SWSIP: 2-norm of the initial residual = " << rnrm0;
        io.write(printf, "(A,I3)") << "           total number of iterations     = " << it;
        io.write(printf, "(A,E12.6)") << "           2-norm of the residual         = " << rnorm;
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 120) {
        const int prtest = m.ocpcomm4.prtest;
        io.write(prtest, "*");
        io.write(prtest, "*") << "  Subroutine SWSIP";
        io.write(prtest, "*");
        io.write(prtest, "(' SWSIP : POINT MDC MSC              :',3I5)") << kcgrd << mdc << msc;
        io.write(prtest, "(' SWSIP : IDDLOW IDDTOP ISSTOP       :',3I4)")
            << iddlow << iddtop << isstop;
        io.write(prtest, "*");
        io.write(prtest, "*") << " coefficients of matrix and rhs  ";
        io.write(prtest, "*");
        io.write(prtest, "(A111)") << " IS ID         IMATLA         IMATDA"
                                      "         IMATUA         IMATRA         IMAT5L"
                                      "         IMAT6U            AC2";
        for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
            const int id = direction(iddum);
            for (int is = 1; is <= isstop; ++is) {
                io.write(prtest, "(2I3,7E15.7)")
                    << is << id << imatla(id, is) << imatda(id, is) << imatua(id, is)
                    << imatra(id, is) << imat5l(id, is) << imat6u(id, is) << ac2(id, is, kcgrd);
            }
        }
        io.write(prtest, "*");
        io.write(prtest, "*") << "IS ID      LPER          UPER ";
        for (int iddum = iddlow; iddum <= iddtop; ++iddum) {
            const int id = direction(iddum);
            if (id == 1 || id == mdc) {
                for (int is = 1; is <= isstop; ++is) {
                    io.write(prtest, "(2I3,2E15.7)") << is << id << loperi(is) << upperi(is);
                }
            }
        }
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        imatda(id, is) = 0.F;
        imatra(id, is) = 0.F;
    });
}

}  // namespace barracuda::swan
