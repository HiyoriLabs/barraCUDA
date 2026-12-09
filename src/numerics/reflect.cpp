// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "numerics/reflect.hpp"

#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// REFLECT for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in SWTRCF on a device. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void reflect_body(M& m, fortran::Io& io, const float* ac2_, float* reflso_, float x1,
                               float y1, float x3, float y3, float x4, float y4, const float* cax_,
                               const float* cay_, const float* rdx_, const float* rdy_, int ilink,
                               float& ref0, int lrefdiff, float pown, const bool* anybin_,
                               int lrfrd, const float* spcsig_, const float* spcdir_, float fd1,
                               float fd2, float fd3, float fd4, const float* obredf_,
                               bool& refltst) {
    static int ient = 0;
    strace(m, io, ient, "REFLECT");
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> reflso(reflso_, {mdc, msc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 3> obredf(obredf_, {mdc, msc, 2});
    const float pi = c3.pi;
    const float ddir = c3.ddir;
    const int prtest = m.ocpcomm4.prtest;

    // For LREFDIFF other than 0 and 1, which SWREAD never sets, SWAN leaves
    // PRDIF undefined; here it is zero. One lane writes it, and MAXIDR in its
    // last element, which the others then read.
    const int nprdif = lrefdiff == 0 ? 0 : mdc / 2;
    fortran::Automatic<float, 1> prdif({fortran::Bounds(0, nprdif + 1)});
    int maxidr = 0;

    const float x = x4 - x3;
    const float y = y4 - y3;
    // SWAN leaves BETA undefined when the side is a single point; here it
    // is zero.
    float beta = 0.F;
    if (x != 0.F || y != 0.F) {
        beta = math::atan2(y, x);
    } else {
        msgerr(m, io, 2, "obstacle is a zero-dimensional point");
    }
    float th_norm = 0.F;
    if (((x1 - x3) * y) - ((y1 - y3) * x) > 0.F) {
        th_norm = beta + (0.5F * pi);
    } else {
        th_norm = beta - (0.5F * pi);
    }

    if (fortran::lane() == 0) {
        if (lrefdiff == 0) {
            maxidr = 0;
            prdif(0) = 1.F;
        } else {
            maxidr = mdc / 2;
        }
        if (lrefdiff == 1) {
            for (int id = 1; id <= maxidr; ++id) {
                prdif(id) = 0.F;
            }
            prdif(0) = 1.F;
            float sumrd = 1.F;
            const int last = maxidr;
            for (int id = 1; id <= last; ++id) {
                prdif(id) = math::pow(math::cos(static_cast<float>(id) * ddir), pown);
                if (prdif(id) > 0.01F) {
                    sumrd = sumrd + (2.F * prdif(id));
                } else {
                    maxidr = id - 1;
                    break;
                }
            }
            for (int id = 0; id <= maxidr; ++id) {
                prdif(id) = prdif(id) / sumrd;
            }
            if (m.swcomm4.testfl && m.ocpcomm4.itest >= 50) {
                io.write(prtest, "(' power scattering filter:', F4.1, I3)") << pown << maxidr;
                if (m.ocpcomm4.itest >= 130) {
                    auto write = io.write(prtest, "(10 F7.3)");
                    for (int idr = 0; idr <= maxidr; ++idr) {
                        write << prdif(idr);
                    }
                }
            }
        }
        prdif(nprdif + 1) = static_cast<float>(maxidr);
    }
    fortran::sync_lanes();
    maxidr = static_cast<int>(prdif(nprdif + 1));

    const int kcgrd1 = c3.kcgrd(1);
    // REF0 at frequency is: with RFD, from the frequency; otherwise as given.
    const float ref0_in = ref0;
    const auto ref0_at = [&](int is) {
        float r = ref0_in;
        if (lrfrd == 1) {
            r = fd1 + ((fd2 / pi) * math::atan2((pi * fd3) * (spcsig(is) - fd4), fd2));
            if (r > 1.F) {
                r = 1.F;
            }
            if (r < 0.F) {
                r = 0.F;
            }
        }
        return r;
    };
    // Whether reflection and transmission together exceed one in a bin of
    // frequency is.
    const auto check = [&](int is, float r) {
        for (int id = 1; id <= mdc; ++id) {
            if ((r + obredf(id, is, ilink)) > 1.F) {
                refltst = false;
                if (m.ocpcomm4.itest >= 50) {
                    io.write(prtest, "(' Refl+Transm>1 in ', 2I4, 2X, 3I3, 2X, 2F6.2)")
                        << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << ilink << is << id << r
                        << obredf(id, is, ilink);
                }
            }
        }
    };
    // The action reflected into the bins of frequency is.
    const auto reflected = [&](int is, float r) {
        for (int id = 1; id <= mdc; ++id) {
            if (anybin(id, is)) {
                float ac2ref = 0.F;
                const float th_out = spcdir(id, 1);
                float th_inc = (2.F * beta) - th_out;
                if (th_inc < 0.F) {
                    th_inc = th_inc + (2.F * pi);
                }
                float iang = fortran::mod(th_inc - spcdir(1, 1), 2.F * pi) / ddir;
                if (iang < 0.F) {
                    iang = iang + static_cast<float>(mdc);
                }
                const int id_i1 = 1 + static_cast<int>(iang);
                int id_i2 = id_i1 + 1;
                if (id_i2 > mdc) {
                    id_i2 = id_i2 - mdc;
                }
                const float w2 = (iang + 1.F) - static_cast<float>(id_i1);
                const float w1 = 1.F - w2;
                for (int idr = -maxidr; idr <= maxidr; ++idr) {
                    int ida = id_i1 + idr;
                    int idb = id_i2 + idr;
                    if (c3.fulcir) {
                        ida = 1 + fortran::mod((2 * mdc) + ida - 1, mdc);
                        if (math::cos(th_norm - spcdir(ida, 1)) > 0.F) {
                            ac2ref =
                                ac2ref + (((r * w1) * prdif(std::abs(idr))) * ac2(ida, is, kcgrd1));
                        }
                        idb = 1 + fortran::mod((2 * mdc) + idb - 1, mdc);
                        if (math::cos(th_norm - spcdir(idb, 1)) > 0.F) {
                            ac2ref =
                                ac2ref + (((r * w2) * prdif(std::abs(idr))) * ac2(idb, is, kcgrd1));
                        }
                    } else {
                        if (ida >= 1 && ida <= mdc) {
                            if (math::cos(th_norm - spcdir(ida, 1)) > 0.F) {
                                ac2ref = ac2ref +
                                         (((r * w1) * prdif(std::abs(idr))) * ac2(ida, is, kcgrd1));
                            }
                        }
                        if (idb >= 1 && idb <= mdc) {
                            if (math::cos(th_norm - spcdir(idb, 1)) > 0.F) {
                                ac2ref = ac2ref +
                                         (((r * w2) * prdif(std::abs(idr))) * ac2(idb, is, kcgrd1));
                            }
                        }
                    }
                }
                reflso(id, is) =
                    reflso(id, is) +
                    (ac2ref * ((rdx(ilink) * cax(id, is, 1)) + (rdy(ilink) * cay(id, is, 1))));
            }
        }
    };

#ifdef __CUDA_ARCH__
    // Every lane checks every bin alike, and then the frequencies reflect at
    // once, each into its own bins. REF0 ends as SWAN leaves it.
    for (int is = 1; is <= msc; ++is) {
        check(is, ref0_at(is));
    }
    fortran::do_concurrent(1, msc, [&](int is) { reflected(is, ref0_at(is)); });
    ref0 = ref0_at(msc);
#else
    for (int is = 1; is <= msc; ++is) {
        ref0 = ref0_at(is);
        check(is, ref0);
        reflected(is, ref0);
    }
#endif
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void reflect(model::Sweep& m, fortran::Io& io, const float* ac2_, float* reflso_,
                          float x1, float y1, float /*x2*/, float /*y2*/, float x3, float y3,
                          float x4, float y4, const float* cax_, const float* cay_,
                          const float* rdx_, const float* rdy_, int ilink, float& ref0,
                          int lrefdiff, float pown, const bool* anybin_, int lrfrd,
                          const float* spcsig_, const float* spcdir_, float fd1, float fd2,
                          float fd3, float fd4, const float* obredf_, bool& refltst) {
    reflect_body(m, io, ac2_, reflso_, x1, y1, x3, y3, x4, y4, cax_, cay_, rdx_, rdy_, ilink, ref0,
                 lrefdiff, pown, anybin_, lrfrd, spcsig_, spcdir_, fd1, fd2, fd3, fd4, obredf_,
                 refltst);
}
#endif

void reflect(model::Modules& m, fortran::Io& io, const float* ac2_, float* reflso_, float x1,
             float y1, float /*x2*/, float /*y2*/, float x3, float y3, float x4, float y4,
             const float* cax_, const float* cay_, const float* rdx_, const float* rdy_, int ilink,
             float& ref0, int lrefdiff, float pown, const bool* anybin_, int lrfrd,
             const float* spcsig_, const float* spcdir_, float fd1, float fd2, float fd3, float fd4,
             const float* obredf_, bool& refltst) {
    reflect_body(m, io, ac2_, reflso_, x1, y1, x3, y3, x4, y4, cax_, cay_, rdx_, rdy_, ilink, ref0,
                 lrefdiff, pown, anybin_, lrfrd, spcsig_, spcdir_, fd1, fd2, fd3, fd4, obredf_,
                 refltst);
}

}  // namespace barracuda::swan
