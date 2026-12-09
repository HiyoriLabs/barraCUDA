// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/adddis.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/hd.hpp"

namespace barracuda::swan {

namespace {

// SUM of a small array, which gfortran adds in order to a zero.
template <std::size_t N>
BARRACUDA_HD float sum(const std::array<float, N>& a) {
    float total = 0.F;
    for (const float x : a) {
        total = total + x;
    }
    return total;
}

// A(I) of a small array: .at() on the host, and [] on a device, where .at()
// can't throw.
template <std::size_t N>
BARRACUDA_HD float& at(std::array<float, N>& a, int i) {
#ifdef __CUDA_ARCH__
    return a[static_cast<std::size_t>(i)];
#else
    return a.at(static_cast<std::size_t>(i));
#endif
}

// ADDDIS with the module state M: model::Modules on the host, or the warp's
// model::Sweep in the diagnostic device image. There every lane makes the
// sums, in SWAN's order, and lane 0 alone changes the point's budgets.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void adddis_body(M& m, fortran::Io& io, float* dissxy_, float* leakxy_,
                              const float* ac2_, const bool* anybin_, const float* disc0_,
                              const float* disc1_, const float* genc0_, const float* genc1_,
                              const float* redc0_, const float* redc1_, const float* trac0_,
                              const float* trac1_, float* imatla_, float* imatua_, float* imat5l_,
                              float* imat6u_, float* dsxbot_, float* dsxsrf_, float* dsxwcp_,
                              float* dsxveg_, float* dsxtur_, float* dsxmud_, float* dsxice_,
                              float* dsxswl_, float* gsxwnd_, float* genrxy_, float* rsxqua_,
                              float* rsxtri_, float* rsxbra_, float* rsxsqc_, float* redsxy_,
                              float* tsxgeo_, float* tsxspt_, float* tsxsps_, float* tranxy_,
                              const float* leakc1_, float* radsxy_, const float* spcsig_) {
    static int ient = 0;
    strace(m, io, ient, "ADDDIS");
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    constexpr int mdisp = model::Swcomm3::mdisp;
    constexpr int mgenr = model::Swcomm3::mgenr;
    constexpr int mreds = model::Swcomm3::mreds;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const auto point = [mcgrd](float* p) { return fortran::ArrayView<float, 1>(p, {mcgrd}); };
    const auto dissxy = point(dissxy_);
    const auto leakxy = point(leakxy_);
    const auto dsxbot = point(dsxbot_);
    const auto dsxsrf = point(dsxsrf_);
    const auto dsxwcp = point(dsxwcp_);
    const auto dsxveg = point(dsxveg_);
    const auto dsxtur = point(dsxtur_);
    const auto dsxmud = point(dsxmud_);
    const auto dsxice = point(dsxice_);
    const auto dsxswl = point(dsxswl_);
    const auto gsxwnd = point(gsxwnd_);
    const auto genrxy = point(genrxy_);
    const auto rsxqua = point(rsxqua_);
    const auto rsxtri = point(rsxtri_);
    const auto rsxbra = point(rsxbra_);
    const auto rsxsqc = point(rsxsqc_);
    const auto redsxy = point(redsxy_);
    const auto tsxgeo = point(tsxgeo_);
    const auto tsxspt = point(tsxspt_);
    const auto tsxsps = point(tsxsps_);
    const auto tranxy = point(tranxy_);
    const auto radsxy = point(radsxy_);
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const float, 3> disc0(disc0_, {mdc, msc, mdisp});
    const fortran::ArrayView<const float, 3> disc1(disc1_, {mdc, msc, mdisp});
    const fortran::ArrayView<const float, 3> genc0(genc0_, {mdc, msc, mgenr});
    const fortran::ArrayView<const float, 3> genc1(genc1_, {mdc, msc, mgenr});
    const fortran::ArrayView<const float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<const float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat5l(imat5l_, {mdc, msc});
    const fortran::ArrayView<float, 2> imat6u(imat6u_, {mdc, msc});
    const fortran::ArrayView<const float, 2> leakc1(leakc1_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    std::array<float, mdisp> adissip{};
    std::array<float, mgenr> agenert{};
    std::array<float, mreds> aredist{};
    std::array<float, mtrnp> atransp{};
    float aradstr = 0.F;
    const int k = c3.kcgrd(1);

    for (int isc = 1; isc <= msc; ++isc) {
        const float dsdd = (c3.ddir * c3.frintf) * spcsig(isc);
        const float sdsdd = dsdd * spcsig(isc);
        for (int idc = 1; idc <= mdc; ++idc) {
            const int idm = fortran::mod(idc - 2 + mdc, mdc) + 1;
            const int idp = fortran::mod(idc + mdc, mdc) + 1;
            const float s1 = spcsig(isc);
            const float act1 = ac2(idc, isc, k);
            float s2 = 0.F;
            float act2 = 0.F;
            if (isc != 1) {
                s2 = spcsig(isc - 1);
                act2 = ac2(idc, isc - 1, k);
            }
            float s3 = 0.F;
            float act3 = 0.F;
            if (isc != msc) {
                s3 = spcsig(isc + 1);
                act3 = ac2(idc, isc + 1, k);
            }
            const float act4 = !c3.fulcir && idc == 1 ? 0.F : ac2(idm, isc, k);
            const float act5 = !c3.fulcir && idc == mdc ? 0.F : ac2(idp, isc, k);
            if (anybin(idc, isc)) {
                if (fortran::lane() == 0) {
                    leakxy(k) = leakxy(k) + ((sdsdd * leakc1(idc, isc)) * ac2(idc, isc, k));
                }
                for (int ii = 1; ii <= mdisp; ++ii) {
                    const float acontr =
                        sdsdd * (disc0(idc, isc, ii) + (disc1(idc, isc, ii) * act1));
                    at(adissip, ii - 1) = at(adissip, ii - 1) + acontr;
                    aradstr = aradstr - acontr;
                }
                for (int ii = 1; ii <= mgenr; ++ii) {
                    const float acontr =
                        sdsdd * (genc0(idc, isc, ii) + (genc1(idc, isc, ii) * act1));
                    at(agenert, ii - 1) = at(agenert, ii - 1) + acontr;
                    aradstr = aradstr + acontr;
                }
                for (int ii = 1; ii <= mreds; ++ii) {
                    const float acontr =
                        sdsdd * (redc0(idc, isc, ii) + (redc1(idc, isc, ii) * act1));
                    at(aredist, ii - 1) = at(aredist, ii - 1) + std::abs(acontr);
                    aradstr = aradstr + acontr;
                }
                float acontr = sdsdd * (trac0(idc, isc, 1) + (trac1(idc, isc, 1) * act1));
                atransp[0] = atransp[0] + std::abs(acontr);
                aradstr = aradstr - acontr;
                acontr = sdsdd * (((trac0(idc, isc, 2) + (trac1(idc, isc, 2) * act1)) +
                                   (imatla(idc, isc) * act4)) +
                                  (imatua(idc, isc) * act5));
                atransp[1] = atransp[1] + std::abs(acontr);
                aradstr = aradstr - acontr;
                acontr = dsdd * (((trac0(idc, isc, 3) + ((trac1(idc, isc, 3) * s1) * act1)) +
                                  ((imat5l(idc, isc) * s2) * act2)) +
                                 ((imat6u(idc, isc) * s3) * act3));
                atransp[2] = atransp[2] + std::abs(acontr);
                aradstr = aradstr - acontr;
                aradstr = std::abs(aradstr);
            }
        }
    }

    if (fortran::lane() == 0) {
        dsxwcp(k) = dsxwcp(k) + adissip[0];
        dsxsrf(k) = dsxsrf(k) + adissip[1];
        dsxbot(k) = dsxbot(k) + adissip[2];
        dsxswl(k) = dsxswl(k) + adissip[3];
        dsxveg(k) = dsxveg(k) + adissip[4];
        dsxtur(k) = dsxtur(k) + adissip[5];
        dsxmud(k) = dsxmud(k) + adissip[6];
        dsxice(k) = dsxice(k) + adissip[7];
        dissxy(k) = dissxy(k) + sum(adissip);
        gsxwnd(k) = gsxwnd(k) + agenert[0];
        genrxy(k) = genrxy(k) + sum(agenert);
        rsxqua(k) = rsxqua(k) + aredist[0];
        rsxtri(k) = rsxtri(k) + aredist[1];
        rsxbra(k) = rsxbra(k) + aredist[2];
        rsxsqc(k) = rsxsqc(k) + aredist[3];
        redsxy(k) = redsxy(k) + sum(aredist);
        tsxgeo(k) = tsxgeo(k) + atransp[0];
        tsxspt(k) = tsxspt(k) + atransp[1];
        tsxsps(k) = tsxsps(k) + atransp[2];
        tranxy(k) = tranxy(k) + sum(atransp);
        radsxy(k) = radsxy(k) + aradstr;
    }
    // On the host, SWAN's loops: GCC compiles the rest of ADDDIS differently
    // around a DO CONCURRENT.
#ifdef __CUDA_ARCH__
    fortran::do_concurrent(1, mdc, 1, msc, [&](int idc, int isc) {
        imatla(idc, isc) = 0.F;
        imatua(idc, isc) = 0.F;
        imat5l(idc, isc) = 0.F;
        imat6u(idc, isc) = 0.F;
    });
#else
    for (int isc = 1; isc <= msc; ++isc) {
        for (int idc = 1; idc <= mdc; ++idc) {
            imatla(idc, isc) = 0.F;
            imatua(idc, isc) = 0.F;
            imat5l(idc, isc) = 0.F;
            imat6u(idc, isc) = 0.F;
        }
    }
#endif
}

}  // namespace

void adddis(model::Modules& m, fortran::Io& io, float* dissxy_, float* leakxy_, const float* ac2_,
            const bool* anybin_, const float* disc0_, const float* disc1_, const float* genc0_,
            const float* genc1_, const float* redc0_, const float* redc1_, const float* trac0_,
            const float* trac1_, float* imatla_, float* imatua_, float* imat5l_, float* imat6u_,
            float* dsxbot_, float* dsxsrf_, float* dsxwcp_, float* dsxveg_, float* dsxtur_,
            float* dsxmud_, float* dsxice_, float* dsxswl_, float* gsxwnd_, float* genrxy_,
            float* rsxqua_, float* rsxtri_, float* rsxbra_, float* rsxsqc_, float* redsxy_,
            float* tsxgeo_, float* tsxspt_, float* tsxsps_, float* tranxy_, const float* leakc1_,
            float* radsxy_, const float* spcsig_) {
    adddis_body(m, io, dissxy_, leakxy_, ac2_, anybin_, disc0_, disc1_, genc0_, genc1_, redc0_,
                redc1_, trac0_, trac1_, imatla_, imatua_, imat5l_, imat6u_, dsxbot_, dsxsrf_,
                dsxwcp_, dsxveg_, dsxtur_, dsxmud_, dsxice_, dsxswl_, gsxwnd_, genrxy_, rsxqua_,
                rsxtri_, rsxbra_, rsxsqc_, redsxy_, tsxgeo_, tsxspt_, tsxsps_, tranxy_, leakc1_,
                radsxy_, spcsig_);
}

#if defined(__CUDACC__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
__device__ void adddis(model::Sweep& m, fortran::Io& io, float* dissxy_, float* leakxy_,
                       const float* ac2_, const bool* anybin_, const float* disc0_,
                       const float* disc1_, const float* genc0_, const float* genc1_,
                       const float* redc0_, const float* redc1_, const float* trac0_,
                       const float* trac1_, float* imatla_, float* imatua_, float* imat5l_,
                       float* imat6u_, float* dsxbot_, float* dsxsrf_, float* dsxwcp_,
                       float* dsxveg_, float* dsxtur_, float* dsxmud_, float* dsxice_,
                       float* dsxswl_, float* gsxwnd_, float* genrxy_, float* rsxqua_,
                       float* rsxtri_, float* rsxbra_, float* rsxsqc_, float* redsxy_,
                       float* tsxgeo_, float* tsxspt_, float* tsxsps_, float* tranxy_,
                       const float* leakc1_, float* radsxy_, const float* spcsig_) {
    adddis_body(m, io, dissxy_, leakxy_, ac2_, anybin_, disc0_, disc1_, genc0_, genc1_, redc0_,
                redc1_, trac0_, trac1_, imatla_, imatua_, imat5l_, imat6u_, dsxbot_, dsxsrf_,
                dsxwcp_, dsxveg_, dsxtur_, dsxmud_, dsxice_, dsxswl_, gsxwnd_, genrxy_, rsxqua_,
                rsxtri_, rsxbra_, rsxsqc_, redsxy_, tsxgeo_, tsxspt_, tsxsps_, tranxy_, leakc1_,
                radsxy_, spcsig_);
}
#endif

}  // namespace barracuda::swan
