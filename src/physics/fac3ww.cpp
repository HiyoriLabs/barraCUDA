// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/fac3ww.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/tcoef.hpp"

namespace barracuda::swan {

namespace {

// Where a frequency lies on the logarithmic grid: the index is3 of the
// frequency at or below it and the weight wis of the one above.
struct Position {
    int is3;
    float wis;
};

// A frequency and wavenumber interpolated between two of the grid.
struct Wave {
    float w;
    float wn;
};

}  // namespace

void fac3ww(model::Modules& m, fortran::Io& io, const float* dep_, const float* spcsig_) {
    using fortran::powi;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "FAC3WW");
    }
    const model::Swcomm3& c = m.swcomm3;
    model::MSnl3& t = m.m_snl3;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 1> dep(dep_, {mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    fortran::Array<float, 1> k({msc}, 0.F);
    fortran::Array<float, 1> cg({msc}, 0.F);
    fortran::Array<float, 1> arr({msc}, 0.F);

    // The wavenumbers and group velocities of the grid at depth deploc.
    const auto dispersion = [&](float deploc) {
        if (deploc > c.depmin) {
            kscip1(m, io, msc, spcsig_, deploc, k.data(), cg.data(), arr.data(), arr.data());
        } else {
            k.fill(-1.F);
            cg.fill(0.F);
        }
    };
    // The wavenumber of frequency sig3 at depth deploc.
    const auto wavenumber = [&](float sig3, float deploc) {
        float k3 = -1.F;
        if (deploc > c.depmin) {
            kscip1(m, io, 1, &sig3, deploc, &k3, arr.data(), arr.data(), arr.data());
        }
        return k3;
    };
    // Where sig3 lies on the grid, stored in QTRI1(j,:).
    const auto position = [&](int j, float sig3) {
        const float isb = math::log(sig3 / spcsig(1)) / c.frintf;
        const int is3 = static_cast<int>(isb);
        const Position p{is3 + 1, isb - static_cast<float>(is3)};
        t.qtri1(j, 1) = p.wis;
        t.qtri1(j, 2) = static_cast<float>(p.is3);
        return p;
    };

    t.qtri2.fill(0.F);
    if (c.itriad == 1 || c.itriad == 11) {
        const int i2 = static_cast<int>(static_cast<float>(msc) / 2.F);
        const int i1 = i2 - 1;
        const float xis = spcsig(i2) / spcsig(i1);
        const float xisln = math::log(xis);
        // The frequencies ISP(i) and ISP1(i) above a given one between which
        // ratio times it lies, and the weight WISP(i) of the upper.
        const auto above = [&](int i, float ratio, float log_ratio) {
            t.isp(i) = static_cast<int>(log_ratio / xisln);
            t.isp1(i) = t.isp(i) + 1;
            t.wisp(i) =
                (ratio - powi(xis, t.isp(i))) / (powi(xis, t.isp1(i)) - powi(xis, t.isp(i)));
            t.wisp1(i) = 1.F - t.wisp(i);
        };
        // The frequencies ISM(i,j) and ISM1(i,j) below a given one between
        // which ratio times it lies, and the weight WISM(i,j) of the lower.
        const auto below = [&](int i, int j, float ratio, float log_ratio) {
            t.ism(i, j) = static_cast<int>(log_ratio / xisln);
            t.ism1(i, j) = t.ism(i, j) - 1;
            t.wism(i, j) = (powi(xis, t.ism(i, j)) - ratio) /
                           (powi(xis, t.ism(i, j)) - powi(xis, t.ism1(i, j)));
            t.wism1(i, j) = 1.F - t.wism(i, j);
        };
        above(2, 2.F, math::log(2.F));
        below(2, 1, 0.5F, math::log(0.5F));
        above(3, 3.F, math::log(3.F));
        below(3, 1, 1.F / 3.F, math::log(1.F / 3.F));
        below(3, 2, 2.F / 3.F, math::log(2.F / 3.F));

        // The frequency and wavenumber at ratio (i,j) below frequency is; zero
        // where the lower of the two around it is below the grid.
        const auto lower = [&](int is, int i, int j) {
            if (is > -t.ism1(i, j)) {
                return Wave{
                    t.wism(i, j) * spcsig(is + t.ism1(i, j)) +
                        t.wism1(i, j) * spcsig(is + t.ism(i, j)),
                    t.wism(i, j) * k(is + t.ism1(i, j)) + t.wism1(i, j) * k(is + t.ism(i, j))};
            }
            return Wave{0.F, 0.F};
        };
        for (int ip = 2; ip <= mcgrd; ++ip) {
            const float deploc = dep(ip);
            dispersion(deploc);
            float cg1 = 1.F;
            for (int is = 1; is <= msc; ++is) {
                if (c.itriad == 11) {
                    cg1 = cg(is);
                }
                const float w0 = spcsig(is);
                const float wn0 = k(is);
                const float c0 = w0 / wn0;
                float r = 0.F;
                float s = 0.F;

                // The self-interaction of the frequency at half of it.
                const Wave half = lower(is, 2, 1);
                float rint = 0.F;
                if (deploc > c.depmin) {
                    tcoef(m, io, w0, half.w, half.w, wn0, half.wn, half.wn, deploc, r, s);
                    rint = r / s;
                }
                t.qtri2(is, ip, 1) = ((c.ptriad(1) * cg1) * c0) * (rint * rint);

                // The sum interaction of those at one and two thirds of it.
                const Wave third = lower(is, 3, 1);
                const Wave two_thirds = lower(is, 3, 2);
                rint = 0.F;
                if (deploc > c.depmin) {
                    tcoef(m, io, w0, two_thirds.w, third.w, wn0, two_thirds.wn, third.wn, deploc, r,
                          s);
                    rint = r / s;
                }
                t.qtri2(is, ip, 2) = ((c.ptriad(1) * cg1) * c0) * (rint * rint);
            }
        }
    } else if (c.itriad == 2 || c.itriad == 3) {
        t.qtri1.fill(0.F);
        // The scaled coupling coefficient of the interaction of k1 with k2 and
        // k3, mismatch dk, over frequency step df.
        const auto coupling = [&](float k1, float k2, float k3, float dk, float df) {
            if (c.itriad == 2) {
                // MIN(K1,K2,K3), after James Salmon. swancom4.f:3519 and 3594: minss
                // with K2 the destination and K1 the source, then minss with K3 the
                // source.
                const float km = fortran::minss(fortran::minss(k2, k1), k3);
                const float kb = c.ptriad(6) * km + c.ptriad(7);
                return (kb * df) / (dk * dk + kb * kb);
            }
            // swancom4.f:3525 and 3600: maxss, 0.1*K1 the source.
            return df / fortran::maxss(std::abs(dk), 0.1F * k1);
        };
        for (int ip = 2; ip <= mcgrd; ++ip) {
            const float deploc = dep(ip);
            dispersion(deploc);
            int j = 0;
            for (int is1 = 1; is1 <= msc; ++is1) {
                const float sig1 = spcsig(is1);
                const float k1 = k(is1);
                const float cg1 = cg(is1);
                float r = 0.F;
                float s = 0.F;

                // sig1 the sum of sig2 and sig3.
                for (int is2 = 1; is2 <= is1 - 1; ++is2) {
                    const float sig2 = spcsig(is2);
                    const float k2 = k(is2);
                    const float sig3 = sig1 - sig2;
                    ++j;
                    if (sig3 > spcsig(1)) {
                        position(j, sig3);
                    }
                    const float k3 = wavenumber(sig3, deploc);
                    const float dk = (k3 + k2) - k1;
                    const float df = (c.frintf * sig2) / c.pi2;
                    float rint = 0.F;
                    if (deploc > c.depmin) {
                        tcoef(m, io, sig1, sig2, sig3, k1, k2, k3, deploc, r, s);
                        rint = r / s;
                        t.qtri2(j, ip, 2) = r / s;
                        tcoef(m, io, sig2, sig1, -sig3, k2, k1, -k3, deploc, r, s);
                        t.qtri2(j, ip, 3) = r / s;
                        tcoef(m, io, sig3, sig1, -sig2, k3, k1, -k2, deploc, r, s);
                        t.qtri2(j, ip, 4) = r / s;
                    } else {
                        t.qtri2(j, ip, 2) = 0.F;
                        t.qtri2(j, ip, 3) = 0.F;
                        t.qtri2(j, ip, 4) = 0.F;
                    }
                    const float ft = coupling(k1, k2, k3, dk, df);
                    t.qtri2(j, ip, 1) = ((c.ptriad(1) * ft) * cg1) * rint;
                }

                // sig3 the sum of sig1 and sig2.
                for (int is2 = 1; is2 <= msc; ++is2) {
                    const float sig2 = spcsig(is2);
                    const float k2 = k(is2);
                    const float sig3 = sig1 + sig2;
                    ++j;
                    if (sig3 < spcsig(msc)) {
                        position(j, sig3);
                    }
                    const float k3 = wavenumber(sig3, deploc);
                    const float dk = (k1 + k2) - k3;
                    const float df = (c.frintf * sig2) / c.pi2;
                    float rint = 0.F;
                    if (deploc > c.depmin) {
                        tcoef(m, io, sig3, sig2, sig1, k3, k2, k1, deploc, r, s);
                        t.qtri2(j, ip, 2) = r / s;
                        tcoef(m, io, sig2, sig3, -sig1, k2, k3, -k1, deploc, r, s);
                        t.qtri2(j, ip, 3) = r / s;
                        tcoef(m, io, sig1, sig3, -sig2, k1, k3, -k2, deploc, r, s);
                        rint = r / s;
                        t.qtri2(j, ip, 4) = r / s;
                    } else {
                        t.qtri2(j, ip, 2) = 0.F;
                        t.qtri2(j, ip, 3) = 0.F;
                        t.qtri2(j, ip, 4) = 0.F;
                    }
                    const float ft = coupling(k1, k2, k3, dk, df);
                    t.qtri2(j, ip, 1) = ((c.ptriad(1) * ft) * cg1) * rint;
                }
            }
        }
    } else if (c.itriad == 5) {
        const float p = c.ptriad(2);
        t.qtri1.fill(0.F);
        for (int ip = 2; ip <= mcgrd; ++ip) {
            const float deploc = dep(ip);
            dispersion(deploc);
            int j = 0;
            for (int is1 = 1; is1 <= msc; ++is1) {
                const float sig1 = spcsig(is1);
                const float k1 = k(is1);
                const float cg1 = cg(is1);
                const int islow = t.tcoll ? is1 + 1 : 1;
                for (int is2 = islow; is2 <= msc; ++is2) {
                    const float sig2 = spcsig(is2);
                    const float k2 = k(is2);
                    const float cg2 = cg(is2);
                    const float sig3 = std::abs(sig2 - sig1);
                    ++j;
                    if (sig3 > spcsig(1)) {
                        const Position q = position(j, sig3);
                        const float k3 = (1.F - q.wis) * k(q.is3) + q.wis * k(q.is3 + 1);
                        const float km = ((k1 + k2) + k3) / 3.F;
                        float a = km * deploc;
                        float ft = 0.F;
                        if (a > 6.F) {
                            ft = 1.F / a;
                        } else {
                            a = a * a;
                            ft = 1.F /
                                 (1.F + a / (3.F + a / (5.F + a / (7.F + a / (9.F + a / 11.F)))));
                        }
                        t.qtri2(j, ip, 1) = (powi<4>(ft) * cg1) * math::pow(k1, p);
                        t.qtri2(j, ip, 2) = (powi<4>(ft) * cg2) * math::pow(k2, p);
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
