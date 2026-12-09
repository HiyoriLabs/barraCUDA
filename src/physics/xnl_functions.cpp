// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from mod_xnl4v5.f90: the functions of MODULE M_XNLDATA, X_COSK,
// X_CPLE, X_FLOCUS, X_JACOBIAN, X_DISPER, X_LOCUS1, X_LOCUS2, XC_HH with
// TANZ and COSZ, and XC_WEBB.

#include <cmath>

#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"

namespace barracuda::swan {

float x_cosk(const model::Modules& m, float k) {
    const auto& x = m.m_xnldata;
    // SWAN leaves the result undefined for IQ_DISP other than 1 and 2, which
    // Q_CHKCONFIG refuses, and returns what a register holds; zero here.
    float result = 0.F;
    switch (x.iq_disp) {
        case 1: {
            // Deep water.
            const float qq = x.q / math::sqrt(x.q_grav);
            result = ((fortran::powi<4>(qq + math::sqrt(k)) - (k * k)) - (x.pmag * x.pmag)) /
                     ((2.F * k) * x.pmag);
            break;
        }
        case 2: {
            // Finite depth.
            const float wk = x.q + x_disper(m, k, x.q_depth);
            const float kz = z_wnumb(wk, x.q_depth, x.q_grav);
            result = (((kz * kz) - (k * k)) - (x.pmag * x.pmag)) / ((2.F * k) * x.pmag);
            break;
        }
        default:
            break;
    }

    // mod_xnl4v5.f90:7838: maxss, -1. the source; 7839: minss, 1. the source.
    result = fortran::maxss(result, -1.F);
    result = fortran::minss(result, 1.F);
    return result;
}

float x_cple(float k1x, float k1y, float k2x, float k2y, float k3x, float k3y, float k4x, float k4y,
             int iq_cple, float depth, float grav) {
    // SWAN leaves the result undefined for IQ_CPLE 3 and 4, which only
    // xnl4v5.cfg can select, and returns what a register holds; zero here.
    float result = 0.F;
    if (iq_cple < 1 || iq_cple > 4) {
        return result;
    }

    switch (iq_cple) {
        case 1:
            // Deep water coupling coefficient of Webb.
            result = xc_webb(k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y, grav);
            break;
        case 2:
            // Finite depth coupling coefficient of Herterich and Hasselmann,
            // as Resio and Tracy's program SB5 implements it.
            result = xc_hh(k4x, k4y, k3x, k3y, k2x, k2y, k1x, k1y, depth);
            break;
        default:
            break;
    }
    return result;
}

float x_flocus(const model::Modules& m, float kxx, float kyy) {
    const auto& x = m.m_xnldata;
    const float sqrtg = m.m_constants.sqrtg;
    float z = 0.F;
    // W2 and W4 are DOUBLE PRECISION.
    switch (x.iq_disp) {
        case 1: {
            const auto w2 =
                static_cast<double>(sqrtg * math::pow((kxx * kxx) + (kyy * kyy), 0.25F));
            const auto w4 = static_cast<double>(
                sqrtg *
                math::pow(((kxx + x.px) * (kxx + x.px)) + ((kyy + x.py) * (kyy + x.py)), 0.25F));
            z = static_cast<float>((static_cast<double>(x.q) + w2) - w4);
            break;
        }
        case 2: {
            const float k2m = math::sqrt((kxx * kxx) + (kyy * kyy));
            const float k4m =
                math::sqrt(((kxx + x.px) * (kxx + x.px)) + ((kyy + x.py) * (kyy + x.py)));
            const auto w2 = static_cast<double>(x_disper(m, k2m, x.q_depth));
            const auto w4 = static_cast<double>(x_disper(m, k4m, x.q_depth));
            z = static_cast<float>((static_cast<double>(x.q) + w2) - w4);
            break;
        }
        default:
            z = -1.F;
            break;
    }
    return z;
}

float x_jacobian(const model::Modules& m, float x2, float y2, float x4, float y4) {
    const auto& x = m.m_xnldata;
    const float k2m = math::sqrt((x2 * x2) + (y2 * y2));
    const float k4m = math::sqrt((x4 * x4) + (y4 * y4));

    const float ang2 = math::atan2(x2, y2);
    const float ang4 = math::atan2(x4, y4);

    const float sig2 = math::sqrt((x.q_grav * k2m) * math::tanh(k2m * x.q_depth));
    const float sig4 = math::sqrt((x.q_grav * k4m) * math::tanh(k4m * x.q_depth));

    const float k2md = k2m * x.q_depth;
    const float k4md = k4m * x.q_depth;

    float cg2 = 0.F;
    if (k2md > 20.F) {
        cg2 = (0.5F * x.q_grav) / sig2;
    } else {
        cg2 = (sig2 / k2m) * (0.5F + (k2md / math::sinh(2.F * k2md)));
    }

    float cg4 = 0.F;
    if (k4md > 20.F) {
        cg4 = (0.5F * x.q_grav) / sig4;
    } else {
        cg4 = (sig4 / k4m) * (0.5F + (k4md / math::sinh(2.F * k4md)));
    }

    // |cg2 - cg4|, from its components since 15/12/2011.
    const float cg2x = cg2 * math::cos(ang2);
    const float cg2y = cg2 * math::sin(ang2);
    const float cg4x = cg4 * math::cos(ang4);
    const float cg4y = cg4 * math::sin(ang4);
    return math::sqrt(((cg2x - cg4x) * (cg2x - cg4x)) + ((cg2y - cg4y) * (cg2y - cg4y)));
}

float x_disper(const model::Modules& m, float k, float d) {
    const auto& x = m.m_xnldata;
    const float kd = k * d;
    int id = x.iq_disp;

    if (kd > 20.F) {
        id = 1;
    }

    switch (id) {
        case 1:
            // Deep water, w^2 = g k.
            return math::sqrt(x.q_grav * k);
        case 2:
            // Finite depth, w^2 = g k tanh(k d).
            return math::sqrt((x.q_grav * k) * math::tanh(k * d));
        default:
            return -1.F;
    }
}

float x_locus1(const model::Modules& m, float k2) {
    const auto& x = m.m_xnldata;
    const float sqrtg = m.m_constants.sqrtg;
    float z = 0.F;
    switch (x.iq_disp) {
        case 1: {
            const float w2 = sqrtg * math::sqrt(k2);
            const float w4 = sqrtg * math::sqrt(std::abs(-x.pmag + k2));
            z = (x.q + w2) - w4;
            break;
        }
        case 2: {
            const float k4 = std::abs(-x.pmag + k2);
            const float w2 = x_disper(m, k2, x.q_depth);
            const float w4 = x_disper(m, k4, x.q_depth);
            z = (x.q + w2) - w4;
            break;
        }
        default:
            z = -1.F;
            break;
    }
    return z;
}

float x_locus2(const model::Modules& m, float lambda) {
    const auto& x = m.m_xnldata;
    const float sqrtg = m.m_constants.sqrtg;
    const float kk2x = x.kmidx - (lambda * x.py);
    const float kk2y = x.kmidy + (lambda * x.px);
    const float kk2m = math::sqrt((kk2x * kk2x) + (kk2y * kk2y));

    const float kk4x = kk2x + x.px;
    const float kk4y = kk2y + x.py;
    const float kk4m = math::sqrt((kk4x * kk4x) + (kk4y * kk4y));

    float z = 0.F;
    switch (x.iq_disp) {
        case 1: {
            const float w2 = sqrtg * math::sqrt(kk2m);
            const float w4 = sqrtg * math::sqrt(kk4m);
            z = (x.q + w2) - w4;
            break;
        }
        case 2: {
            const float w2 = x_disper(m, kk2m, x.q_depth);
            const float w4 = x_disper(m, kk4m, x.q_depth);
            z = (x.q + w2) - w4;
            break;
        }
        default:
            z = -1.F;
            break;
    }
    return z;
}

float tanz(float x) {
    if (x > 20.F) {
        x = 25.F;
    }
    return math::tanh(x);
}

float cosz(float x) {
    if (x > 20.F) {
        x = 25.F;
    }
    return math::cosh(x);
}

float xc_hh(float w1x0, float w1y0, float w2x0, float w2y0, float w3x0, float w3y0, float /*z4x*/,
            float /*z4y*/, float h) {
    // SWAN assigns Z4X and Z4Y to themselves, and also sums the terms T1 to
    // T5 and Z1 to Z5 of each part in locals that nothing reads.
    const float pi4 = 0.785398163F;
    const float eps = 1.e-20F;
    const float g = 9.81F;
    const float gsq = g * g;

    // The coupling coefficient in shallow water of k1, k2 and k3.
    float k1x0 = w1x0;
    float k1y0 = w1y0;
    float k2x0 = w2x0;
    float k2y0 = w2y0;
    float k3x0 = w3x0;
    float k3y0 = w3y0;

    float om1 = 0.F;
    float om2 = 0.F;
    float om3 = 0.F;

    // One of the three parts, with the signs s1, s2 and s3 of the wave
    // numbers. Only the first adds EPS to T1's denominator.
    const auto part = [&](float s1, float s2, float s3, bool first) {
        const float k1x = s1 * k1x0;
        const float k1y = s1 * k1y0;
        const float k2x = s2 * k2x0;
        const float k2y = s2 * k2y0;
        const float k3x = s3 * k3x0;
        const float k3y = s3 * k3y0;

        const float k1 = math::sqrt((k1x * k1x) + (k1y * k1y));
        const float k2 = math::sqrt((k2x * k2x) + (k2y * k2y));
        const float k3 = math::sqrt((k3x * k3x) + (k3y * k3y));

        const float tnz1 = tanz(k1 * h);
        const float tnz2 = tanz(k2 * h);
        const float tnz3 = tanz(k3 * h);
        const float csz1 = cosz(k1 * h);
        const float csz2 = cosz(k2 * h);
        const float csz3 = cosz(k3 * h);
        om1 = math::sqrt((g * k1) * tnz1);
        om2 = math::sqrt((g * k2) * tnz2);
        om3 = math::sqrt((g * k3) * tnz3);

        const float som1 = s1 * om1;
        const float som2 = s2 * om2;
        const float som3 = s3 * om3;
        const float dot23 = (k2x * k3x) + (k2y * k3y);

        const float k23x = k2x + k3x;
        const float k23y = k2y + k3y;
        const float k23 = math::sqrt((k23x * k23x) + (k23y * k23y));
        const float tnz23 = tanz(k23 * h);
        const float csz23 = cosz(k23 * h);

        const float omsq23 = (g * k23) * tnz23;
        const float dot123 = (k1x * k23x) + (k1y * k23y);

        // The "i**2" factor is included in this term.
        const float di =
            (-((som2 + som3) * ((((k2 * k3) * tnz2) * tnz3) - dot23))) +
            (0.5F * (((som2 * (k3 * k3)) / (csz3 * csz3)) + ((som3 * (k2 * k2)) / (csz2 * csz2))));

        const float e =
            (0.5F / g) *
            (dot23 - (((som2 * som3) / gsq) * (((om2 * om2) + (om3 * om3)) + (som2 * som3))));

        const float p1 = (2.F * ((som1 + som2) + som3)) * ((((om1 * om1) * omsq23) / gsq) - dot123);

        const float p2 = -((som1 * (k23 * k23)) / (csz23 * csz23));

        const float p3 = -(((som2 + som3) * (k1 * k1)) / (csz1 * csz1));

        const float s23 = som2 + som3;
        const float t1 = first ? (di / ((omsq23 - (s23 * s23)) + eps)) * ((p1 + p2) + p3)
                               : (di / (omsq23 - (s23 * s23))) * ((p1 + p2) + p3);

        const float t2 = -(((di * som1) / gsq) * ((om1 * om1) + omsq23));

        const float p4 = (g * (k1 * k1)) / (csz1 * csz1);

        const float t3 = e * ((((fortran::powi<3>(som1) * (som2 + som3)) / g) - (g * dot123)) - p4);

        const float t4 = (((0.5F * som1) / gsq) * dot23) *
                         ((((som1 + som2) + som3) * ((om2 * om2) + (om3 * om3))) +
                          ((som2 * som3) * (som2 + som3)));

        const float t5 =
            (-(((((0.5F * som1) * (om2 * om2)) * (k3 * k3)) / gsq) *
               ((som1 + som2) + (2.F * som3)))) -
            (((((0.5F * som1) * (om3 * om3)) * (k2 * k2)) / gsq) * ((som1 + (2.F * som2)) + som3));

        return (((t1 + t2) + t3) + t4) + t5;
    };

    // Rotates k1, k2 and k3 by one place.
    const auto rotate = [&] {
        const float k1zx = k1x0;
        const float k1zy = k1y0;
        k1x0 = k2x0;
        k1y0 = k2y0;
        k2x0 = k3x0;
        k2y0 = k3y0;
        k3x0 = k1zx;
        k3y0 = k1zy;
    };

    const float scpl1 = part(1.F, 1.F, -1.F, true);
    rotate();
    const float scpl2 = part(1.F, -1.F, 1.F, false);
    rotate();
    const float scpl3 = part(-1.F, 1.F, 1.F, false);

    const float stot = (scpl1 + scpl2) + scpl3;
    const float om4 = (om2 + om3) - om1;
    // EPS added by G. van Vledder.
    const float dsq = (((stot * stot) * pi4) * gsq) / ((((om1 * om2) * om3) * om4) + eps);

    // A possible bug fixed in SWAN: the factor g^2.
    return dsq * gsq;
}

float xc_webb(float k1x, float k1y, float k2x, float k2y, float k3x, float k3y, float k4x,
              float k4y, float grav) {
    const float pi = 4.F * math::atan(1.F);
    const float pi4 = 0.25F * pi;

    const float eps = 1.0e-30F;

    const float k1 = math::sqrt((k1x * k1x) + (k1y * k1y));
    const float k2 = math::sqrt((k2x * k2x) + (k2y * k2y));
    const float k3 = math::sqrt((k3x * k3x) + (k3y * k3y));
    const float k4 = math::sqrt((k4x * k4x) + (k4y * k4y));

    const float w1 = math::sqrt(k1);
    const float w2 = math::sqrt(k2);
    const float w3 = math::sqrt(k3);
    const float w4 = math::sqrt(k4);

    const float dot12 = (k1x * k2x) + (k1y * k2y);
    const float dot13 = (k1x * k3x) + (k1y * k3y);
    const float dot14 = (k1x * k4x) + (k1y * k4y);
    const float dot23 = (k2x * k3x) + (k2y * k3y);
    const float dot24 = (k2x * k4x) + (k2y * k4y);
    const float dot34 = (k3x * k4x) + (k3y * k4y);

    // The WSQ... are DOUBLE PRECISION.
    const auto wsqp12 =
        static_cast<double>(math::sqrt(((k1x + k2x) * (k1x + k2x)) + ((k1y + k2y) * (k1y + k2y))));
    const auto wsq12 = static_cast<double>((w1 + w2) * (w1 + w2));
    const auto wsqm13 =
        static_cast<double>(math::sqrt(((k1x - k3x) * (k1x - k3x)) + ((k1y - k3y) * (k1y - k3y))));
    const auto wsq13 = static_cast<double>((w1 - w3) * (w1 - w3));
    const auto wsqm14 =
        static_cast<double>(math::sqrt(((k1x - k4x) * (k1x - k4x)) + ((k1y - k4y) * (k1y - k4y))));
    const auto wsq14 = static_cast<double>((w1 - w4) * (w1 - w4));
    const auto z12 = static_cast<float>(wsqp12 - wsq12);
    const auto z13 = static_cast<float>(wsqm13 - wsq13);
    const auto z14 = static_cast<float>(wsqm14 - wsq14);
    auto z = static_cast<float>(((2. * wsq12) * static_cast<double>((k1 * k2) - dot12)) *
                                static_cast<double>((k3 * k4) - dot34));
    const float p1 = z / (z12 + eps);
    z = static_cast<float>(((2. * wsq13) * static_cast<double>((k1 * k3) + dot13)) *
                           static_cast<double>((k2 * k4) + dot24));
    const float p2 = z / (z13 + eps);
    z = static_cast<float>(((2. * wsq14) * static_cast<double>((k1 * k4) + dot14)) *
                           static_cast<double>((k2 * k3) + dot23));
    const float p3 = z / (z14 + eps);
    const float p4 = 0.5F * (((dot12 * dot34) + (dot13 * dot24)) + (dot14 * dot23));
    const auto p5 =
        static_cast<float>((static_cast<double>(0.25F * (dot13 + dot24)) * wsq13) * wsq13);
    const auto p6 =
        static_cast<float>(-((static_cast<double>(0.25F * (dot12 + dot34)) * wsq12) * wsq12));
    const auto p7 =
        static_cast<float>((static_cast<double>(0.25F * (dot14 + dot23)) * wsq14) * wsq14);
    const float p8 = (((2.5F * k1) * k2) * k3) * k4;
    const auto p9 =
        static_cast<float>(((wsq12 * wsq13) * wsq14) * static_cast<double>(((k1 + k2) + k3) + k4));

    const float dwebb = (((((((p1 + p2) + p3) + p4) + p5) + p6) + p7) + p8) + p9;
    return ((((grav * grav) * pi4) * dwebb) * dwebb) / ((((w1 * w2) * w3) * w4) + eps);
}

}  // namespace barracuda::swan
