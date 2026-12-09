// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The multiple DIA's coefficients for the CUDA backend (mdia.hpp).

#include "backend/cuda/mdia.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/fac4ww.hpp"

namespace barracuda::backend::cuda {

namespace {

// Whether FAC4WW's conversion of v to INTEGER is defined: v finite, and
// within INTEGER's range once truncated.
bool converts(float v) {
    return v >= -0x1p31F && v < 0x1p31F;
}

// Whether v lies strictly within INTEGER's range, so that the loops that run
// to it end.
bool fits(long long v) {
    return v > std::numeric_limits<int>::min() && v < std::numeric_limits<int>::max();
}

// Whether FAC4WW's formulas are defined for PQUAD(1) lambda on the
// frequencies spcsig and the directions of c: the arguments of its ACOS and
// ASIN within [-1,1], the values it converts to INTEGER finite and within
// INTEGER's range, and the bounds it adds up from them within that range too.
// FAC4WW's own expressions, in its order, up to where it converts them; the
// caller checks that SPCSIG holds the two frequencies of XIS.
bool in_domain(const model::Swcomm3& c, const fortran::ArrayView<const float, 1>& spcsig,
               float lambda) {
    const int msc2 = static_cast<int>(static_cast<float>(c.msc) / 2.0F);
    const int msc1 = msc2 - 1;
    const float xis = spcsig(msc2) / spcsig(msc1);
    const float lamm2 = (1.F - lambda) * (1.F - lambda);
    const float lamp2 = (1.F + lambda) * (1.F + lambda);
    const float cos3 = ((lamm2 * lamm2 + 4.F) - lamp2 * lamp2) / (4.F * lamm2);
    if (!(cos3 >= -1.F && cos3 <= 1.F)) {
        return false;
    }
    const float delth3 = math::acos(cos3);
    const float aux1 = math::sin(delth3);
    const float sin4 = -((aux1 * lamm2) / lamp2);
    if (!(sin4 >= -1.F && sin4 <= 1.F)) {
        return false;
    }
    const float delth4 = math::asin(sin4);
    const float cidp = std::abs(delth4 / c.ddir);
    const float cidm = std::abs(delth3 / c.ddir);
    const float xisln = math::log(xis);
    const float csp = math::log(1.F + lambda) / xisln;
    const float csm = math::log(1.F - lambda) / xisln;
    if (!converts(cidp) || !converts(cidm) || !converts(csp) || !converts(csm)) {
        return false;
    }
    const long long idp1 = static_cast<long long>(static_cast<int>(cidp)) + 1;
    const long long idm1 = static_cast<long long>(static_cast<int>(cidm)) + 1;
    const long long isp1 = static_cast<long long>(static_cast<int>(csp)) + 1;
    const long long ism1 = static_cast<long long>(static_cast<int>(csm)) - 1;
    const long long reach = std::max(idm1, idp1);
    const long long islow = 1 + ism1;
    const long long ishgh = c.msc + isp1 - ism1;
    const long long ischg = c.msc - ism1;
    const long long idlow = 1 - c.mdc - reach;
    const long long idhgh = 2LL * c.mdc + reach;
    return fits(idp1) && fits(idm1) && fits(isp1) && fits(ism1) && fits(islow) && fits(ishgh) &&
           fits(ischg) && fits(idlow) && fits(idhgh) && fits(ishgh - islow + 1) &&
           fits(idhgh - idlow + 1);
}

// Whether SWSNL4 reads and writes its work arrays UE, SA1, SA2 and SFNL, and
// AF11, only within the frequencies MSC4MI:MSC4MA, over which SWAN allocates
// them: the frequencies of each of its loops, shifted by each offset it adds
// to them. Its directions stay within MDC4MI:MDC4MA.
bool frequencies_inside(const DiaCoefficients& d, int msc) {
    const int isp = d.wwint(5);
    const int isp1 = d.wwint(6);
    const int ism = d.wwint(7);
    const int ism1 = d.wwint(8);
    const int ishgh = d.wwint(10);
    const int isclw = d.wwint(11);
    const int ischg = d.wwint(12);
    const auto inside = [&d](int first, int last, std::initializer_list<int> offsets) {
        return first > last || std::all_of(offsets.begin(), offsets.end(), [&](int offset) {
                   return static_cast<long long>(first) + offset >= d.msc4mi &&
                          static_cast<long long>(last) + offset <= d.msc4ma;
               });
    };
    // UE from AC2 and SFNL from SA1 and SA2, at and below each frequency; the
    // tail of UE beyond MSC, each frequency from the one below; and the
    // interactions, with AF11, at and above each frequency, which the fold
    // copies.
    return inside(1, msc, {0, -isp1, -isp, -ism1, -ism}) && inside(msc + 1, ishgh, {0, -1}) &&
           inside(isclw, ischg, {0, isp1, isp, ism1, ism});
}

}  // namespace

MdiaCoefficients mdia_coefficients(const model::Modules& m) {
    const model::Swcomm3& c3 = m.swcomm3;
    const model::MSnl4& snl4 = m.m_snl4;
    // FAC4WW's XIS is the ratio of the frequencies MSC/2 and the one below.
    if (static_cast<int>(static_cast<float>(c3.msc) / 2.0F) < 2) {
        return {{},
                "multiple DIA (QUAD 4) with fewer than 4 frequencies, where FAC4WW reads "
                "outside SPCSIG"};
    }
    const fortran::ArrayView<const float, 1> spcsig(m.m_genarr.spcsig.data(), {c3.msc});
    for (int idia = 1; idia <= snl4.mdia; ++idia) {
        if (!in_domain(c3, spcsig, snl4.lambda(idia))) {
            return {{},
                    "multiple DIA (QUAD 4) with a lambda outside the domain of FAC4WW's "
                    "formulas on these frequencies and directions"};
        }
    }

    // The module state that FAC4WW reads and writes: SWCOMM3, and AF11, which
    // it allocates again. TRACE and TEST stay off in the copy, so FAC4WW
    // writes nothing to io.
    const auto copy = std::make_unique<model::Modules>();
    copy->swcomm3 = c3;
    fortran::Io io;
    MdiaCoefficients mdia;
    for (int idia = 1; idia <= snl4.mdia; ++idia) {
        copy->swcomm3.pquad(1) = snl4.lambda(idia);
        DiaCoefficients& d = mdia.sets.emplace_back();
        swan::fac4ww(*copy, io, d.xis, d.snlc1, d.dal1, d.dal2, d.dal3, spcsig.data(),
                     d.wwint.data(), d.wwawg.data(), d.wwswg.data());
        const model::Swcomm3& c = copy->swcomm3;
        d.msc4mi = c.msc4mi;
        d.msc4ma = c.msc4ma;
        d.mdc4mi = c.mdc4mi;
        d.mdc4ma = c.mdc4ma;
        const fortran::Array<float, 1>& af11 = copy->m_snl4.af11;
        d.af11.assign(af11.data(), af11.data() + af11.size());
        // SWSNL4 reads AC2 over the directions 1 to MDC widened on each side
        // by the furthest an interaction of the lambda reaches, MAX(IDM1,IDP1)
        // (RANGE4), wrapped once by MOD: where that is more than MDC, at
        // directions 0 and below, outside AC2, unless MOD wraps every
        // direction to a single one.
        if (c3.mdc > 1 && std::max(d.wwint(4), d.wwint(2)) > c3.mdc) {
            return {{},
                    "multiple DIA (QUAD 4) with a lambda whose interactions reach more "
                    "than MDC directions away, where SWSNL4 reads outside AC2"};
        }
        if (!frequencies_inside(d, c3.msc)) {
            return {{},
                    "multiple DIA (QUAD 4) with a lambda for which SWSNL4 reads its work "
                    "arrays outside their frequencies"};
        }
    }
    return mdia;
}

}  // namespace barracuda::backend::cuda
