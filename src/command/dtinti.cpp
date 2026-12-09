// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/dtinti.hpp"

#include <array>
#include <cstddef>

namespace barracuda::swan {

void dtinti(const model::Modules& m, double timesc, std::span<int, 6> inttim) {
    static constexpr int idayyr = 365;
    static constexpr int ifour = 4 * idayyr + 1;
    static constexpr int idycen = 25 * ifour - 1;
    static constexpr int idymil = 4 * idycen + 1;
    static constexpr std::array<int, 12> idymon = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    // SWAN's 0.4 is a default REAL constant.
    static constexpr double tenths = static_cast<double>(0.4F);

    int nday = static_cast<int>((timesc + tenths) / (24 * 3600));
    double tt = 0.;
    for (;;) {
        tt = timesc - static_cast<double>(nday) * 24. * 3600.;
        if (!(tt < -tenths)) {
            break;
        }
        nday -= 1;
    }
    const int nowday = m.ocpcomm1.refday + nday;
    int icnt = 0;
    int idynow = nowday - 1;
    const int imil = idynow / idymil;
    idynow -= imil * idymil;
    if (idynow == 0) {
        icnt += 1;
    }
    const int icen = idynow / idycen;
    idynow -= icen * idycen;
    if (idynow == 0) {
        icnt += 1;
    }
    const int i4 = idynow / ifour;
    idynow -= i4 * ifour;
    if (idynow == 0) {
        icnt += 1;
    }
    int iyr = 0;
    if (idynow >= 366) {
        idynow -= 366;
        iyr = idynow / idayyr;
        idynow -= iyr * idayyr;
        iyr += 1;
    }
    int iyear = 400 * imil + 100 * icen + 4 * i4 + iyr;
    if (iyear % 100 != 0 || iyear % 400 == 0) {
        idynow += 1;
    }
    const bool leapyr = (iyear % 4 == 0 && iyear % 100 != 0) || iyear % 400 == 0;
    // The month: 13 if the days outlast December, as the DO loop leaves IMN.
    int imn = 1;
    for (; imn <= 12; ++imn) {
        int idymn = idymon[static_cast<std::size_t>(imn - 1)];
        if (leapyr && imn == 2) {
            idymn += 1;
        }
        if (idynow <= idymn) {
            break;
        }
        idynow -= idymn;
    }
    if (icnt == 2) {
        iyear -= 1;
        imn = 12;
        idynow = 31;
    }
    inttim[1] = imn;
    inttim[2] = idynow;
    inttim[0] = iyear;
    inttim[3] = static_cast<int>(tt / 3600.);
    tt -= 3600. * static_cast<double>(inttim[3]);
    inttim[4] = static_cast<int>(tt / 60.);
    tt -= 60. * static_cast<double>(inttim[4]);
    inttim[5] = static_cast<int>(tt);
}

}  // namespace barracuda::swan
