// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/leesel.hpp"

#include <string_view>

#include "command/getkar.hpp"
#include "command/ocpmix.hpp"
#include "command/putkar.hpp"
#include "command/upcase.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {
namespace {

// INDEX(set, KAR) > 0.
bool in(std::string_view set, char kar) {
    return fortran::index(set, {&kar, 1}) > 0;
}

// INDEX('123456789', KAR): the value of a digit.
int digit(char kar) {
    return fortran::index("123456789", {&kar, 1});
}

// a*b+c in 32-bit two's complement, which is what the reference computes
// when a long number overflows INTEGER.
int wrapped(int a, int b, int c = 0) {
    return static_cast<int>(static_cast<unsigned>(a) * static_cast<unsigned>(b) +
                            static_cast<unsigned>(c));
}

}  // namespace

// The labels are SWAN's.
void leesel(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    static int nrep = 1;
    constexpr char quote = '\'';
    constexpr int lineln = model::Ocpcomm1::lineln;
    constexpr std::string_view letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    constexpr std::string_view digits = "0123456789";
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;
    const auto kar = [&c1] { return c1.kar(1); };
    const auto blank_or_tab = [&c1] { return c1.kar(1) == ' ' || c1.kar(1) == c1.tabc(1); };
    const auto next = [&] { getkar(m, io); };

    int irk = 0;
    int isign1 = 0;
    int isign2 = 0;
    // SWAN also sets ISTATE to 5, 4 and 3 in an exponent and to 2 for a
    // keyword, values nothing reads, which the port leaves out.
    int istate = 0;
    int jj = 0;
    int jkar = 0;
    int num1 = 0;
    int num2 = 0;
    double rmant = 0.0;
    const auto put = [&] { putkar(m, io, c1.eltext.span(), c1.kar(1), jkar); };

    strace(m, io, ient, "LEESEL");
    if (nrep > 1) {
        nrep = nrep - 1;
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    nrep = 1;
    // DO 4: blanks ELTEXT, four characters at a time.
    c1.eltext = "";
    jkar = 1;
    c1.elint = 0;
    c1.elreal = 0.0;
    if (c1.karnr == 0) {
        goto l12;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
l10:
    if (kar() == '!' || c1.karnr > lineln) {
        if (nrep > 1) {
            goto l28;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "EOR";
        if (kar() == '!') {
            c1.karnr = lineln + 1;
        }
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 11
    if (!blank_or_tab()) {
        goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
l12:
    next();
    if (c1.eltype == "EOF") {
        c1.eltext = "STOP";
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    goto l10;  // NOLINT(cppcoreguidelines-avoid-goto)
l20:
    if (kar() != ',') {
        goto l30;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    next();
l28:
    c1.eltype = "EMPT";
    goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
l30:
    if (in(";/", kar())) {
        if (nrep > 1) {
            goto l28;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "EOR";
        next();
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 38
    if (kar() == '(') {
        goto l12;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 40: a comment, up to the next COMID.
    if (kar() == c1.comid(1)) {
        if (nrep > 1) {
            goto l28;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        do {  // 41
            next();
            if (c1.karnr > lineln) {
                goto l10;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
        } while (kar() != c1.comid(1));
        goto l12;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 50: a number.
    if (!in("+-.0123456789", kar())) {
        goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    num1 = 0;
    num2 = 0;
    isign1 = 1;
    isign2 = 1;
    istate = 10;
    irk = 0;
    rmant = 0.0;
    c1.eltype = "INT";
    if (in("+-", kar())) {
        istate = 9;
        if (kar() == '-') {
            isign1 = -1;
        }
        put();
        next();
    }
    while (in(digits, kar())) {  // 52
        irk = 1;
        istate = 8;
        num1 = wrapped(10, num1, digit(kar()));
        put();
        next();
    }
    // 54
    if (kar() == '.') {
        istate = 7;
        c1.eltype = "REAL";
        put();
        next();
    }
    // 56
    jj = -1;
    while (in(digits, kar())) {  // 57
        irk = 1;
        istate = 6;
        rmant = rmant + static_cast<double>(digit(kar())) * fortran::powi(10.0, jj);
        jj = jj - 1;
        put();
        next();
    }
    // 58: an exponent.
    if (istate >= 9 || irk == 0) {
        goto l120;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (in("DdEe^", kar())) {
        irk = 0;
        if (c1.eltype == "INT") {
            c1.eltype = "REAL";
        }
        put();
        next();
        if (in("+-", kar())) {
            if (kar() == '-') {
                isign2 = -1;
            }
            put();
            next();
        }
        while (in(digits, kar())) {  // 62
            irk = 1;
            num2 = wrapped(10, num2, digit(kar()));
            put();
            next();
        }
    }
    // 66
    if (irk == 0) {
        goto l120;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (in("+-.", kar())) {
        c1.eltype = "OTHR";
    }
    istate = 2;
    if (c4.itest >= 330) {
        io.write(c4.printf, "(1X, A4, 2I6, F12.9, 2I6)")
            << c1.eltype << isign1 << num1 << rmant << isign2 << num2;
    }
    if (c1.eltype == "REAL") {
        c1.elreal = static_cast<double>(isign1) * (static_cast<double>(num1) + rmant) *
                    fortran::powi(10.0, wrapped(isign2, num2));
    }
    if (c1.eltype == "INT") {
        c1.elint = wrapped(isign1, num1);
    }
    c1.lencst = jkar - 1;
    while (blank_or_tab()) {  // 67
        istate = 1;
        next();
    }
    // 68: a repetition count.
    if (kar() == '*') {
        if (c1.eltype == "INT" && c1.elint > 0) {
            nrep = c1.elint;
            c1.elint = 0;
            next();
            goto l10;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        msgerr(m, io, 2, "Wrong repetition factor");
        next();
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 69
    if (kar() == ',') {
        next();
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (istate == 1 || in(" ;", kar()) || kar() == c1.tabc(1)) {
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    goto l120;  // NOLINT(cppcoreguidelines-avoid-goto)
l80:
    // A quoted string, in which two quotes stand for one.
    if (kar() == quote) {
        c1.eltype = "CHAR";
        c1.lencst = 0;
        jj = 1;
        for (;;) {
            next();  // 82
            if (c1.karnr > lineln) {
                goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
            if (kar() == quote) {
                next();
                if (kar() != quote) {
                    break;
                }
            }
            c1.eltext(jj) = kar();  // 84
            c1.lencst = jj;
            jj = jj + 1;
        }
        while (blank_or_tab()) {  // 88
            next();  // 87
        }
        if (kar() == ',') {
            next();
        }
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 90: a keyword.
    upcase(m, io, c1.kar.span());
    if (in(letters, kar())) {
        if (nrep > 1) {
            goto l28;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "KEY";
        jj = 1;
        do {
            c1.eltext(jj) = kar();  // 92
            c1.lencst = jj;
            next();
            upcase(m, io, c1.kar.span());
            jj = jj + 1;
        } while (in(letters, kar()) || in("0123456789-_.", kar()));
        c1.keywrd = c1.eltext.substr(1, 8);
        while (blank_or_tab()) {  // 94
            next();
        }
        if (in("=:", kar())) {  // 96
            next();
        }
        goto l190;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // 100: the command continues on the next line.
    if (!in("_&", kar())) {
        goto l120;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (nrep > 1) {
        goto l28;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    c1.karnr = 0;  // 110
    goto l12;  // NOLINT(cppcoreguidelines-avoid-goto)
l120:
    c1.eltype = "OTHR";
    do {
        c1.eltext(jkar) = kar();  // 122
        c1.lencst = jkar;
        jkar = jkar + 1;
        next();
    } while (!in(" ,;", kar()) && kar() != c1.tabc(1));
    next();  // 126
l190:
    if (c4.itest >= 120) {
        io.write(c4.prtest, "(' test LEESEL: ', A1, 1X, I4, 1X, A4, D12.4, 2I6, 2X, A)")
            << c1.kar << c1.karnr << c1.eltype << c1.elreal << c1.elint << nrep
            << c1.eltext.substr(1, c1.lencst);
    }
}

}  // namespace barracuda::swan
