// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swrmat.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "output/substring.hpp"

namespace barracuda::swan {

void swrmat(model::Modules& m, fortran::Io& io, int mrows, int ncols, std::string_view matnam,
            const float* rdata_, int ioutma, int& irec, int idla, float dumval) {
    constexpr int datasize = 4;
    constexpr int headersize = 128;
    constexpr int blocksize = 8;
    constexpr int mchar = 1;
    constexpr int mint32 = 5;
    constexpr int msingle = 7;
    static int irecs = 0;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWRMAT");
    }
    const fortran::ArrayView<const float, 1> rdata(rdata_,
                                                   {fortran::Bounds(1, fortran::kAssumedSize)});
    const auto& c2 = m.ocpcomm2;

    int ios = 0;
    constexpr int nanval = (255 * 8388608) + 1;  // 255 * 2**23 + 1
    const std::size_t last = matnam.find_last_not_of(' ');
    const int namlen = last == std::string_view::npos ? 0 : static_cast<int>(last) + 1;
    const int ntot = mrows * ncols;

    fortran::Character<headersize> header;
    fortran::write_internal(header.span(), "(6A)")
        << "Data produced by SWAN version " << c2.vertxt.trimmed()
        << "; project: " << c2.projid.trimmed() << "; run number: " << c2.projnr;
    assign(header.span(117, 124), " ");
    assign(header.span(125, 126), std::string_view("\0\1", 2));
    {
        // INT(19785,KIND=2) under A: the integer's two bytes, as they lie in
        // memory ("IM" on a little-endian machine).
        const auto endian = static_cast<std::int16_t>(19785);
        std::array<char, sizeof endian> bytes{};
        std::memcpy(bytes.data(), &endian, sizeof endian);
        fortran::write_internal(header.span(127, 128), "(A)")
            << std::string_view(bytes.data(), bytes.size());
    }

    // WRITE (IOUTMA, REC=IREC, IOSTAT=IOS) item, unless a write failed.
    const auto put = [&](const auto& item) {
        if (ios == 0) {
            auto transfer = io.write_unformatted(ioutma, fortran::kIostat, irec);
            transfer << item;
            ios = transfer.finish();
        }
    };

    if (irec == 1) {
        for (int i = 1; i <= headersize / datasize; ++i) {
            const int j = (datasize * (i - 1)) + 1;
            put(header.substr(j, j + datasize - 1));
            irec = irec + 1;
        }
    }
    put(14);  // Matlab array
    irec = irec + 1;
    irecs = irec;
    put(0);
    irec = irec + 1;
    put(mint32);
    irec = irec + 1;
    put(2 * datasize);
    irec = irec + 1;
    put(7);  // single precision array
    irec = irec + 1;
    put(0);
    irec = irec + 1;
    if (fortran::mod(2, blocksize / datasize) != 0) {
        put(0);
        irec = irec + 1;
    }
    put(mint32);
    irec = irec + 1;
    put(2 * datasize);
    irec = irec + 1;
    put(mrows);
    irec = irec + 1;
    put(ncols);
    irec = irec + 1;
    if (fortran::mod(2, blocksize / datasize) != 0) {
        put(0);
        irec = irec + 1;
    }
    put(mchar);
    irec = irec + 1;
    put(namlen);
    irec = irec + 1;
    fortran::Character<blocksize> ctmp;
    int i = 1;
    for (;;) {
        assign(ctmp.span(1, 8), " ");
        if (i > namlen) {
            break;
        }
        const auto from = static_cast<std::size_t>(i) - 1;
        if (i + blocksize <= namlen) {
            assign(ctmp.span(1, 8), matnam.substr(from, static_cast<std::size_t>(blocksize)));
        } else {
            const int count = namlen - i + 1;
            assign(ctmp.span(1, count), matnam.substr(from, static_cast<std::size_t>(count)));
        }
        put(ctmp.substr(1, 4));
        irec = irec + 1;
        put(ctmp.substr(5, 8));
        i = i + blocksize;
        irec = irec + 1;
    }
    put(msingle);
    irec = irec + 1;
    put(ntot * datasize);
    irec = irec + 1;
    for (int mm = 1; mm <= ncols; ++mm) {
        for (int nn = 1; nn <= mrows; ++nn) {
            int j = 0;
            if (idla == 1) {
                j = ((mrows - nn) * ncols) + mm;
            } else {
                j = ((nn - 1) * ncols) + mm;
            }
            if (rdata(j) != dumval) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
                io.write_unformatted(ioutma, {}, irec) << rdata(j);
            } else if (!(dumval != 0.F)) {
                io.write_unformatted(ioutma, {}, irec) << rdata(j);
            } else {
                io.write_unformatted(ioutma, {}, irec) << nanval;
            }
            irec = irec + 1;
        }
    }
    if (fortran::mod(ntot, blocksize / datasize) != 0) {
        put(0.F);
        irec = irec + 1;
    }
    if (ios == 0) {
        auto transfer = io.write_unformatted(ioutma, fortran::kIostat, irecs);
        transfer << (((irec - irecs) - 1) * datasize);
        ios = transfer.finish();
    }
    if (ios != 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(A,I5)")
            << "Error while writing binary MAT-file - IOSTAT number is " << ios;
        msgerr(m, io, 4, msgstr.trimmed());
        return;
    }
}

}  // namespace barracuda::swan
