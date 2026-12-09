// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "boundary/rbfile.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>

#include "boundary/respec.hpp"
#include "command/copych.hpp"
#include "command/dtreti.hpp"
#include "command/lsplit.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/sshape.hpp"
#include "service/sintrp.hpp"

namespace barracuda::swan {
namespace {

// Where a READ with END= and ERR= goes on.
enum class Status : std::uint8_t { kOk, kEnd, kError };

constexpr fortran::Handles kEndAndError{.end = true, .error = true};

Status status(fortran::Transfer& read) {
    const int iostat = read.finish();
    if (iostat < 0) {
        return Status::kEnd;
    }
    return iostat > 0 ? Status::kError : Status::kOk;
}

// FORMAT 901, a point line of a WAVEWATCH III spectral file.
constexpr const char* kPointLine = "(1X,A10,1X,2F7.2,F10.1,2(F7.2,F6.1))";

}  // namespace

void rbfile(model::Modules& m, fortran::Io& io, const float* spcsig_, const float* spcdir_,
            int* bfiled_, int* bsploc_, float* bspdir_, float* bspfrq_, float* bspecs_,
            const int* /*xytst_*/) {
    static int ient = 0;
    static int count_it = 0;
    strace(m, io, ient, "RBFILE");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    const double& timco = m.timecomm.timco;
    auto& filenm = m.ocpcomm2.filenm;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<int, 1> bfiled(bfiled_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<int, 1> bsploc(bsploc_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<float, 4> bspecs(bspecs_, {mdc, msc, c2.nbspec, 2});

    if (bfiled(1) == -1) {
        return;
    }
    const bool nstatf = bfiled(1) > 0;
    int ierr = 0;
    fortran::Character<4> btype;
    int lenarr = 1;
    copych(m, io, btype.span(), 'F', std::span<int>(&bfiled(7), 1), lenarr, ierr);
    const bool unform = btype == "WAMW" || btype == "WAMC" || btype == "WW3U";
    if (bfiled(2) < 0) {
        count_it = 0;
    }
    const int dorder = bfiled(9);
    double timf1 = static_cast<double>(bfiled(2));
    double timf2 = static_cast<double>(bfiled(3));
    if (c4.itest >= 120) {
        io.write(c4.printf, "(' Boundary', I2, 2X, A, ' times: ', 3F10.1)")
            << bfiled(1) << btype << timf1 << timf2 << timco;
    }
    fortran::Array<float, 2> spaux({mdc, msc});

    // -finit-local-zero starts CDATE and TIMSTR as NUL bytes, which LEN_TRIM
    // counts: past a date of fewer than 14 characters, CDATE stays NUL.
    fortran::Character<14> cdate;
    fortran::Character<20> timstr;
    fortran::Character<80> hedlin = "";
    std::array<fortran::Character<18>, 5> datitm{};
    int ndsl = 0;
    int ndsd = 0;
    const auto heading = [&]() -> Status {
        fortran::Transfer read = io.read(ndsd, "(A)", kEndAndError);
        read >> hedlin;
        return status(read);
    };
    const auto skip = [&]() -> Status {
        fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
        return status(read);
    };
    const auto point_line = [&] {
        fortran::Character<10> ptnme;
        float dum_a = 0.F;
        float bdepth = 0.F;
        io.read(ndsd, kPointLine) >> ptnme >> dum_a >> dum_a >> bdepth >> dum_a >> dum_a >> dum_a >>
            dum_a;
    };
    // INQUIRE (UNIT=NDSD, NAME=FILENM).
    const auto inquire_name = [&] {
        const fortran::Inquiry inquiry = io.inquire_unit(ndsd);
        if (inquiry.named) {
            filenm = inquiry.name;
        }
    };

    // From label 210: the heading of a time level and its spectra. kEnd
    // stands for label 380 and kError for 920.
    const auto read_level = [&]() -> Status {
        if (btype == "WW3F") {
            if (count_it == 1) {
                bfiled(15) = bfiled(14);
            } else {
                bfiled(15) = 0;
            }
        }
        const int nhedt = bfiled(15);
        for (int ihd = 1; ihd <= nhedt; ++ihd) {
            if (unform) {
                if (const Status s = skip(); s != Status::kOk) {
                    return s;
                }
            } else if (!unform && btype == "WW3F") {
                if (const Status s = heading(); s != Status::kOk) {
                    return s;
                }
            } else {
                if (const Status s = heading(); s != Status::kOk) {
                    return s;
                }
                if (c4.itest >= 90) {
                    io.write(c4.printf, "(' heading line: ', A)") << hedlin;
                }
                if (btype == "SWNT") {
                    dtreti(m, io, hedlin.substr(1, 18), bfiled(6), timf2);
                }
            }
        }
        if (!nstatf) {
            timf2 = 0.;
        }
        if (c4.itest >= 60) {
            io.write(c4.printf, "(' Boundary times ', 3F12.0, 2X, 4I4)")
                << timf1 << timf2 << timco << bfiled(8) << bfiled(15);
        }

        const int nbounc = bfiled(8);
        for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
            const int ibspec = bsploc(ibounc);
            int nang = bfiled(10);
            float ufac = 0.F;
            if (fortran::equal(btype.substr(1, 3), "SWN") && nang > 0) {
                ufac = 180.F / (2.F * (c3.pi * c3.pi));
            } else {
                ufac = 1.F / (2.F * c3.pi);
            }
            if (bfiled(17) == 1) {
                ufac = ufac / (c3.rho * c3.grav);
            }
            // CYCLE BP_LOOP after NODATA or ZERO.
            bool empty = false;
            const int nheds = bfiled(16);
            for (int ihd = 1; ihd <= nheds; ++ihd) {
                float xlon = 0.F;
                float xlat = 0.F;
                float emean = 0.F;
                float thq = 0.F;
                float fmean = 0.F;
                if (ibounc == 1) {
                    if (btype == "WAMW") {
                        fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
                        read >> xlon >> xlat >> cdate.span(1, c2.lwdate) >> emean >> thq >> fmean;
                        if (const Status s = status(read); s != Status::kOk) {
                            return s;
                        }
                        if (cdate.len_trim() == 10) {
                            timstr = cdate.trimmed();
                        } else if (cdate.len_trim() == 12) {
                            timstr = cdate.substr(1, 10);
                        } else if (cdate.len_trim() == 14) {
                            timstr = cdate.substr(3, 12);
                        }
                        dtreti(m, io, timstr.view(), bfiled(6), timf2);
                    } else if (btype == "WAMC") {
                        float xdate = 0.F;
                        fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
                        read >> xlon >> xlat >> xdate >> emean >> thq >> fmean;
                        if (const Status s = status(read); s != Status::kOk) {
                            return s;
                        }
                        fortran::write_internal(timstr.span(), "(F11.0,9X)") << xdate;
                        dtreti(m, io, timstr.view(), bfiled(6), timf2);
                    } else if (btype == "WAMF") {
                        double ddate = 0.;
                        fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                        read >> xlon >> xlat >> ddate >> emean >> thq >> fmean;
                        if (const Status s = status(read); s != Status::kOk) {
                            return s;
                        }
                        fortran::write_internal(timstr.span(), "(F11.0,9X)") << ddate;
                        dtreti(m, io, timstr.view(), bfiled(6), timf2);
                    } else if (btype == "WW3F") {
                        if (ihd == 1) {
                            int wwdate = 0;
                            int wwtime = 0;
                            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                            read >> wwdate >> wwtime;
                            if (const Status s = status(read); s != Status::kOk) {
                                return s;
                            }
                            if (c4.screen != c4.printf && m.m_parall.iammaster) {
                                io.write(c4.screen, "(2A,I8.8,A,I6.6)")
                                    << "Reading WW3" << " bound. forcing......date and time are "
                                    << wwdate << "." << wwtime;
                            }
                            fortran::write_internal(timstr.span(), "(I8,'.',I6)")
                                << wwdate << wwtime;
                            dtreti(m, io, timstr.view(), bfiled(6), timf2);
                        } else {
                            point_line();
                        }
                    } else if (btype == "WW3U") {
                        int wwdate = 0;
                        int wwtime = 0;
                        fortran::Transfer read = io.read_unformatted(ndsd, kEndAndError);
                        read >> wwdate >> wwtime;
                        if (const Status s = status(read); s != Status::kOk) {
                            return s;
                        }
                        fortran::write_internal(timstr.span(), "(I8,'.',I6)") << wwdate << wwtime;
                        dtreti(m, io, timstr.view(), bfiled(6), timf2);
                        if (const Status s = skip(); s != Status::kOk) {
                            return s;
                        }
                    } else {
                        if (const Status s = heading(); s != Status::kOk) {
                            return s;
                        }
                        if (c4.itest >= 100) {
                            io.write(c4.printf, "(' heading line: ', A)") << hedlin;
                        }
                    }
                } else {
                    if (unform) {
                        if (const Status s = skip(); s != Status::kOk) {
                            return s;
                        }
                    } else if (btype == "WW3F") {
                        if (ihd > 1) {
                            break;
                        }
                        point_line();
                    } else if (btype == "WAMF") {
                        double ddate = 0.;
                        fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                        read >> xlon >> xlat >> ddate >> emean >> thq >> fmean;
                        if (const Status s = status(read); s != Status::kOk) {
                            return s;
                        }
                    } else {
                        if (const Status s = heading(); s != Status::kOk) {
                            return s;
                        }
                        if (c4.itest >= 100) {
                            io.write(c4.printf, "(' heading line: ', A)") << hedlin;
                        }
                    }
                }

                if (fortran::equal(btype.substr(1, 3), "SWN")) {
                    if (fortran::equal(hedlin.substr(1, 6), "NODATA") ||
                        fortran::equal(hedlin.substr(1, 4), "ZERO")) {
                        for (int is = 1; is <= msc; ++is) {
                            for (int id = 1; id <= mdc; ++id) {
                                bspecs(id, is, ibspec, 2) = 0.F;
                            }
                        }
                        empty = true;
                        break;
                    }
                    if (fortran::equal(hedlin.substr(1, 6), "FACTOR")) {
                        float rfac = 0.F;
                        io.read(ndsd, "*") >> rfac;
                        ufac = ufac * rfac;
                    } else if (nang > 0) {
                        msgerr(m, io, 3,
                               "incorrect code in b.c. file: " + std::string(hedlin.substr(1, 20)));
                    }
                }
            }
            if (empty) {
                continue;
            }

            if (c4.itest >= 60) {
                inquire_name();
                io.write(c4.prtest, "(' read spectrum ', A, '; time=', A, ' nr=', I3, F9.3)")
                    << filenm << m.swcomm1.chtime << ibounc << ufac;
            }

            if (btype == "TPAR") {
                {
                    fortran::Transfer read = io.read(ndsd, "(A)", {.end = true});
                    read >> hedlin;
                    if (read.finish() < 0) {
                        return Status::kEnd;
                    }
                }
                const std::array<std::span<char>, 5> items = {datitm[0].span(), datitm[1].span(),
                                                              datitm[2].span(), datitm[3].span(),
                                                              datitm[4].span()};
                lsplit(m, io, hedlin.view(), items);
                dtreti(m, io, datitm[0].view(), bfiled(6), timf2);
                for (int ii = 1; ii <= 4; ++ii) {
                    fortran::read_internal(datitm[static_cast<std::size_t>(ii)].view(),
                                           "(G12.0)") >>
                        c3.spparm(ii);
                }
                if (c4.itest >= 60) {
                    fortran::Transfer write = io.write(c4.prtest, "*");
                    write << " TPAR boundary " << timf2;
                    for (int jj = 1; jj <= 4; ++jj) {
                        write << c3.spparm(jj);
                    }
                }
                bfiled(3) = fortran::nint(timf2);
                sshape(m, io, bspecs.at(1, 1, ibspec, 2), spcsig_, spcdir_, c3.fshape, c3.dshape);
            } else {
                // SWAN sets NFRE = BFILED(12) here too, and never uses it.
                nang = bfiled(10);
                respec(m, io, btype, ndsd, bfiled_, unform, dorder, spcsig_, spcdir_, bspfrq_,
                       bspdir_, bspecs.at(1, 1, ibspec, 2), ufac, ierr);
                if (ierr == 9) {
                    return Status::kEnd;
                }
            }
        }
        if (nstatf) {
            io.write(c4.printf, "(' Boundary data type ', A, ' processed, time: ', F12.0)")
                << btype << timf2;
        }
        return Status::kOk;
    };

    // After label 380: whether the next file of a series is open (kOk),
    // there is none (kEnd), or the run stops (kError).
    const auto next_file = [&]() -> Status {
        {
            fortran::Transfer read = io.read(ndsl, "(A)", kEndAndError);
            read >> filenm;
            const Status s = status(read);
            if (s == Status::kEnd) {
                // Label 390.
                io.close(ndsl);
                bfiled(5) = 0;
                return Status::kEnd;
            }
            if (s == Status::kError) {
                msgerr(m, io, 4, "error opening boundary file " + filenm.str());
                return Status::kError;
            }
        }
        const auto open = [&](std::string_view form) {
            if (io.open({.unit = ndsd,
                         .file = filenm.view(),
                         .status = "OLD",
                         .form = form,
                         .handles = {.error = true}}) == 0) {
                return true;
            }
            msgerr(m, io, 4, "error opening boundary file " + filenm.str());
            return false;
        };
        // Label 940 for the end of the file, and 920 for a read error.
        const auto failed = [&](Status s) {
            inquire_name();
            if (s == Status::kEnd) {
                msgerr(m, io, 4, "unexpected end of file on boundary file " + filenm.str());
            } else {
                msgerr(m, io, 4, "error reading data from boundary file " + filenm.str());
            }
            return Status::kError;
        };
        const int nhedf = bfiled(14);
        if (unform) {
            if (!open("UNFORMATTED")) {
                return Status::kError;
            }
            for (int ihd = 1; ihd <= nhedf; ++ihd) {
                if (const Status s = skip(); s != Status::kOk) {
                    return failed(s);
                }
            }
        } else if (!unform && btype == "WW3F") {
            if (!open("FORMATTED")) {
                return Status::kError;
            }
            count_it = 1;
        } else {
            if (!open("FORMATTED")) {
                return Status::kError;
            }
            for (int ihd = 1; ihd <= nhedf; ++ihd) {
                if (const Status s = heading(); s != Status::kOk) {
                    return failed(s);
                }
                if (c4.itest >= 80) {
                    io.write(c4.printf, "(' heading line: ', A)") << hedlin;
                }
            }
        }
        return Status::kOk;
    };

    for (;;) {
        if (timco > timf2) {
            count_it = count_it + 1;
            ndsl = bfiled(4);
            ndsd = bfiled(5);
            timf1 = timf2;
            const int nbounc = bfiled(8);
            for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
                const int ibspec = bsploc(ibounc);
                for (int id = 1; id <= mdc; ++id) {
                    for (int is = 1; is <= msc; ++is) {
                        bspecs(id, is, ibspec, 1) = bspecs(id, is, ibspec, 2);
                    }
                }
                if (c4.itest >= 80) {
                    io.write(c4.prtest, "*") << " spectrum moved " << ibspec << timf1;
                }
            }
            for (;;) {
                const Status read = read_level();
                if (read == Status::kOk) {
                    break;
                }
                if (read == Status::kError) {
                    // Label 920.
                    inquire_name();
                    msgerr(m, io, 4, "error reading data from boundary file " + filenm.str());
                    return;
                }
                // Label 380: the end of the file.
                io.close(ndsd);
                if (ndsl > 0) {
                    const Status next = next_file();
                    if (next == Status::kOk) {
                        continue;
                    }
                    if (next == Status::kError) {
                        return;
                    }
                }
                // Label 392.
                msgerr(m, io, 1, "data on boundary file exhausted");
                bfiled(4) = 0;
                bfiled(1) = -1;
                timf2 = 999999999.;
                break;
            }
            continue;
        }

        float w1 = 0.F;
        if (timf1 != timf2) {
            w1 = static_cast<float>((timf2 - timco) / (timf2 - timf1));
        } else {
            w1 = 0.F;
        }
        const int nbounc = bfiled(8);
        for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
            const int ibspec = bsploc(ibounc);
            if (ibounc == 1 && c4.itest >= 80) {
                io.write(c4.prtest, "(' interp in time ', F14.1, F8.3, 2F14.1, I4)")
                    << timco << w1 << timf1 << timf2 << ibspec;
            }
            sintrp(m, io, w1, 1.F - w1, bspecs.at(1, 1, ibspec, 1), bspecs.at(1, 1, ibspec, 2),
                   spaux.data(), spcdir_, spcsig_);
            sintrp(m, io, 1.F, 0.F, spaux.data(), bspecs.at(1, 1, ibspec, 2),
                   bspecs.at(1, 1, ibspec, 1), spcdir_, spcsig_);
        }
        bfiled(2) = fortran::nint(timco);
        bfiled(3) = fortran::nint(timf2);
        break;
    }
}

}  // namespace barracuda::swan
