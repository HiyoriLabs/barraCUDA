// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanVTKWriteData.ftn90.

#include "output/swanvtkwritedata.hpp"

#include <cstdint>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void swanvtkwritedata(model::Modules& m, fortran::Io& io, int uvtk, std::string_view pstype,
                      int nvar, const int* ivtyp_, const int* voqr_, const float* data_, int lenp,
                      int mxk, int myk, const int* ionod_) {
    // The bytes of an integer and of a real, the space dimension (3, as
    // ParaView requires), the vertices of a cell (triangles only) and the
    // VTK type of a triangle.
    constexpr int datasize = 4;
    constexpr int ndim = 3;
    constexpr int nov = 3;
    constexpr std::int8_t ptype = 5;
    const std::string lf = "\n";
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanVTKWriteData");
    }
    const auto& c1 = m.swcomm1;
    const auto& grid = m.swangriddata;
    auto& od = m.outp_data;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const int, 1> ivtyp(ivtyp_, {nvar});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {model::Swcomm1::nmovar});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});
    const fortran::ArrayView<const float, 2> data(data_, {fortran::Index{mxk} * myk, assumed});
    fortran::Character<80> msgstr;

    // The cells of the grid.
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    int ios = 0;
    // WRITE (UVTK, IOSTAT=IOS) items
    const auto put = [&](const auto&... items) {
        auto transfer = io.write_unformatted(uvtk, fortran::kIostat);
        (transfer << ... << items);
        ios = transfer.finish();
    };
    const int iproc = m.m_parall.inode;

    // The output quantities.
    for (int jvar = 1; jvar <= nvar; ++jvar) {
        const int ivtype = ivtyp(jvar);
        if (c1.ovsvty(ivtype) < 3) {
            // A scalar.
            const int nbytes = lenp * datasize;
            if (ios == 0) {
                put(nbytes);
            }
            for (int j = 1; j <= myk; ++j) {
                const int ip = (j - 1) * mxk;
                for (int i = 1; i <= mxk; ++i) {
                    if (ios == 0 && ionod(ip + i) == iproc) {
                        put(data(ip + i, voqr(ivtype)));
                    }
                }
            }
        } else {
            // A vector, with three components at each node.
            const int nbytes = (ndim * lenp) * datasize;
            if (ios == 0) {
                put(nbytes);
            }
            for (int j = 1; j <= myk; ++j) {
                const int ip = (j - 1) * mxk;
                for (int i = 1; i <= mxk; ++i) {
                    if (ios == 0 && ionod(ip + i) == iproc) {
                        put(data(ip + i, voqr(ivtype)), data(ip + i, voqr(ivtype) + 1), 0.F);
                    }
                }
            }
        }
    }

    // The coordinates, with z = 0, since ParaView expects three components.
    const int nbytes = (ndim * lenp) * datasize;
    if (ios == 0) {
        put(nbytes);
    }
    for (int j = 1; j <= myk; ++j) {
        const int ip = (j - 1) * mxk;
        for (int i = 1; i <= mxk; ++i) {
            if (ios == 0 && ionod(ip + i) == iproc) {
                put(data(ip + i, voqr(1)), data(ip + i, voqr(2)), 0.F);
            }
        }
    }

    if (fortran::equal(pstype, "U")) {
        // The connectivity, numbering the vertices from 0 where the
        // triangles' list numbers them from 1.
        int count = (nov * grid.ncells) * datasize;
        if (ios == 0) {
            put(count);
        }
        for (int j = 1; j <= grid.ncells; ++j) {
            const int v1 = cell(j).face(1).atti(model::SwanGridobjects::facev1) - 1;
            const int v2 = cell(j).face(2).atti(model::SwanGridobjects::facev1) - 1;
            const int v3 = cell(j).face(3).atti(model::SwanGridobjects::facev1) - 1;
            if (ios == 0) {
                put(v1, v2, v3);
            }
        }

        // The offset in the connectivity of the end of each cell.
        count = grid.ncells * datasize;
        if (ios == 0) {
            put(count);
        }
        if (ios == 0) {
            auto transfer = io.write_unformatted(uvtk, fortran::kIostat);
            for (int j = nov; j <= nov * grid.ncells; j += nov) {
                transfer << j;
            }
            ios = transfer.finish();
        }

        // The type of each cell. SWAN gives them 4 bytes each in the count,
        // but writes 1.
        count = grid.ncells * datasize;
        if (ios == 0) {
            put(count);
        }
        if (ios == 0) {
            auto transfer = io.write_unformatted(uvtk, fortran::kIostat);
            for (int j = 1; j <= grid.ncells; ++j) {
                transfer << ptype;
            }
            ios = transfer.finish();
        }
    }

    od.vtkline = lf + "  </AppendedData>" + lf;
    if (ios == 0) {
        put(od.vtkline.trimmed());
    }

    // The end of the file.
    od.vtkline = "</VTKFile>" + lf;
    if (ios == 0) {
        put(od.vtkline.trimmed());
    }

    if (ios != 0) {
        fortran::write_internal(msgstr.span(), "(a,i5)")
            << "Error while writing VTK file - iostat number =" << ios;
        msgerr(m, io, 2, msgstr.trimmed());
    }
}

}  // namespace barracuda::swan
