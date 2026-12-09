// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn, SUBROUTINE SWCLME.

#include "program/swclme.hpp"

#include "program/delete.hpp"

namespace barracuda::swan {

namespace {

// IF (ALLOCATED(A)) DEALLOCATE(A)
template <typename A>
void deallocate_allocated(A& a) {
    if (a.allocated()) {
        a.deallocate();
    }
}

}  // namespace

void swclme(model::Modules& m) {
    deallocate_allocated(m.m_wcap.sigpow);
    deallocate_allocated(m.m_snl4.af11);
    deallocate_allocated(m.m_snl4.cnl4_1);
    deallocate_allocated(m.m_snl4.cnl4_2);
    deallocate_allocated(m.m_snl4.lambda);
    deallocate_allocated(m.m_genarr.kgrpnt);
    deallocate_allocated(m.m_genarr.kgrbnd);
    deallocate_allocated(m.m_genarr.xytst);
    deallocate_allocated(m.m_genarr.ac2);
    deallocate_allocated(m.m_genarr.xcgrid);
    deallocate_allocated(m.m_genarr.ycgrid);
    deallocate_allocated(m.m_genarr.spcsig);
    deallocate_allocated(m.m_genarr.spcdir);
    deallocate_allocated(m.m_genarr.depth);
    deallocate_allocated(m.m_genarr.fric);
    deallocate_allocated(m.m_genarr.uxb);
    deallocate_allocated(m.m_genarr.uyb);
    deallocate_allocated(m.m_genarr.wxi);
    deallocate_allocated(m.m_genarr.wyi);
    deallocate_allocated(m.m_genarr.wlevl);
    deallocate_allocated(m.m_genarr.astdf);
    deallocate_allocated(m.m_parall.iblkad);
    deallocate_allocated(m.m_parall.xgrdgl);
    deallocate_allocated(m.m_parall.ygrdgl);
    deallocate_allocated(m.m_parall.kgrpgl);
    deallocate_allocated(m.m_parall.kgrbgl);
    deallocate_allocated(m.m_diffr.difparam);
    deallocate_allocated(m.m_diffr.difpardx);
    deallocate_allocated(m.m_diffr.difpardy);
    deallocate_allocated(m.m_genarr.mudlf);
    deallocate_allocated(m.m_genarr.aicef);
    deallocate_allocated(m.m_genarr.hicef);
    deallocate_allocated(m.m_genarr.nplaf);
    deallocate_allocated(m.m_genarr.layh);
    deallocate_allocated(m.m_genarr.vegdil);
    deallocate_allocated(m.m_genarr.vegnsl);
    deallocate_allocated(m.m_genarr.vegdrl);
    deallocate_allocated(m.m_genarr.turbf);
    deallocate_allocated(m.m_genarr.hssf);
    deallocate_allocated(m.m_genarr.tssf);
    deallocate_allocated(m.m_genarr.dssf);
    deallocate_allocated(m.m_snl3.bphtmp);
    deallocate_allocated(m.m_snl3.qtri1);
    deallocate_allocated(m.m_snl3.qtri2);

    deallocate_allocated(m.swangriddata.xcugrd);
    deallocate_allocated(m.swangriddata.ycugrd);
    deallocate_allocated(m.swangriddata.xcugrdgl);
    deallocate_allocated(m.swangriddata.ycugrdgl);
    deallocate_allocated(m.swangriddata.ivertg);
    deallocate_allocated(m.swangriddata.vmark);
    deallocate_allocated(m.swancompdata.vlist);
    deallocate_allocated(m.swancompdata.blist);
    deallocate_allocated(m.swancompdata.bvertg);
    deallocate_allocated(m.swancompdata.bmark);
    deallocate_allocated(m.swancompdata.flist);
    deallocate_allocated(m.swancompdata.fptr);
    deallocate_allocated(m.swancompdata.nfront);

    deallocate_allocated(m.swanbraggscat.fb);
    deallocate_allocated(m.swanbraggscat.fbdxy);

    deallocate_allocated(m.swanqcm.kx);
    deallocate_allocated(m.swanqcm.ky);
    deallocate_allocated(m.swanqcm.xpsc);
    deallocate_allocated(m.swanqcm.xpd);
    deallocate_allocated(m.swanqcm.ypd);
    deallocate_allocated(m.swanqcm.kxd);
    deallocate_allocated(m.swanqcm.kyd);
    deallocate_allocated(m.swanqcm.disbk0);
    deallocate_allocated(m.swanqcm.disbk1);

    deallocate_allocated(m.swaniem.iwt);
    deallocate_allocated(m.swaniem.itt);
    deallocate_allocated(m.swaniem.iss);
    deallocate_allocated(m.swaniem.freq);
    deallocate_allocated(m.swaniem.e0);
    deallocate_allocated(m.swaniem.ebig);

    // NULLIFY(COPS) has no counterpart: the list model keeps no cursor.
    delete_list(m.outp_data.fops, m.outp_data.lops);
    m.outp_data.lops = false;
    delete_list(m.outp_data.forq, m.outp_data.lorq);
    m.outp_data.lorq = false;
    delete_list(m.m_bndspec.fbndfil, m.m_bndspec.lbfils);
    m.m_bndspec.lbfils = false;
    delete_list(m.m_bndspec.fbs, m.m_bndspec.lbs);
    m.m_bndspec.lbs = false;
    delete_list(m.m_bndspec.fbgp, m.m_bndspec.lbgp);
    m.m_bndspec.lbgp = false;
}

}  // namespace barracuda::swan
