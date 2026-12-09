! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! Explicit-shape entry points to SDSBABANIN's module procedures that take
! assumed-shape arrays, so that the differential tests can call them.

subroutine calc_lfactor_explicit(ndir, nf, nlfactor, npwind, taux_linear, tauy_linear, &
                                 lfactor_l, s_in, ufric, pwind, ddir_rad, sigma_s, frintf, &
                                 cinv_s, grav, wind10, testfl, spcdir, vector_tau, true_u10, &
                                 ctheta_wind, stheta_wind, ze)
    use sdsbabanin, only: calc_lfactor
    implicit none
    integer, intent(in) :: ndir, nf, nlfactor, npwind
    real, intent(in) :: taux_linear, tauy_linear, ufric, ddir_rad, frintf, grav, wind10
    real, intent(in) :: ctheta_wind, stheta_wind
    real, intent(inout) :: lfactor_l(nlfactor), ze
    real, intent(in) :: s_in(ndir, nf), pwind(npwind), sigma_s(nf), cinv_s(nf)
    real, intent(in) :: spcdir(ndir, 6)
    logical, intent(in) :: testfl, vector_tau, true_u10

    call calc_lfactor(taux_linear, tauy_linear, lfactor_l, s_in, ufric, pwind, ddir_rad, &
                      sigma_s, frintf, cinv_s, grav, wind10, testfl, spcdir, vector_tau, &
                      true_u10, ctheta_wind, stheta_wind, ze)
end subroutine calc_lfactor_explicit

subroutine calc_tau_total_explicit(ndir, nf, nlfactor, tau_total, lfactor, reduc, s_in, df, &
                                   cinv, wind10, grav, rhow, spcdir, ddir_rad, vector_tau, &
                                   true_u10, ufric, tau_visc_x, tau_visc_y, tau_sin_x, &
                                   tau_sin_y, taux_l, tauy_l, sigma, testfl)
    use sdsbabanin, only: calc_tau_total
    implicit none
    integer, intent(in) :: ndir, nf, nlfactor
    real, intent(out) :: tau_total, tau_sin_x, tau_sin_y
    real, intent(inout) :: lfactor(nlfactor)
    real, intent(in) :: reduc, wind10, grav, rhow, ddir_rad, ufric
    real, intent(in) :: tau_visc_x, tau_visc_y, taux_l, tauy_l
    real, intent(in) :: s_in(ndir, nf), df(nf), cinv(nf), sigma(nf)
    real, intent(in) :: spcdir(ndir, 6)
    logical, intent(in) :: vector_tau, true_u10, testfl

    call calc_tau_total(tau_total, lfactor, reduc, s_in, df, cinv, wind10, grav, rhow, spcdir, &
                        ddir_rad, vector_tau, true_u10, ufric, tau_visc_x, tau_visc_y, &
                        tau_sin_x, tau_sin_y, taux_l, tauy_l, sigma, testfl)
end subroutine calc_tau_total_explicit

subroutine calc_sds_explicit(nfreq, nk, nkc, edens, f, kds, anar_in, testfl, kwave, cg)
    use sdsbabanin, only: calc_sds
    implicit none
    integer, intent(in) :: nfreq, nk, nkc
    real, intent(in) :: edens(nfreq), f(nfreq), anar_in(nfreq)
    real, intent(out) :: kds(nfreq)
    logical, intent(in) :: testfl
    real, intent(in) :: kwave(nk, nkc), cg(nk, nkc)

    call calc_sds(nfreq, edens, f, kds, anar_in, testfl, kwave, cg)
end subroutine calc_sds_explicit

subroutine integrate_explicit(n, ansnum, x, y, np)
    use sdsbabanin, only: integrate
    implicit none
    integer, intent(in) :: n, np
    real, intent(out) :: ansnum
    real, intent(in) :: x(n), y(n)

    call integrate(ansnum, x, y, np)
end subroutine integrate_explicit

subroutine sswell_rogers_explicit(msc, micmax, mdisp, nptst, spcsig, kwave, idcmin, idcmax, &
                                  isstop, dissc1, etot, imatda, urmstop, grav, rhoaw, mdc, &
                                  testfl, iptst, plswel, cgo, cdsv, feswell)
    use sdsbabanin, only: sswell_rogers
    implicit none
    integer, intent(in) :: msc, micmax, mdisp, nptst, isstop, mdc, iptst
    integer, intent(in) :: idcmin(msc), idcmax(msc)
    real, intent(in) :: spcsig(msc), kwave(msc, micmax), cgo(msc, micmax)
    real, intent(in) :: etot, urmstop, grav, rhoaw, cdsv, feswell
    real, intent(inout) :: dissc1(mdc, msc, mdisp), imatda(mdc, msc)
    real, intent(inout) :: plswel(mdc, msc, nptst)
    logical, intent(in) :: testfl

    call sswell_rogers(spcsig, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda, urmstop, &
                       grav, rhoaw, mdc, testfl, iptst, plswel, cgo, cdsv, feswell)
end subroutine sswell_rogers_explicit

subroutine sswell_ardhuin_explicit(msc, micmax, mdisp, nptst, spcsig, thetaw, kwave, idcmin, &
                                   idcmax, isstop, dissc1, etot, imatda, spcdir, ufric, &
                                   urmstop, grav, rhoaw, testfl, iptst, plswel, mdc, cgo, cdsv)
    use sdsbabanin, only: sswell_ardhuin
    implicit none
    integer, intent(in) :: msc, micmax, mdisp, nptst, isstop, mdc, iptst
    integer, intent(in) :: idcmin(msc), idcmax(msc)
    real, intent(in) :: spcsig(msc), kwave(msc, micmax), cgo(msc, micmax), spcdir(mdc, 6)
    real, intent(in) :: thetaw, etot, ufric, urmstop, grav, rhoaw, cdsv
    real, intent(inout) :: dissc1(mdc, msc, mdisp), imatda(mdc, msc)
    real, intent(inout) :: plswel(mdc, msc, nptst)
    logical, intent(in) :: testfl

    call sswell_ardhuin(spcsig, thetaw, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda, &
                        spcdir, ufric, urmstop, grav, rhoaw, testfl, iptst, plswel, mdc, cgo, cdsv)
end subroutine sswell_ardhuin_explicit

subroutine sswell_zieger_explicit(msc, micmax, mdisp, nptst, mcgrd, spcsig, kwave, ac2, cg, &
                                  isstop, idcmin, idcmax, mdc, dissc1, imatda, testfl, iptst, &
                                  plswel)
    use sdsbabanin, only: sswell_zieger
    implicit none
    integer, intent(in) :: msc, micmax, mdisp, nptst, mcgrd, isstop, mdc, iptst
    integer, intent(in) :: idcmin(msc), idcmax(msc)
    real, intent(in) :: spcsig(msc), kwave(msc, micmax), cg(msc, micmax), ac2(mdc, msc, mcgrd)
    real, intent(inout) :: dissc1(mdc, msc, mdisp), imatda(mdc, msc)
    real, intent(inout) :: plswel(mdc, msc, nptst)
    logical, intent(in) :: testfl

    call sswell_zieger(spcsig, kwave, ac2, cg, isstop, idcmin, idcmax, mdc, dissc1, imatda, &
                       testfl, iptst, plswel)
end subroutine sswell_zieger_explicit
