! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! The STOP statement for the differential tests of fortran::Stop. It first
! sets the options gfortran 13 gives a main program by default, so that STOP
! notes the signalling floating-point exceptions as SWAN's executable does.
subroutine stop_probe(form, code, text, n) bind(c, name='stop_probe')
    use iso_c_binding, only: c_int, c_char
    implicit none
    integer(c_int), value :: form, code, n
    character(kind=c_char), intent(in) :: text(n)
    interface
        subroutine set_options(num, options) bind(c, name='_gfortran_set_options')
            import :: c_int
            integer(c_int), value :: num
            integer(c_int), intent(in) :: options(*)
        end subroutine set_options
    end interface
    ! warn_std, allow_std, pedantic, backtrace, sign_zero, bounds_check and
    ! fpe_summary, as gfortran's main passes them.
    integer(c_int), parameter :: options(7) = [2116, 4095, 0, 1, 1, 0, 31]
    character(len=n) :: s
    integer :: i

    call set_options(7, options)
    do i = 1, n
        s(i:i) = text(i)
    end do
    select case (form)
    case (0)
        stop
    case (1)
        stop code
    case default
        stop s
    end select
end subroutine stop_probe
