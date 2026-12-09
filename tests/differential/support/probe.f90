! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! Sets and reads SWAN module variables from Fortran, so the bridge tests can
! check that load and store reach the variables SWAN's own code uses: one
! of each kind, and AC2 with lower bounds other than 1.
module differential_probe
    use iso_c_binding, only: c_char, c_float, c_int
    use ocpcomm2, only: projid
    use swcomm3, only: grav, mcgrd, oned, pnums
    use m_genarr, only: ac2
    implicit none
contains
    subroutine probe_set() bind(c, name="probe_set")
        integer :: id, is, ip
        projid = 'probe'
        mcgrd = 42
        grav = 9.81
        pnums = 0.
        pnums(7) = -3.5
        oned = .true.
        if (allocated(ac2)) deallocate(ac2)
        allocate(ac2(0:2, -1:1, 3:4))
        do ip = 3, 4
            do is = -1, 1
                do id = 0, 2
                    ac2(id, is, ip) = real(100*ip + 10*is + id)
                end do
            end do
        end do
    end subroutine

    function probe_mcgrd() result(r) bind(c, name="probe_mcgrd")
        integer(c_int) :: r
        r = mcgrd
    end function

    function probe_oned() result(r) bind(c, name="probe_oned")
        integer(c_int) :: r
        r = merge(1, 0, oned)
    end function

    function probe_pnums(i) result(r) bind(c, name="probe_pnums")
        integer(c_int), value :: i
        real(c_float) :: r
        r = pnums(i)
    end function

    function probe_projid_is(text) result(r) bind(c, name="probe_projid_is")
        character(kind=c_char), intent(in) :: text(16)
        integer(c_int) :: r
        integer :: i
        r = 1
        do i = 1, 16
            if (projid(i:i) /= text(i)) r = 0
        end do
    end function

    function probe_ac2_allocated() result(r) bind(c, name="probe_ac2_allocated")
        integer(c_int) :: r
        r = merge(1, 0, allocated(ac2))
    end function

    function probe_ac2_bound(dim, upper) result(r) bind(c, name="probe_ac2_bound")
        integer(c_int), value :: dim, upper
        integer(c_int) :: r
        if (upper /= 0) then
            r = ubound(ac2, dim)
        else
            r = lbound(ac2, dim)
        end if
    end function

    function probe_ac2(id, is, ip) result(r) bind(c, name="probe_ac2")
        integer(c_int), value :: id, is, ip
        real(c_float) :: r
        r = ac2(id, is, ip)
    end function
end module
