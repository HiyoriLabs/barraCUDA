! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! The components that SWAN's SWREAD and the routines it calls leave
! undefined in the list nodes they allocate, set as the port takes them, so
! that the lists can be loaded and compared:
! - in the obstacles, the pointers TRCF1D and TRCF2D unless the
!   transmission needs them, IGFRQD, and RFTYP2 and RFTYP3 unless the
!   obstacle reflects;
! - in the boundary files, BFILED(6), the time coding, of a stationary file.
subroutine swread_scrub() bind(c, name="swread_scrub")
    use m_obsta, only: obstdat, fobstac
    use m_bndspec, only: bspcdat, fbndfil, lbfils
    use swcomm3, only: numobs
    implicit none
    type(obstdat), pointer :: obstacle
    type(bspcdat), pointer :: file
    integer :: i

    obstacle => fobstac
    do i = 1, numobs
        if (obstacle%trtype /= 11) nullify(obstacle%trcf1d)
        if (obstacle%trtype /= 12) nullify(obstacle%trcf2d)
        nullify(obstacle%igfrqd)
        if (obstacle%rftyp1 == 0) then
            obstacle%rftyp2 = 0
            obstacle%rftyp3 = 0
        end if
        if (i < numobs) obstacle => obstacle%nextobst
    end do

    if (.not. lbfils) return
    file => fbndfil
    do
        if (file%bfiled(1) == 0) file%bfiled(6) = 0
        if (.not. associated(file%nextbspc)) exit
        file => file%nextbspc
    end do
end subroutine
