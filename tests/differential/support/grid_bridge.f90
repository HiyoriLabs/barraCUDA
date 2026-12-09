! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! Moves SWAN's grid objects (SwanGridobjects.ftn90) between the reference
! build and grid_bridge.cpp, one element at a time. GRIDOBJECT's pointer
! arrays VERT_GRID, CELL_GRID and FACE_GRID are arrays 1, 2 and 3; SWAN
! allocates each from 1 (SwanGridTopology), and so does grid_resize. Their
! elements hold no pointers, so a resize can deallocate the old target.
module differential_grid
    use iso_c_binding, only: c_float, c_int
    use SwanGridobjects, only: celltype, gridobject, verttype, MAXCELLATTI, MAXCELLATTR, &
                               MAXCELLFACE, MAXCELLVERT, MAXFACEATTI, MAXFACEATTR, MAXVERTATTI, &
                               MAXVERTATTR, MAXVERTCELL
    implicit none

    ! The components of GEOMTYPE, in order.
    integer, parameter :: ngeom = 11
contains
    ! The size of array which, or -1 if it is not associated.
    function grid_size(which) result(n) bind(c, name="grid_size")
        integer(c_int), value :: which
        integer(c_int) :: n
        n = -1
        select case (which)
        case (1)
            if (associated(gridobject%vert_grid)) n = size(gridobject%vert_grid)
        case (2)
            if (associated(gridobject%cell_grid)) n = size(gridobject%cell_grid)
        case (3)
            if (associated(gridobject%face_grid)) n = size(gridobject%face_grid)
        end select
    end function

    ! Points array which at a target of n elements, keeping the present one
    ! if it has n, or nullifies it if n is negative.
    subroutine grid_resize(which, n) bind(c, name="grid_resize")
        integer(c_int), value :: which, n
        select case (which)
        case (1)
            if (associated(gridobject%vert_grid)) then
                if (size(gridobject%vert_grid) == n) return
                deallocate(gridobject%vert_grid)
            end if
            nullify(gridobject%vert_grid)
            if (n >= 0) allocate(gridobject%vert_grid(n))
        case (2)
            if (associated(gridobject%cell_grid)) then
                if (size(gridobject%cell_grid) == n) return
                deallocate(gridobject%cell_grid)
            end if
            nullify(gridobject%cell_grid)
            if (n >= 0) allocate(gridobject%cell_grid(n))
        case (3)
            if (associated(gridobject%face_grid)) then
                if (size(gridobject%face_grid) == n) return
                deallocate(gridobject%face_grid)
            end if
            nullify(gridobject%face_grid)
            if (n >= 0) allocate(gridobject%face_grid(n))
        end select
    end subroutine

    ! Element n of CELL_GRID if jc is 0, else cell jc of element n of
    ! VERT_GRID.
    function cell_at(n, jc) result(c)
        integer(c_int), intent(in) :: n, jc
        type(celltype), pointer :: c
        if (jc == 0) then
            c => gridobject%cell_grid(n)
        else
            c => gridobject%vert_grid(n)%cell(jc)
        end if
    end function

    subroutine grid_vert_get(n, noc, active, fullupdated, atti, attr, updated) &
        bind(c, name="grid_vert_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: noc, active, fullupdated, atti(MAXVERTATTI)
        integer(c_int), intent(out) :: updated(MAXVERTCELL)
        real(c_float), intent(out) :: attr(MAXVERTATTR)
        type(verttype), pointer :: v
        v => gridobject%vert_grid(n)
        noc = v%noc
        active = merge(1, 0, v%active)
        fullupdated = merge(1, 0, v%fullupdated)
        atti = v%atti
        attr = v%attr
        updated = v%updated
    end subroutine

    subroutine grid_vert_set(n, noc, active, fullupdated, atti, attr, updated) &
        bind(c, name="grid_vert_set")
        integer(c_int), value :: n, noc, active, fullupdated
        integer(c_int), intent(in) :: atti(MAXVERTATTI), updated(MAXVERTCELL)
        real(c_float), intent(in) :: attr(MAXVERTATTR)
        type(verttype), pointer :: v
        v => gridobject%vert_grid(n)
        v%noc = noc
        v%active = active /= 0
        v%fullupdated = fullupdated /= 0
        v%atti = atti
        v%attr = attr
        v%updated = updated
    end subroutine

    subroutine grid_cell_get(n, jc, nov, nof, active, geom, face_atti, face_attr, atti, attr, &
                             updated) bind(c, name="grid_cell_get")
        integer(c_int), value :: n, jc
        integer(c_int), intent(out) :: nov, nof, active, face_atti(MAXFACEATTI, MAXCELLFACE)
        integer(c_int), intent(out) :: atti(MAXCELLATTI), updated(MAXCELLVERT)
        real(c_float), intent(out) :: geom(ngeom, MAXCELLVERT), face_attr(MAXFACEATTR, MAXCELLFACE)
        real(c_float), intent(out) :: attr(MAXCELLATTR)
        type(celltype), pointer :: c
        integer :: k
        c => cell_at(n, jc)
        nov = c%nov
        nof = c%nof
        active = merge(1, 0, c%active)
        do k = 1, MAXCELLVERT
            geom(:, k) = [c%geom(k)%det, c%geom(k)%dx1, c%geom(k)%dx2, c%geom(k)%dy1, &
                          c%geom(k)%dy2, c%geom(k)%rdx1, c%geom(k)%rdx2, c%geom(k)%rdy1, &
                          c%geom(k)%rdy2, c%geom(k)%th1, c%geom(k)%th2]
        end do
        do k = 1, MAXCELLFACE
            face_atti(:, k) = c%face(k)%atti
            face_attr(:, k) = c%face(k)%attr
        end do
        atti = c%atti
        attr = c%attr
        updated = c%updated
    end subroutine

    subroutine grid_cell_set(n, jc, nov, nof, active, geom, face_atti, face_attr, atti, attr, &
                             updated) bind(c, name="grid_cell_set")
        integer(c_int), value :: n, jc, nov, nof, active
        integer(c_int), intent(in) :: face_atti(MAXFACEATTI, MAXCELLFACE), atti(MAXCELLATTI)
        integer(c_int), intent(in) :: updated(MAXCELLVERT)
        real(c_float), intent(in) :: geom(ngeom, MAXCELLVERT), face_attr(MAXFACEATTR, MAXCELLFACE)
        real(c_float), intent(in) :: attr(MAXCELLATTR)
        type(celltype), pointer :: c
        integer :: k
        c => cell_at(n, jc)
        c%nov = nov
        c%nof = nof
        c%active = active /= 0
        do k = 1, MAXCELLVERT
            c%geom(k)%det = geom(1, k)
            c%geom(k)%dx1 = geom(2, k)
            c%geom(k)%dx2 = geom(3, k)
            c%geom(k)%dy1 = geom(4, k)
            c%geom(k)%dy2 = geom(5, k)
            c%geom(k)%rdx1 = geom(6, k)
            c%geom(k)%rdx2 = geom(7, k)
            c%geom(k)%rdy1 = geom(8, k)
            c%geom(k)%rdy2 = geom(9, k)
            c%geom(k)%th1 = geom(10, k)
            c%geom(k)%th2 = geom(11, k)
        end do
        do k = 1, MAXCELLFACE
            c%face(k)%atti = face_atti(:, k)
            c%face(k)%attr = face_attr(:, k)
        end do
        c%atti = atti
        c%attr = attr
        c%updated = updated
    end subroutine

    subroutine grid_face_get(n, atti, attr) bind(c, name="grid_face_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: atti(MAXFACEATTI)
        real(c_float), intent(out) :: attr(MAXFACEATTR)
        atti = gridobject%face_grid(n)%atti
        attr = gridobject%face_grid(n)%attr
    end subroutine

    subroutine grid_face_set(n, atti, attr) bind(c, name="grid_face_set")
        integer(c_int), value :: n
        integer(c_int), intent(in) :: atti(MAXFACEATTI)
        real(c_float), intent(in) :: attr(MAXFACEATTR)
        gridobject%face_grid(n)%atti = atti
        gridobject%face_grid(n)%attr = attr
    end subroutine
end module
