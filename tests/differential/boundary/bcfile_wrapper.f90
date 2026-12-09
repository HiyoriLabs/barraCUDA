! BarraCUDA: CUDA port of SWAN 41.51
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! Ported from SWAN 41.51, Copyright (C) 1993-2024
! Delft University of Technology. Modified 2026.
!
! SPDX-License-Identifier: GPL-3.0-or-later

! BCFILE fills a TYPE(BSPCDAT) node. The test calls it through this
! wrapper, which gives it a new node and appends the node to FBNDFIL as
! SWBOUN does, unless BCFILE stopped the run, so that the lists bridge reads
! it back.
subroutine bcfile_append(bctype_c, xcgrid, ycgrid, kgrpnt, xytst, kgrbnd, donall_c) &
        bind(c, name="bcfile_append")
    use iso_c_binding, only: c_char, c_float, c_int
    use ocpcomm2, only: filenm
    use m_bndspec, only: bspcdat, fbndfil, lbfils
    implicit none
    character(kind=c_char), intent(in) :: bctype_c(4)
    real(c_float), intent(in) :: xcgrid(*), ycgrid(*)
    integer(c_int), intent(in) :: kgrpnt(*), xytst(*), kgrbnd(*)
    integer(c_int), intent(inout) :: donall_c
    character(len=4) :: bctype
    type(bspcdat), pointer :: node, last
    logical :: donall
    logical, external :: stpnow
    external :: bcfile
    integer :: i

    do i = 1, 4
        bctype(i:i) = bctype_c(i)
    end do
    donall = donall_c /= 0
    allocate(node)
    nullify(node%bsploc, node%bspdir, node%bspfrq, node%nextbspc)
    call bcfile(filenm, bctype, node, xcgrid, ycgrid, kgrpnt, xytst, kgrbnd, donall)
    donall_c = merge(1, 0, donall)
    if (stpnow()) return
    nullify(node%nextbspc)
    if (.not. lbfils) then
        fbndfil = node
        lbfils = .true.
    else
        last => fbndfil
        do while (associated(last%nextbspc))
            last => last%nextbspc
        end do
        last%nextbspc => node
    end if
end subroutine
