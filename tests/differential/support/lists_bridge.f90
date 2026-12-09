! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! Moves SWAN's linked lists (swmod2.ftn) between the reference build and
! lists_bridge.cpp, one node at a time. Node 1 is the module's head variable
! (FOPS, FORQ, FBNDFIL, FBS, FBGP or FOBSTAC) and node n+1 is node n's NEXT.
!
! A resize leaks the old nodes: those that SWAN allocated may hold undefined
! pointer components, which cannot be deallocated, and the differential
! tests do not run under a leak checker.
module differential_lists
    use iso_c_binding, only: c_char, c_double, c_float, c_int, c_loc, c_null_ptr, c_ptr
    use outp_data, only: opsdat, orqdat, fops, cops, forq
    use m_bndspec, only: bspcdat, bsdat, bgpdat, fbndfil, fbs, fbgp, cubgp
    use m_obsta, only: obstdat, fobstac
    implicit none

    ! The pointer array components, as lists_bridge.cpp numbers them.
    integer, parameter :: ops_xp = 1, ops_yp = 2, ops_xq = 3, ops_yq = 4
    integer, parameter :: orq_ivtyp = 5, orq_fac = 6
    integer, parameter :: bspc_bsploc = 7, bspc_bspdir = 8, bspc_bspfrq = 9
    integer, parameter :: obst_trcf1d = 10, obst_trcf2d = 11, obst_igfrqd = 12
    integer, parameter :: obst_xcrp = 13, obst_ycrp = 14
contains
    function ops_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(opsdat), pointer :: node
        integer :: i
        node => fops
        do i = 2, n
            node => node%nextops
        end do
    end function

    function orq_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(orqdat), pointer :: node
        integer :: i
        node => forq
        do i = 2, n
            node => node%nextorq
        end do
    end function

    function bspc_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(bspcdat), pointer :: node
        integer :: i
        node => fbndfil
        do i = 2, n
            node => node%nextbspc
        end do
    end function

    function bs_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(bsdat), pointer :: node
        integer :: i
        node => fbs
        do i = 2, n
            node => node%nextbs
        end do
    end function

    function bgp_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(bgpdat), pointer :: node
        integer :: i
        node => fbgp
        do i = 2, n
            node => node%nextbgp
        end do
    end function

    function obst_node(n) result(node)
        integer(c_int), intent(in) :: n
        type(obstdat), pointer :: node
        integer :: i
        node => fobstac
        do i = 2, n
            node => node%nextobst
        end do
    end function

    ! The number of nodes, counting the head.
    function lists_ops_count() result(count) bind(c, name="lists_ops_count")
        integer(c_int) :: count
        type(opsdat), pointer :: node
        count = 1
        node => fops
        do while (associated(node%nextops))
            count = count + 1
            node => node%nextops
        end do
    end function

    function lists_orq_count() result(count) bind(c, name="lists_orq_count")
        integer(c_int) :: count
        type(orqdat), pointer :: node
        count = 1
        node => forq
        do while (associated(node%nextorq))
            count = count + 1
            node => node%nextorq
        end do
    end function

    function lists_bspc_count() result(count) bind(c, name="lists_bspc_count")
        integer(c_int) :: count
        type(bspcdat), pointer :: node
        count = 1
        node => fbndfil
        do while (associated(node%nextbspc))
            count = count + 1
            node => node%nextbspc
        end do
    end function

    function lists_bs_count() result(count) bind(c, name="lists_bs_count")
        integer(c_int) :: count
        type(bsdat), pointer :: node
        count = 1
        node => fbs
        do while (associated(node%nextbs))
            count = count + 1
            node => node%nextbs
        end do
    end function

    function lists_bgp_count() result(count) bind(c, name="lists_bgp_count")
        integer(c_int) :: count
        type(bgpdat), pointer :: node
        count = 1
        node => fbgp
        do while (associated(node%nextbgp))
            count = count + 1
            node => node%nextbgp
        end do
    end function

    function lists_obst_count() result(count) bind(c, name="lists_obst_count")
        integer(c_int) :: count
        type(obstdat), pointer :: node
        count = 1
        node => fobstac
        do while (associated(node%nextobst))
            count = count + 1
            node => node%nextobst
        end do
    end function

    ! Leaves the head and count-1 new nodes, with every pointer component
    ! nullified. The module cursors COPS and CUBGP point at the last node, as
    ! after SWAN's own appends.
    subroutine lists_ops_resize(count) bind(c, name="lists_ops_resize")
        integer(c_int), value :: count
        type(opsdat), pointer :: node
        integer :: n
        nullify(fops%xp, fops%yp, fops%xq, fops%yq, fops%nextops)
        cops => fops
        do n = 2, count
            allocate(node)
            nullify(node%xp, node%yp, node%xq, node%yq, node%nextops)
            cops%nextops => node
            cops => node
        end do
    end subroutine

    subroutine lists_orq_resize(count) bind(c, name="lists_orq_resize")
        integer(c_int), value :: count
        type(orqdat), pointer :: node, last
        integer :: n
        nullify(forq%ivtyp, forq%fac, forq%nextorq)
        last => forq
        do n = 2, count
            allocate(node)
            nullify(node%ivtyp, node%fac, node%nextorq)
            last%nextorq => node
            last => node
        end do
    end subroutine

    subroutine lists_bspc_resize(count) bind(c, name="lists_bspc_resize")
        integer(c_int), value :: count
        type(bspcdat), pointer :: node, last
        integer :: n
        nullify(fbndfil%bsploc, fbndfil%bspdir, fbndfil%bspfrq, fbndfil%nextbspc)
        last => fbndfil
        do n = 2, count
            allocate(node)
            nullify(node%bsploc, node%bspdir, node%bspfrq, node%nextbspc)
            last%nextbspc => node
            last => node
        end do
    end subroutine

    subroutine lists_bs_resize(count) bind(c, name="lists_bs_resize")
        integer(c_int), value :: count
        type(bsdat), pointer :: node, last
        integer :: n
        nullify(fbs%nextbs)
        last => fbs
        do n = 2, count
            allocate(node)
            nullify(node%nextbs)
            last%nextbs => node
            last => node
        end do
    end subroutine

    subroutine lists_bgp_resize(count) bind(c, name="lists_bgp_resize")
        integer(c_int), value :: count
        type(bgpdat), pointer :: node
        integer :: n
        nullify(fbgp%nextbgp)
        cubgp => fbgp
        do n = 2, count
            allocate(node)
            nullify(node%nextbgp)
            cubgp%nextbgp => node
            cubgp => node
        end do
    end subroutine

    subroutine lists_obst_resize(count) bind(c, name="lists_obst_resize")
        integer(c_int), value :: count
        type(obstdat), pointer :: node, last
        integer :: n
        nullify(fobstac%trcf1d, fobstac%trcf2d, fobstac%igfrqd, fobstac%xcrp, fobstac%ycrp, &
                fobstac%nextobst)
        last => fobstac
        do n = 2, count
            allocate(node)
            nullify(node%trcf1d, node%trcf2d, node%igfrqd, node%xcrp, node%ycrp, node%nextobst)
            last%nextobst => node
            last => node
        end do
    end subroutine

    ! The fields of node n other than its pointers.
    subroutine lists_ops_get(n, pstype, psname, opi, opr, mip) bind(c, name="lists_ops_get")
        integer(c_int), value :: n
        character(kind=c_char), intent(out) :: pstype(1), psname(8)
        integer(c_int), intent(out) :: opi(2), mip
        real(c_float), intent(out) :: opr(5)
        type(opsdat), pointer :: node
        node => ops_node(n)
        pstype = transfer(node%pstype, pstype)
        psname = transfer(node%psname, psname)
        opi = node%opi
        opr = node%opr
        mip = node%mip
    end subroutine

    subroutine lists_ops_set(n, pstype, psname, opi, opr, mip) bind(c, name="lists_ops_set")
        integer(c_int), value :: n, mip
        character(kind=c_char), intent(in) :: pstype(1), psname(8)
        integer(c_int), intent(in) :: opi(2)
        real(c_float), intent(in) :: opr(5)
        type(opsdat), pointer :: node
        node => ops_node(n)
        node%pstype = transfer(pstype, node%pstype)
        node%psname = transfer(psname, node%psname)
        node%opi = opi
        node%opr = opr
        node%mip = mip
    end subroutine

    subroutine lists_orq_get(n, rqtype, psname, oqi, oqr) bind(c, name="lists_orq_get")
        integer(c_int), value :: n
        character(kind=c_char), intent(out) :: rqtype(4), psname(8)
        integer(c_int), intent(out) :: oqi(4)
        real(c_double), intent(out) :: oqr(2)
        type(orqdat), pointer :: node
        node => orq_node(n)
        rqtype = transfer(node%rqtype, rqtype)
        psname = transfer(node%psname, psname)
        oqi = node%oqi
        oqr = node%oqr
    end subroutine

    subroutine lists_orq_set(n, rqtype, psname, oqi, oqr) bind(c, name="lists_orq_set")
        integer(c_int), value :: n
        character(kind=c_char), intent(in) :: rqtype(4), psname(8)
        integer(c_int), intent(in) :: oqi(4)
        real(c_double), intent(in) :: oqr(2)
        type(orqdat), pointer :: node
        node => orq_node(n)
        node%rqtype = transfer(rqtype, node%rqtype)
        node%psname = transfer(psname, node%psname)
        node%oqi = oqi
        node%oqr = oqr
    end subroutine

    subroutine lists_bspc_get(n, bfiled) bind(c, name="lists_bspc_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: bfiled(20)
        type(bspcdat), pointer :: node
        node => bspc_node(n)
        bfiled = node%bfiled
    end subroutine

    subroutine lists_bspc_set(n, bfiled) bind(c, name="lists_bspc_set")
        integer(c_int), value :: n
        integer(c_int), intent(in) :: bfiled(20)
        type(bspcdat), pointer :: node
        node => bspc_node(n)
        node%bfiled = bfiled
    end subroutine

    subroutine lists_bs_get(n, nbs, fshape, dshape, spparm) bind(c, name="lists_bs_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: nbs, fshape, dshape
        real(c_float), intent(out) :: spparm(4)
        type(bsdat), pointer :: node
        node => bs_node(n)
        nbs = node%nbs
        fshape = node%fshape
        dshape = node%dshape
        spparm = node%spparm
    end subroutine

    subroutine lists_bs_set(n, nbs, fshape, dshape, spparm) bind(c, name="lists_bs_set")
        integer(c_int), value :: n, nbs, fshape, dshape
        real(c_float), intent(in) :: spparm(4)
        type(bsdat), pointer :: node
        node => bs_node(n)
        node%nbs = nbs
        node%fshape = fshape
        node%dshape = dshape
        node%spparm = spparm
    end subroutine

    subroutine lists_bgp_get(n, bgp) bind(c, name="lists_bgp_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: bgp(6)
        type(bgpdat), pointer :: node
        node => bgp_node(n)
        bgp = node%bgp
    end subroutine

    subroutine lists_bgp_set(n, bgp) bind(c, name="lists_bgp_set")
        integer(c_int), value :: n
        integer(c_int), intent(in) :: bgp(6)
        type(bgpdat), pointer :: node
        node => bgp_node(n)
        node%bgp = bgp
    end subroutine

    ! RFTYP1-3 travel as rftyp(3) and FBTYP1-2 as fbtyp(2).
    subroutine lists_obst_get(n, trtype, trcoef, rftyp, rfcoef, fbtyp, fbcoef, igtyp, igcoef, &
                              ncrpts) bind(c, name="lists_obst_get")
        integer(c_int), value :: n
        integer(c_int), intent(out) :: trtype, rftyp(3), fbtyp(2), igtyp, ncrpts
        real(c_float), intent(out) :: trcoef(3), rfcoef(6), fbcoef(3), igcoef(7)
        type(obstdat), pointer :: node
        node => obst_node(n)
        trtype = node%trtype
        trcoef = node%trcoef
        rftyp = [node%rftyp1, node%rftyp2, node%rftyp3]
        rfcoef = node%rfcoef
        fbtyp = [node%fbtyp1, node%fbtyp2]
        fbcoef = node%fbcoef
        igtyp = node%igtyp
        igcoef = node%igcoef
        ncrpts = node%ncrpts
    end subroutine

    subroutine lists_obst_set(n, trtype, trcoef, rftyp, rfcoef, fbtyp, fbcoef, igtyp, igcoef, &
                              ncrpts) bind(c, name="lists_obst_set")
        integer(c_int), value :: n, trtype, igtyp, ncrpts
        integer(c_int), intent(in) :: rftyp(3), fbtyp(2)
        real(c_float), intent(in) :: trcoef(3), rfcoef(6), fbcoef(3), igcoef(7)
        type(obstdat), pointer :: node
        node => obst_node(n)
        node%trtype = trtype
        node%trcoef = trcoef
        node%rftyp1 = rftyp(1)
        node%rftyp2 = rftyp(2)
        node%rftyp3 = rftyp(3)
        node%rfcoef = rfcoef
        node%fbtyp1 = fbtyp(1)
        node%fbtyp2 = fbtyp(2)
        node%fbcoef = fbcoef
        node%igtyp = igtyp
        node%igcoef = igcoef
        node%ncrpts = ncrpts
    end subroutine

    ! Whether pointer component `component` of node n is associated and, if
    ! it is, its bounds and the address of its first element (C_NULL_PTR when
    ! it is empty).
    function lists_array_get(component, n, lower, upper, address) result(is_associated) &
            bind(c, name="lists_array_get")
        integer(c_int), value :: component, n
        integer(c_int), intent(out) :: lower(2), upper(2)
        type(c_ptr), intent(out) :: address
        integer(c_int) :: is_associated
        type(opsdat), pointer :: ops
        type(orqdat), pointer :: orq
        type(bspcdat), pointer :: bspc
        type(obstdat), pointer :: obst
        is_associated = 0
        lower = 1
        upper = 0
        address = c_null_ptr
        select case (component)
        case (ops_xp)
            ops => ops_node(n)
            call real1(ops%xp)
        case (ops_yp)
            ops => ops_node(n)
            call real1(ops%yp)
        case (ops_xq)
            ops => ops_node(n)
            call real1(ops%xq)
        case (ops_yq)
            ops => ops_node(n)
            call real1(ops%yq)
        case (orq_ivtyp)
            orq => orq_node(n)
            call int1(orq%ivtyp)
        case (orq_fac)
            orq => orq_node(n)
            call real1(orq%fac)
        case (bspc_bsploc)
            bspc => bspc_node(n)
            call int1(bspc%bsploc)
        case (bspc_bspdir)
            bspc => bspc_node(n)
            call real1(bspc%bspdir)
        case (bspc_bspfrq)
            bspc => bspc_node(n)
            call real1(bspc%bspfrq)
        case (obst_trcf1d)
            obst => obst_node(n)
            call real1(obst%trcf1d)
        case (obst_trcf2d)
            obst => obst_node(n)
            call real2(obst%trcf2d)
        case (obst_igfrqd)
            obst => obst_node(n)
            call real1(obst%igfrqd)
        case (obst_xcrp)
            obst => obst_node(n)
            call real1(obst%xcrp)
        case (obst_ycrp)
            obst => obst_node(n)
            call real1(obst%ycrp)
        end select
    contains
        subroutine real1(a)
            real, pointer, intent(in) :: a(:)
            if (.not. associated(a)) return
            is_associated = 1
            lower(1) = lbound(a, 1)
            upper(1) = ubound(a, 1)
            if (size(a) > 0) address = c_loc(a(lower(1)))
        end subroutine

        subroutine int1(a)
            integer, pointer, intent(in) :: a(:)
            if (.not. associated(a)) return
            is_associated = 1
            lower(1) = lbound(a, 1)
            upper(1) = ubound(a, 1)
            if (size(a) > 0) address = c_loc(a(lower(1)))
        end subroutine

        subroutine real2(a)
            real, pointer, intent(in) :: a(:, :)
            if (.not. associated(a)) return
            is_associated = 1
            lower = lbound(a)
            upper = ubound(a)
            if (size(a) > 0) address = c_loc(a(lower(1), lower(2)))
        end subroutine
    end function

    ! Allocates pointer component `component` of node n with the given bounds
    ! and returns the address of its first element (C_NULL_PTR when it is
    ! empty).
    function lists_array_allocate(component, n, lower, upper) result(address) &
            bind(c, name="lists_array_allocate")
        integer(c_int), value :: component, n
        integer(c_int), intent(in) :: lower(2), upper(2)
        type(c_ptr) :: address
        type(opsdat), pointer :: ops
        type(orqdat), pointer :: orq
        type(bspcdat), pointer :: bspc
        type(obstdat), pointer :: obst
        address = c_null_ptr
        select case (component)
        case (ops_xp)
            ops => ops_node(n)
            call real1(ops%xp)
        case (ops_yp)
            ops => ops_node(n)
            call real1(ops%yp)
        case (ops_xq)
            ops => ops_node(n)
            call real1(ops%xq)
        case (ops_yq)
            ops => ops_node(n)
            call real1(ops%yq)
        case (orq_ivtyp)
            orq => orq_node(n)
            call int1(orq%ivtyp)
        case (orq_fac)
            orq => orq_node(n)
            call real1(orq%fac)
        case (bspc_bsploc)
            bspc => bspc_node(n)
            call int1(bspc%bsploc)
        case (bspc_bspdir)
            bspc => bspc_node(n)
            call real1(bspc%bspdir)
        case (bspc_bspfrq)
            bspc => bspc_node(n)
            call real1(bspc%bspfrq)
        case (obst_trcf1d)
            obst => obst_node(n)
            call real1(obst%trcf1d)
        case (obst_trcf2d)
            obst => obst_node(n)
            call real2(obst%trcf2d)
        case (obst_igfrqd)
            obst => obst_node(n)
            call real1(obst%igfrqd)
        case (obst_xcrp)
            obst => obst_node(n)
            call real1(obst%xcrp)
        case (obst_ycrp)
            obst => obst_node(n)
            call real1(obst%ycrp)
        end select
    contains
        subroutine real1(a)
            real, pointer, intent(inout) :: a(:)
            allocate(a(lower(1):upper(1)))
            if (size(a) > 0) address = c_loc(a(lower(1)))
        end subroutine

        subroutine int1(a)
            integer, pointer, intent(inout) :: a(:)
            allocate(a(lower(1):upper(1)))
            if (size(a) > 0) address = c_loc(a(lower(1)))
        end subroutine

        subroutine real2(a)
            real, pointer, intent(inout) :: a(:, :)
            allocate(a(lower(1):upper(1), lower(2):upper(2)))
            if (size(a) > 0) address = c_loc(a(lower(1), lower(2)))
        end subroutine
    end function
end module
