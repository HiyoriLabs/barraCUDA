! BarraCUDA
! Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
!
! SPDX-License-Identifier: GPL-3.0-or-later

! Entry points to SWAN's generic DELETE on the head of each list, for
! program/delete_test.cpp: the heads are module variables of derived type,
! which C++ cannot name.

subroutine probe_delete_fops() bind(c, name="probe_delete_fops")
    use outp_data, only: fops, delete
    implicit none
    call delete(fops)
end subroutine probe_delete_fops

subroutine probe_delete_forq() bind(c, name="probe_delete_forq")
    use outp_data, only: forq, delete
    implicit none
    call delete(forq)
end subroutine probe_delete_forq

subroutine probe_delete_fbndfil() bind(c, name="probe_delete_fbndfil")
    use m_bndspec, only: fbndfil, delete
    implicit none
    call delete(fbndfil)
end subroutine probe_delete_fbndfil

subroutine probe_delete_fbs() bind(c, name="probe_delete_fbs")
    use m_bndspec, only: fbs, delete
    implicit none
    call delete(fbs)
end subroutine probe_delete_fbs

subroutine probe_delete_fbgp() bind(c, name="probe_delete_fbgp")
    use m_bndspec, only: fbgp, delete
    implicit none
    call delete(fbgp)
end subroutine probe_delete_fbgp
