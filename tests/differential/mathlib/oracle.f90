! The correctly rounded results that the math shim must give, for
! correct_rounding_test.cpp. gfortran evaluates an intrinsic of constant
! arguments at compile time with MPFR, which rounds correctly, so each result
! array here holds the correctly rounded value of its inputs, computed by the
! compiler rather than by any math library.
!
! Each function has two sets of inputs:
!
! - n samples, bit patterns spread over its domain by a Weyl sequence, with
!   every other one negated where the domain is symmetric. The domains keep
!   every result finite and normal, because gfortran rejects a constant
!   expression that overflows, underflows or is invalid, and it cannot raise
!   a negative number to a real power;
! - hard inputs: worst cases from CORE-MATH's binary64 *.wc files and its
!   atan2f.wc and powf.wc, at the commit third_party/core-math holds; the
!   arguments that its sinf, cosf and tanf look up in tables, because their
!   results lie closest to a rounding boundary; exact powers of ten for
!   log10f; and arguments on which Ubuntu 24.04's glibc 2.39 does not round
!   correctly, found by comparing it with CORE-MATH on random inputs.
!
! Twenty-six of atan2.wc's worst cases are left out: on those, CORE-MATH's
! atan2 cannot decide the rounding, and it prints a message and calls exit.
!
! The ref_ functions evaluate each intrinsic at run time, compiled with the
! reference's flags, so the tests also see what the reference calls.
module mathlib_oracle
    use iso_c_binding, only: c_float, c_double, c_int
    use iso_fortran_env, only: int32, int64
    implicit none
    integer :: i
    integer, parameter :: n = 1024
    integer, parameter :: idx(n) = [(i, i = 1, n)]
    ! Multipliers of the Weyl sequences: odd, about 2**32 and 2**53 times the
    ! golden ratio's and sqrt(2)'s fractional parts, and small enough that
    ! n times them fits in 64 bits.
    integer(int64), parameter :: k32 = 2654435761_int64, k32b = 1779033703_int64
    integer(int64), parameter :: k64 = int(z'1E3779B97F4A7D', int64)
    integer(int64), parameter :: k64b = int(z'16A09E667F3BCD', int64)

    ! The sampled domains, as bit patterns of their positive bounds.
    ! wide32: 2**-100 to the largest float, either sign.
    integer(int32), parameter :: wide32_bits(n) = int(int(z'0D800000', int64) &
        + mod(idx * k32, int(z'7F7FFFFF', int64) - int(z'0D800000', int64) + 1), int32)
    real(c_float), parameter :: wide32(n) = &
        transfer(merge(ibset(wide32_bits, 31), wide32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! unit32: 2**-30 to 1, either sign.
    integer(int32), parameter :: unit32_bits(n) = int(int(z'30800000', int64) &
        + mod(idx * k32, int(z'3F800000', int64) - int(z'30800000', int64) + 1), int32)
    real(c_float), parameter :: unit32(n) = &
        transfer(merge(ibset(unit32_bits, 31), unit32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! hyp32: 2**-100 to 88.5, below where coshf overflows, either sign.
    integer(int32), parameter :: hyp32_bits(n) = int(int(z'0D800000', int64) &
        + mod(idx * k32, int(z'42B10000', int64) - int(z'0D800000', int64) + 1), int32)
    real(c_float), parameter :: hyp32(n) = &
        transfer(merge(ibset(hyp32_bits, 31), hyp32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! exp32: 2**-100 to 87.3, below where expf underflows, either sign.
    integer(int32), parameter :: exp32_bits(n) = int(int(z'0D800000', int64) &
        + mod(idx * k32, int(z'42AE999A', int64) - int(z'0D800000', int64) + 1), int32)
    real(c_float), parameter :: exp32(n) = &
        transfer(merge(ibset(exp32_bits, 31), exp32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! log32: the smallest normal float to the largest.
    integer(int32), parameter :: log32_bits(n) = int(int(z'00800000', int64) &
        + mod(idx * k32, int(z'7F7FFFFF', int64) - int(z'00800000', int64) + 1), int32)
    real(c_float), parameter :: log32(n) = transfer(log32_bits, 1._c_float, n)
    ! powx32: 2**-20 to 2**20.
    integer(int32), parameter :: powx32_bits(n) = int(int(z'35800000', int64) &
        + mod(idx * k32, int(z'49800000', int64) - int(z'35800000', int64) + 1), int32)
    real(c_float), parameter :: powx32(n) = transfer(powx32_bits, 1._c_float, n)
    ! powy32: 2**-20 to 6, so that powx32**powy32 stays normal, either sign.
    integer(int32), parameter :: powy32_bits(n) = int(int(z'35800000', int64) &
        + mod(idx * k32b, int(z'40C00000', int64) - int(z'35800000', int64) + 1), int32)
    real(c_float), parameter :: powy32(n) = &
        transfer(merge(ibset(powy32_bits, 31), powy32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! atan2y32: 2**-50 to 2**50, either sign.
    integer(int32), parameter :: atan2y32_bits(n) = int(int(z'26800000', int64) &
        + mod(idx * k32, int(z'58800000', int64) - int(z'26800000', int64) + 1), int32)
    real(c_float), parameter :: atan2y32(n) = &
        transfer(merge(ibset(atan2y32_bits, 31), atan2y32_bits, mod(idx, 2) == 0), 1._c_float, n)
    ! atan2x32: 2**-50 to 2**50, its sign independent of atan2y32, either sign.
    integer(int32), parameter :: atan2x32_bits(n) = int(int(z'26800000', int64) &
        + mod(idx * k32b, int(z'58800000', int64) - int(z'26800000', int64) + 1), int32)
    real(c_float), parameter :: atan2x32(n) = &
        transfer(merge(ibset(atan2x32_bits, 31), atan2x32_bits, mod(idx / 2, 2) == 0), 1._c_float, n)
    ! wide64: 2**-500 to the largest double, either sign.
    integer(int64), parameter :: wide64_bits(n) = int(z'20B0000000000000', int64) &
        + mod(idx * k64, int(z'7FEFFFFFFFFFFFFF', int64) - int(z'20B0000000000000', int64) + 1)
    real(c_double), parameter :: wide64(n) = &
        transfer(merge(ibset(wide64_bits, 63), wide64_bits, mod(idx, 2) == 0), 1._c_double, n)
    ! log64: the smallest normal double to about 2**880.
    integer(int64), parameter :: log64_bits(n) = int(z'0010000000000000', int64) &
        + mod(idx * k64, int(z'7FEFFFFFFFFFFFFF', int64) - int(z'0010000000000000', int64) + 1)
    real(c_double), parameter :: log64(n) = transfer(log64_bits, 1._c_double, n)
    ! powx64: 2**-60 to 2**60.
    integer(int64), parameter :: powx64_bits(n) = int(z'3C30000000000000', int64) &
        + mod(idx * k64, int(z'43B0000000000000', int64) - int(z'3C30000000000000', int64) + 1)
    real(c_double), parameter :: powx64(n) = transfer(powx64_bits, 1._c_double, n)
    ! powy64: 2**-40 to 16, so that powx64**powy64 stays normal, either sign.
    integer(int64), parameter :: powy64_bits(n) = int(z'3D70000000000000', int64) &
        + mod(idx * k64b, int(z'4030000000000000', int64) - int(z'3D70000000000000', int64) + 1)
    real(c_double), parameter :: powy64(n) = &
        transfer(merge(ibset(powy64_bits, 63), powy64_bits, mod(idx, 2) == 0), 1._c_double, n)
    ! atan2y64: 2**-400 to 2**400, either sign.
    integer(int64), parameter :: atan2y64_bits(n) = int(z'26F0000000000000', int64) &
        + mod(idx * k64, int(z'58F0000000000000', int64) - int(z'26F0000000000000', int64) + 1)
    real(c_double), parameter :: atan2y64(n) = &
        transfer(merge(ibset(atan2y64_bits, 63), atan2y64_bits, mod(idx, 2) == 0), 1._c_double, n)
    ! atan2x64: 2**-400 to 2**400, its sign independent of atan2y64, either sign.
    integer(int64), parameter :: atan2x64_bits(n) = int(z'26F0000000000000', int64) &
        + mod(idx * k64b, int(z'58F0000000000000', int64) - int(z'26F0000000000000', int64) + 1)
    real(c_double), parameter :: atan2x64(n) = &
        transfer(merge(ibset(atan2x64_bits, 63), atan2x64_bits, mod(idx / 2, 2) == 0), 1._c_double, n)
    ! hypotx64: 2**-500 to 2**500, either sign.
    integer(int64), parameter :: hypotx64_bits(n) = int(z'20B0000000000000', int64) &
        + mod(idx * k64, int(z'5F30000000000000', int64) - int(z'20B0000000000000', int64) + 1)
    real(c_double), parameter :: hypotx64(n) = &
        transfer(merge(ibset(hypotx64_bits, 63), hypotx64_bits, mod(idx, 2) == 0), 1._c_double, n)
    ! hypoty64: 2**-500 to 2**500, its sign independent of hypotx64, either sign.
    integer(int64), parameter :: hypoty64_bits(n) = int(z'20B0000000000000', int64) &
        + mod(idx * k64b, int(z'5F30000000000000', int64) - int(z'20B0000000000000', int64) + 1)
    real(c_double), parameter :: hypoty64(n) = &
        transfer(merge(ibset(hypoty64_bits, 63), hypoty64_bits, mod(idx / 2, 2) == 0), 1._c_double, n)

    ! Each function's inputs, the samples then the hard ones, and the
    ! correctly rounded results.

    real(c_float), parameter :: acosf_hard(24) = [real(z'BDFF5B8A', c_float), &
        real(z'BF2767A6', c_float), real(z'3EF71CE0', c_float), real(z'3F103F39', c_float), &
        real(z'BDF2315F', c_float), real(z'BD9D13E6', c_float), real(z'BF697333', c_float), &
        real(z'BF50C91A', c_float), real(z'BDDD1F7D', c_float), real(z'BEBE2609', c_float), &
        real(z'BE5BE4EF', c_float), real(z'BE962213', c_float), real(z'3EBF85A8', c_float), &
        real(z'3EF95755', c_float), real(z'BE062BD3', c_float), real(z'3E015D1F', c_float), &
        real(z'3E9C6914', c_float), real(z'3E2FE58A', c_float), real(z'3ECD2913', c_float), &
        real(z'BE8CFC6F', c_float), real(z'BE5CE20C', c_float), real(z'3EEA61F8', c_float), &
        real(z'BE8A0CE3', c_float), real(z'BEFFF6F4', c_float)]
    integer(c_int), bind(c, name="oracle_acosf_n") :: acosf_n = n + size(acosf_hard)
    real(c_float), bind(c, name="oracle_acosf_x") :: acosf_x(n + size(acosf_hard)) = &
        [unit32, acosf_hard]
    real(c_float), bind(c, name="oracle_acosf_r") :: acosf_r(n + size(acosf_hard)) = &
        acos([unit32, acosf_hard])

    real(c_float), parameter :: asinf_hard(24) = [real(z'BF4D4221', c_float), &
        real(z'3DF54CE2', c_float), real(z'3F2B76FF', c_float), real(z'3F775959', c_float), &
        real(z'BCFDC88B', c_float), real(z'3F2A3821', c_float), real(z'BE026A33', c_float), &
        real(z'BD8AE1C9', c_float), real(z'3DA1B0ED', c_float), real(z'3E1CAF11', c_float), &
        real(z'BE55BD0C', c_float), real(z'BF6B9E2C', c_float), real(z'BF773B75', c_float), &
        real(z'BF560E64', c_float), real(z'3DFBD4D1', c_float), real(z'3CBC465D', c_float), &
        real(z'BDF45BAE', c_float), real(z'BE2B9439', c_float), real(z'BD286B21', c_float), &
        real(z'BDAEAD99', c_float), real(z'3CF0B207', c_float), real(z'BEFBBBC8', c_float), &
        real(z'3F77FC04', c_float), real(z'BDCBB3D7', c_float)]
    integer(c_int), bind(c, name="oracle_asinf_n") :: asinf_n = n + size(asinf_hard)
    real(c_float), bind(c, name="oracle_asinf_x") :: asinf_x(n + size(asinf_hard)) = &
        [unit32, asinf_hard]
    real(c_float), bind(c, name="oracle_asinf_r") :: asinf_r(n + size(asinf_hard)) = &
        asin([unit32, asinf_hard])

    real(c_float), parameter :: atanf_hard(24) = [real(z'C04E52CB', c_float), &
        real(z'4C15DE01', c_float), real(z'4C0D8230', c_float), real(z'BF29DD5E', c_float), &
        real(z'41545B0F', c_float), real(z'BF1A9912', c_float), real(z'4C3C83DC', c_float), &
        real(z'C04AD7CD', c_float), real(z'CC265AF7', c_float), real(z'4C16E845', c_float), &
        real(z'BF3D8799', c_float), real(z'C04CC251', c_float), real(z'4C256B9A', c_float), &
        real(z'CC5946E4', c_float), real(z'BEF4048E', c_float), real(z'CC510555', c_float), &
        real(z'409FFF22', c_float), real(z'3EBE42A7', c_float), real(z'CC09E87D', c_float), &
        real(z'CC482DC8', c_float), real(z'CC069720', c_float), real(z'4C2DA67C', c_float), &
        real(z'40D2CF8C', c_float), real(z'4C2CFD9C', c_float)]
    integer(c_int), bind(c, name="oracle_atanf_n") :: atanf_n = n + size(atanf_hard)
    real(c_float), bind(c, name="oracle_atanf_x") :: atanf_x(n + size(atanf_hard)) = &
        [wide32, atanf_hard]
    real(c_float), bind(c, name="oracle_atanf_r") :: atanf_r(n + size(atanf_hard)) = &
        atan([wide32, atanf_hard])

    real(c_float), parameter :: cosf_hard(34) = [real(z'4096CBE4', c_float), &
        real(z'C096CBE4', c_float), real(z'5922AA80', c_float), real(z'D922AA80', c_float), &
        real(z'5AA4542C', c_float), real(z'DAA4542C', c_float), real(z'5F18B878', c_float), &
        real(z'DF18B878', c_float), real(z'6115CB11', c_float), real(z'E115CB11', c_float), &
        real(z'7A92826C', c_float), real(z'EA12A968', c_float), real(z'EDF6DB61', c_float), &
        real(z'7CB105D0', c_float), real(z'C89B82CB', c_float), real(z'EBAFBA83', c_float), &
        real(z'3F4E313F', c_float), real(z'FA062785', c_float), real(z'537C10F5', c_float), &
        real(z'7DCB4E67', c_float), real(z'52FDDD5F', c_float), real(z'5F53945E', c_float), &
        real(z'DBB49050', c_float), real(z'ECD3BE2D', c_float), real(z'749413E8', c_float), &
        real(z'ED1D4623', c_float), real(z'C4D6445F', c_float), real(z'F0B40E20', c_float), &
        real(z'E0764B2A', c_float), real(z'6B935FAD', c_float), real(z'647D42E9', c_float), &
        real(z'E0DBDD97', c_float), real(z'C385F385', c_float), real(z'ED142D44', c_float)]
    integer(c_int), bind(c, name="oracle_cosf_n") :: cosf_n = n + size(cosf_hard)
    real(c_float), bind(c, name="oracle_cosf_x") :: cosf_x(n + size(cosf_hard)) = &
        [wide32, cosf_hard]
    real(c_float), bind(c, name="oracle_cosf_r") :: cosf_r(n + size(cosf_hard)) = &
        cos([wide32, cosf_hard])

    real(c_float), parameter :: coshf_hard(24) = [real(z'BF977F8E', c_float), &
        real(z'BF37605E', c_float), real(z'BF847C06', c_float), real(z'3E6794D1', c_float), &
        real(z'BFA70835', c_float), real(z'3F70E375', c_float), real(z'C0887663', c_float), &
        real(z'400F8A8B', c_float), real(z'C016AA51', c_float), real(z'3FEEF9FD', c_float), &
        real(z'40D1329E', c_float), real(z'3F3C9BE9', c_float), real(z'C0D07B84', c_float), &
        real(z'BF66BE38', c_float), real(z'3EC840ED', c_float), real(z'3F593034', c_float), &
        real(z'C0156DE4', c_float), real(z'C100A944', c_float), real(z'C10A30B0', c_float), &
        real(z'3F83B370', c_float), real(z'BF7E5181', c_float), real(z'3F0CC151', c_float), &
        real(z'3FC4B8D9', c_float), real(z'BF3D5C9B', c_float)]
    integer(c_int), bind(c, name="oracle_coshf_n") :: coshf_n = n + size(coshf_hard)
    real(c_float), bind(c, name="oracle_coshf_x") :: coshf_x(n + size(coshf_hard)) = &
        [hyp32, coshf_hard]
    real(c_float), bind(c, name="oracle_coshf_r") :: coshf_r(n + size(coshf_hard)) = &
        cosh([hyp32, coshf_hard])

    real(c_float), parameter :: expf_hard(24) = [real(z'C1770122', c_float), &
        real(z'41045DBD', c_float), real(z'BF3FF037', c_float), real(z'C0BA4523', c_float), &
        real(z'3DEA99EA', c_float), real(z'C163D1CF', c_float), real(z'3CD8B1EA', c_float), &
        real(z'3D09A9A7', c_float), real(z'4026C12B', c_float), real(z'BC823FFE', c_float), &
        real(z'3FC41D0D', c_float), real(z'BC576A93', c_float), real(z'BB88C9BD', c_float), &
        real(z'C20F725A', c_float), real(z'3F08A45D', c_float), real(z'BBAD373F', c_float), &
        real(z'BB565722', c_float), real(z'BBFC2F0A', c_float), real(z'BDBF5BEB', c_float), &
        real(z'3DC94846', c_float), real(z'C03D950C', c_float), real(z'3E91F235', c_float), &
        real(z'429572AC', c_float), real(z'BE6CF527', c_float)]
    integer(c_int), bind(c, name="oracle_expf_n") :: expf_n = n + size(expf_hard)
    real(c_float), bind(c, name="oracle_expf_x") :: expf_x(n + size(expf_hard)) = &
        [exp32, expf_hard]
    real(c_float), bind(c, name="oracle_expf_r") :: expf_r(n + size(expf_hard)) = &
        exp([exp32, expf_hard])

    real(c_float), parameter :: logf_hard(24) = [real(z'3EFBE2AA', c_float), &
        real(z'3C897898', c_float), real(z'3F94F733', c_float), real(z'3F7B4658', c_float), &
        real(z'3A1D54F1', c_float), real(z'3F64783C', c_float), real(z'44A4D21E', c_float), &
        real(z'1249C3CE', c_float), real(z'39EB0D4E', c_float), real(z'323AACD8', c_float), &
        real(z'3F61BB5A', c_float), real(z'46627756', c_float), real(z'3F8193D2', c_float), &
        real(z'3F813975', c_float), real(z'593249DC', c_float), real(z'2E93D5A9', c_float), &
        real(z'3F8D1882', c_float), real(z'458AEC76', c_float), real(z'40C15C53', c_float), &
        real(z'25AB39E0', c_float), real(z'3DBC0D76', c_float), real(z'3F827900', c_float), &
        real(z'648AD539', c_float), real(z'4812F276', c_float)]
    integer(c_int), bind(c, name="oracle_logf_n") :: logf_n = n + size(logf_hard)
    real(c_float), bind(c, name="oracle_logf_x") :: logf_x(n + size(logf_hard)) = &
        [log32, logf_hard]
    real(c_float), bind(c, name="oracle_logf_r") :: logf_r(n + size(logf_hard)) = &
        log([log32, logf_hard])

    real(c_float), parameter :: log10f_hard(34) = [real(z'41200000', c_float), &
        real(z'42C80000', c_float), real(z'447A0000', c_float), real(z'461C4000', c_float), &
        real(z'47C35000', c_float), real(z'49742400', c_float), real(z'4B189680', c_float), &
        real(z'4CBEBC20', c_float), real(z'4E6E6B28', c_float), real(z'501502F9', c_float), &
        real(z'3F6B0B54', c_float), real(z'3FD6B1F7', c_float), real(z'3C813EE8', c_float), &
        real(z'0C41371B', c_float), real(z'40ECD6E9', c_float), real(z'529B72E2', c_float), &
        real(z'3FA48261', c_float), real(z'3F3B0880', c_float), real(z'41D62701', c_float), &
        real(z'40E839FC', c_float), real(z'3FBAB254', c_float), real(z'15B9BF98', c_float), &
        real(z'3FA7014D', c_float), real(z'3FC503AE', c_float), real(z'3F9E91E2', c_float), &
        real(z'40C0241A', c_float), real(z'3F3080A3', c_float), real(z'2A8A526D', c_float), &
        real(z'4131E4BD', c_float), real(z'475CAEC3', c_float), real(z'3BC6F83E', c_float), &
        real(z'425EF306', c_float), real(z'3B9B7506', c_float), real(z'40B330B7', c_float)]
    integer(c_int), bind(c, name="oracle_log10f_n") :: log10f_n = n + size(log10f_hard)
    real(c_float), bind(c, name="oracle_log10f_x") :: log10f_x(n + size(log10f_hard)) = &
        [log32, log10f_hard]
    real(c_float), bind(c, name="oracle_log10f_r") :: log10f_r(n + size(log10f_hard)) = &
        log10([log32, log10f_hard])

    real(c_float), parameter :: sinf_hard(32) = [real(z'46199998', c_float), &
        real(z'C6199998', c_float), real(z'3F3ADC51', c_float), real(z'BF3ADC51', c_float), &
        real(z'3FA7832A', c_float), real(z'BFA7832A', c_float), real(z'4116CBE4', c_float), &
        real(z'C116CBE4', c_float), real(z'BE2EFF82', c_float), real(z'5F9E64E8', c_float), &
        real(z'C0C4AA7D', c_float), real(z'C035A99E', c_float), real(z'F1BD03F5', c_float), &
        real(z'F5EC4A89', c_float), real(z'C19C9421', c_float), real(z'52BCA687', c_float), &
        real(z'C647C829', c_float), real(z'64D316B6', c_float), real(z'FC018A3F', c_float), &
        real(z'E2578050', c_float), real(z'D96FA512', c_float), real(z'EDE19408', c_float), &
        real(z'77BD21F9', c_float), real(z'7C9EE93A', c_float), real(z'FBC9B3D2', c_float), &
        real(z'D594EDDB', c_float), real(z'DFDAD4BF', c_float), real(z'D6A1A39D', c_float), &
        real(z'F0BC7CA8', c_float), real(z'3D782ED6', c_float), real(z'F038E43A', c_float), &
        real(z'6A18BBE8', c_float)]
    integer(c_int), bind(c, name="oracle_sinf_n") :: sinf_n = n + size(sinf_hard)
    real(c_float), bind(c, name="oracle_sinf_x") :: sinf_x(n + size(sinf_hard)) = &
        [wide32, sinf_hard]
    real(c_float), bind(c, name="oracle_sinf_r") :: sinf_r(n + size(sinf_hard)) = &
        sin([wide32, sinf_hard])

    real(c_float), parameter :: sinhf_hard(24) = [real(z'3F63341C', c_float), &
        real(z'BB624F8E', c_float), real(z'3A449F13', c_float), real(z'3B366E34', c_float), &
        real(z'3B908BDD', c_float), real(z'B9B90D81', c_float), real(z'3AD17B54', c_float), &
        real(z'3B2D3C55', c_float), real(z'C017FB86', c_float), real(z'40764237', c_float), &
        real(z'B9C89382', c_float), real(z'40077C66', c_float), real(z'3C3F7919', c_float), &
        real(z'3CB6B359', c_float), real(z'406CCC83', c_float), real(z'3ECCD0AC', c_float), &
        real(z'BCC5FC66', c_float), real(z'BF1EEAF9', c_float), real(z'BD528C9B', c_float), &
        real(z'C03CAB37', c_float), real(z'BE61E855', c_float), real(z'3A2883E2', c_float), &
        real(z'4111F13C', c_float), real(z'C06F8CB3', c_float)]
    integer(c_int), bind(c, name="oracle_sinhf_n") :: sinhf_n = n + size(sinhf_hard)
    real(c_float), bind(c, name="oracle_sinhf_x") :: sinhf_x(n + size(sinhf_hard)) = &
        [hyp32, sinhf_hard]
    real(c_float), bind(c, name="oracle_sinhf_r") :: sinhf_r(n + size(sinhf_hard)) = &
        sinh([hyp32, sinhf_hard])

    real(c_float), parameter :: tanf_hard(40) = [real(z'3F8A1F62', c_float), &
        real(z'BF8A1F62', c_float), real(z'4D56D355', c_float), real(z'CD56D355', c_float), &
        real(z'57D7B0ED', c_float), real(z'D7D7B0ED', c_float), real(z'5980445E', c_float), &
        real(z'D980445E', c_float), real(z'63FC86FE', c_float), real(z'E3FC86FE', c_float), &
        real(z'6A662711', c_float), real(z'EA662711', c_float), real(z'6AD36709', c_float), &
        real(z'EAD36709', c_float), real(z'72B505BB', c_float), real(z'F2B505BB', c_float), &
        real(z'D5FD138D', c_float), real(z'79931F66', c_float), real(z'45B5059E', c_float), &
        real(z'4C90984B', c_float), real(z'757A2F42', c_float), real(z'7F09E940', c_float), &
        real(z'4EFCCCB8', c_float), real(z'CE1579F9', c_float), real(z'F5C36BFD', c_float), &
        real(z'BF253DFC', c_float), real(z'5899129A', c_float), real(z'EB361A82', c_float), &
        real(z'4E2BBC43', c_float), real(z'C34FF36B', c_float), real(z'CF271FF7', c_float), &
        real(z'ED1C200B', c_float), real(z'DD509060', c_float), real(z'78B788A7', c_float), &
        real(z'640E2116', c_float), real(z'C923AEBE', c_float), real(z'C2C4C15C', c_float), &
        real(z'68B01F59', c_float), real(z'4C5BEC40', c_float), real(z'61478033', c_float)]
    integer(c_int), bind(c, name="oracle_tanf_n") :: tanf_n = n + size(tanf_hard)
    real(c_float), bind(c, name="oracle_tanf_x") :: tanf_x(n + size(tanf_hard)) = &
        [wide32, tanf_hard]
    real(c_float), bind(c, name="oracle_tanf_r") :: tanf_r(n + size(tanf_hard)) = &
        tan([wide32, tanf_hard])

    real(c_float), parameter :: tanhf_hard(24) = [real(z'BB4E0B80', c_float), &
        real(z'38A5ABC6', c_float), real(z'3990FF2A', c_float), real(z'3B06BEDC', c_float), &
        real(z'3CD0C607', c_float), real(z'BC8D19FF', c_float), real(z'3F087DEB', c_float), &
        real(z'BEFE22B7', c_float), real(z'B329E483', c_float), real(z'36E64DE2', c_float), &
        real(z'3E5917AE', c_float), real(z'3EBC8A76', c_float), real(z'B3DAC6BE', c_float), &
        real(z'3F2E7568', c_float), real(z'BC732025', c_float), real(z'B463C2D7', c_float), &
        real(z'BE5F2E79', c_float), real(z'39B7E1E8', c_float), real(z'B97F1579', c_float), &
        real(z'3ABC7150', c_float), real(z'3FEB0168', c_float), real(z'B752A8FF', c_float), &
        real(z'3D7DF09C', c_float), real(z'346D727F', c_float)]
    integer(c_int), bind(c, name="oracle_tanhf_n") :: tanhf_n = n + size(tanhf_hard)
    real(c_float), bind(c, name="oracle_tanhf_x") :: tanhf_x(n + size(tanhf_hard)) = &
        [wide32, tanhf_hard]
    real(c_float), bind(c, name="oracle_tanhf_r") :: tanhf_r(n + size(tanhf_hard)) = &
        tanh([wide32, tanhf_hard])

    real(c_double), parameter :: cos_hard(48) = [real(z'3F30009EFFD4BEDA', c_double), &
        real(z'3E61E3779B97F4A2', c_double), real(z'3E9FAB909AD48AAF', c_double), &
        real(z'3EDD6A02A6DC08BF', c_double), real(z'3F1E30D76D1C993E', c_double), &
        real(z'3F5BDC7DF3FDD115', c_double), real(z'3F994856BCDA6465', c_double), &
        real(z'3FD7534421E4EBC4', c_double), real(z'401B590ECE7192BF', c_double), &
        real(z'404883F096B7A646', c_double), real(z'4080E19B5802B4D3', c_double), &
        real(z'7FE8513B19307A76', c_double), real(z'7FB657503E6924F2', c_double), &
        real(z'7F70323BD2E06720', c_double), real(z'7F43AEBBEFF076B3', c_double), &
        real(z'7F06F3BF98866643', c_double), real(z'7ED976FE89285863', c_double), &
        real(z'7E9E140EC91FC6F1', c_double), real(z'7E53CBBEF8807B85', c_double), &
        real(z'7E2E56C5C9CFF5F9', c_double), real(z'7DEC3DF3CF844652', c_double), &
        real(z'7DBFF6297E415491', c_double), real(z'7D759474CAF70287', c_double), &
        real(z'7D4C76DE711E7BFA', c_double), real(z'F9E871EB9C6B0585', c_double), &
        real(z'605B1575680DA8F9', c_double), real(z'707566357D3159CA', c_double), &
        real(z'4E183C5AF6302AAB', c_double), real(z'D6B6A35F5A8FB3E5', c_double), &
        real(z'DD5AA3E979158A36', c_double), real(z'6DEF29F3ED8D3BC9', c_double), &
        real(z'C3A2E62F13045391', c_double), real(z'C34DB15D0E9CFC42', c_double), &
        real(z'FFAEBA584F85AA6E', c_double), real(z'D3FDD42C2C99F402', c_double), &
        real(z'F029975EDBC77DF9', c_double), real(z'D512C86AEB4B1A2A', c_double), &
        real(z'FB8E71214361B6B9', c_double), real(z'EAD697333106BF8E', c_double), &
        real(z'48A9D0D2EDA6C8A9', c_double), real(z'4FB88E3809FB73AE', c_double), &
        real(z'FDC4B74DA4C88C7A', c_double), real(z'EF6D483F5F42196C', c_double), &
        real(z'F6B0D38CE1CB7589', c_double), real(z'D8AB623815DB8AB9', c_double), &
        real(z'491940E653C2A564', c_double), real(z'CCD04E6EDF22F0F5', c_double), &
        real(z'7503AB392AA6B1CE', c_double)]
    integer(c_int), bind(c, name="oracle_cos_n") :: cos_n = n + size(cos_hard)
    real(c_double), bind(c, name="oracle_cos_x") :: cos_x(n + size(cos_hard)) = &
        [wide64, cos_hard]
    real(c_double), bind(c, name="oracle_cos_r") :: cos_r(n + size(cos_hard)) = &
        cos([wide64, cos_hard])

    real(c_double), parameter :: log_hard(45) = [real(z'3FFA6AE5142326B5', c_double), &
        real(z'3FF00000006B8321', c_double), real(z'2D84B68278951CA3', c_double), &
        real(z'2A0F5C4C504DB206', c_double), real(z'26681CC633AAB9D5', c_double), &
        real(z'22C77789A5FC4E87', c_double), real(z'1F24A786A98513E9', c_double), &
        real(z'1B6A6306650D8737', c_double), real(z'17DFD18C2291C4E1', c_double), &
        real(z'142B3C57E3759EB7', c_double), real(z'10744B4595D8CFC8', c_double), &
        real(z'0CEA4356CDE7D42E', c_double), real(z'093439444EFEC7EB', c_double), &
        real(z'05B309F82E910AEE', c_double), real(z'0220EB70B9A5E3F4', c_double), &
        real(z'41B192A4E83B8322', c_double), real(z'45883FAB0A1CC013', c_double), &
        real(z'4921985FE55A36BC', c_double), real(z'4CD0364706655BD7', c_double), &
        real(z'5076E65CA0E60C3E', c_double), real(z'540E7C8485632DC4', c_double), &
        real(z'57AFFF3ABE1C7294', c_double), real(z'5B69E74200D5AAB3', c_double), &
        real(z'5F11EDA15E17F2E5', c_double), real(z'3FED1D91CDF36E70', c_double), &
        real(z'3FD1FF35CC1BEF90', c_double), real(z'3FE6ADC9CA7DE31B', c_double), &
        real(z'3FE9DE0563A4CFA0', c_double), real(z'3D28BB5DFFA104BC', c_double), &
        real(z'30BADF822AB2BA6A', c_double), real(z'40D30AC25E783CC8', c_double), &
        real(z'3E7A5EF5ADD2EB9D', c_double), real(z'3FF201B65B7A370D', c_double), &
        real(z'25909A3F900E8AE0', c_double), real(z'3FE95AEA2627D4B1', c_double), &
        real(z'4009DB940B7A0BEC', c_double), real(z'3F8B983BC1C77734', c_double), &
        real(z'40403ED09C5FCC62', c_double), real(z'4047E6A75E4F4B12', c_double), &
        real(z'4F287D651F978BE9', c_double), real(z'4001A7603FAF314E', c_double), &
        real(z'4703019DAC366F37', c_double), real(z'42937B98AC4100F2', c_double), &
        real(z'3FC31D80798B41F0', c_double), real(z'405D002096330D50', c_double)]
    integer(c_int), bind(c, name="oracle_log_n") :: log_n = n + size(log_hard)
    real(c_double), bind(c, name="oracle_log_x") :: log_x(n + size(log_hard)) = &
        [log64, log_hard]
    real(c_double), bind(c, name="oracle_log_r") :: log_r(n + size(log_hard)) = &
        log([log64, log_hard])

    real(c_double), parameter :: sin_hard(48) = [real(z'400005023D32FEE5', c_double), &
        real(z'40F635E3D74BEFCA', c_double), real(z'3E8ADDC48418925E', c_double), &
        real(z'3EC960FF46805280', c_double), real(z'3F0778224C62E656', c_double), &
        real(z'3F44A22A70EC13D7', c_double), real(z'3F82CEE351DA8FB5', c_double), &
        real(z'3FC0D335BA6A7F73', c_double), real(z'400685BD0FD130D5', c_double), &
        real(z'403A3CE014E92DF6', c_double), real(z'4075321BAC8754B9', c_double), &
        real(z'5A41278A79FDCBD9', c_double), real(z'642C7C456B70F111', c_double), &
        real(z'63E6E84B280CFE02', c_double), real(z'63B8042DB69794AC', c_double), &
        real(z'636E86B1F639A497', c_double), real(z'63219C9B4461C20E', c_double), &
        real(z'62FD849D3974E4C9', c_double), real(z'62B71EFB18E9E109', c_double), &
        real(z'628CB09016C0F102', c_double), real(z'62477499C02BBF1F', c_double), &
        real(z'620A54E5533D6612', c_double), real(z'61D69F12792DF2B3', c_double), &
        real(z'6194066D8AA552DE', c_double), real(z'D8706AEFE3F8DF4D', c_double), &
        real(z'53932848471C9406', c_double), real(z'DABCDE11C3FDAAC6', c_double), &
        real(z'7C554A3DE1A741AD', c_double), real(z'E7D14880694283D0', c_double), &
        real(z'749B3C43366F3279', c_double), real(z'D6B251ADE4BA1737', c_double), &
        real(z'CB02C97B8F17E30B', c_double), real(z'FA9E85B784C5314E', c_double), &
        real(z'C50BA9D49BF7F70C', c_double), real(z'7489EE8E8BDC4CE1', c_double), &
        real(z'C86703706AC67A37', c_double), real(z'404E33931A566F95', c_double), &
        real(z'66E41B5D58562B95', c_double), real(z'4A8343757EC44081', c_double), &
        real(z'DE25A072B3FB9365', c_double), real(z'C05B8BE6B81C5F2A', c_double), &
        real(z'58DDFAD84D24B46E', c_double), real(z'DD86B87334259DFB', c_double), &
        real(z'491C534837BA9451', c_double), real(z'40B9C8099794CFD5', c_double), &
        real(z'7B2249CA19FBEE3C', c_double), real(z'7CFFB8B43B58E39C', c_double), &
        real(z'C61FA6470F190906', c_double)]
    integer(c_int), bind(c, name="oracle_sin_n") :: sin_n = n + size(sin_hard)
    real(c_double), bind(c, name="oracle_sin_x") :: sin_x(n + size(sin_hard)) = &
        [wide64, sin_hard]
    real(c_double), bind(c, name="oracle_sin_r") :: sin_r(n + size(sin_hard)) = &
        sin([wide64, sin_hard])

    real(c_float), parameter :: atan2f_hard_y(48) = [real(z'3EDC3A46', c_float), &
        real(z'4287338D', c_float), real(z'43C0AFD2', c_float), real(z'4590C6F4', c_float), &
        real(z'4783FD0A', c_float), real(z'48A614D8', c_float), real(z'4B6B1264', c_float), &
        real(z'4BFC7938', c_float), real(z'4ECACDD2', c_float), real(z'503FCC1D', c_float), &
        real(z'51C03EEC', c_float), real(z'5392BF46', c_float), real(z'55521816', c_float), &
        real(z'54DECC9A', c_float), real(z'53EDD392', c_float), real(z'524D6950', c_float), &
        real(z'501FE190', c_float), real(z'4D17611D', c_float), real(z'4A987342', c_float), &
        real(z'48EA3486', c_float), real(z'00800000', c_float), real(z'BF800000', c_float), &
        real(z'35EFFFE2', c_float), real(z'36640039', c_float), real(z'C9820CA4', c_float), &
        real(z'CC33A1D5', c_float), real(z'D6493E3E', c_float), real(z'D3B4BA78', c_float), &
        real(z'CB86C607', c_float), real(z'D3E5E62B', c_float), real(z'D4DB14DD', c_float), &
        real(z'529F8143', c_float), real(z'3298312E', c_float), real(z'D013A6AB', c_float), &
        real(z'C4F26628', c_float), real(z'B8E330D8', c_float), real(z'52C47B93', c_float), &
        real(z'CD1CEC5C', c_float), real(z'431A3943', c_float), real(z'549DB439', c_float), &
        real(z'3B1D1549', c_float), real(z'4CD7042A', c_float), real(z'B8F63B2F', c_float), &
        real(z'582EFBD4', c_float), real(z'C91B7664', c_float), real(z'38B0DB56', c_float), &
        real(z'4694B796', c_float), real(z'51DA1D8D', c_float)]
    real(c_float), parameter :: atan2f_hard_x(48) = [real(z'CB4E7B03', c_float), &
        real(z'CB5C5CBF', c_float), real(z'CAE4C204', c_float), real(z'CB0E1007', c_float), &
        real(z'CB4E19F1', c_float), real(z'CAAF8E4E', c_float), real(z'CB37C253', c_float), &
        real(z'CA27875C', c_float), real(z'CB78FC87', c_float), real(z'CB5016ED', c_float), &
        real(z'CA9A15A2', c_float), real(z'CACDC076', c_float), real(z'CAFF9D74', c_float), &
        real(z'4AE28322', c_float), real(z'4B59E238', c_float), real(z'4B6A8D2B', c_float), &
        real(z'4B117AFB', c_float), real(z'4B37D52A', c_float), real(z'4B0DD5F5', c_float), &
        real(z'4B28703A', c_float), real(z'80800000', c_float), real(z'00800000', c_float), &
        real(z'3F1FFFE2', c_float), real(z'3F180039', c_float), real(z'4F9532FE', c_float), &
        real(z'B31B41EA', c_float), real(z'BB21221B', c_float), real(z'ACF3AE5E', c_float), &
        real(z'AB9FBAE0', c_float), real(z'B4A0992C', c_float), real(z'A9ACA9FB', c_float), &
        real(z'B1963F7C', c_float), real(z'AFDA0FF5', c_float), real(z'C091267C', c_float), &
        real(z'B7C1749B', c_float), real(z'A7EABB1E', c_float), real(z'BFD27E65', c_float), &
        real(z'A77EF6AE', c_float), real(z'43F55CDE', c_float), real(z'CB991278', c_float), &
        real(z'B1BA1024', c_float), real(z'B07C3FED', c_float), real(z'2C2BA443', c_float), &
        real(z'BECC7A40', c_float), real(z'AA462FCD', c_float), real(z'A81645A6', c_float), &
        real(z'3A0F3522', c_float), real(z'BE1CC736', c_float)]
    integer(c_int), bind(c, name="oracle_atan2f_n") :: atan2f_n = n + size(atan2f_hard_x)
    real(c_float), bind(c, name="oracle_atan2f_y") :: atan2f_y(n + size(atan2f_hard_x)) = &
        [atan2y32, atan2f_hard_y]
    real(c_float), bind(c, name="oracle_atan2f_x") :: atan2f_x(n + size(atan2f_hard_x)) = &
        [atan2x32, atan2f_hard_x]
    real(c_float), bind(c, name="oracle_atan2f_r") :: atan2f_r(n + size(atan2f_hard_x)) = &
        atan2([atan2y32, atan2f_hard_y], [atan2x32, atan2f_hard_x])

    real(c_float), parameter :: powf_hard_x(48) = [real(z'3547ED87', c_float), &
        real(z'241DC1BE', c_float), real(z'1396CFE3', c_float), real(z'03ABE844', c_float), &
        real(z'2647842D', c_float), real(z'21776DAC', c_float), real(z'581F1A3F', c_float), &
        real(z'2E9797CA', c_float), real(z'751DD389', c_float), real(z'60482879', c_float), &
        real(z'3F08B2B8', c_float), real(z'3F1C9582', c_float), real(z'3F2C178A', c_float), &
        real(z'3F3BD236', c_float), real(z'3F4E3EAD', c_float), real(z'3F5EDBCF', c_float), &
        real(z'3F6F98FA', c_float), real(z'3F009AE5', c_float), real(z'3F1EBFF6', c_float), &
        real(z'3F348837', c_float), real(z'3F504735', c_float), real(z'3F6956B5', c_float), &
        real(z'3AAB0000', c_float), real(z'2B9EA800', c_float), real(z'366FEB25', c_float), &
        real(z'383C1F8F', c_float), real(z'362B2EDD', c_float), real(z'39694C77', c_float), &
        real(z'460930D1', c_float), real(z'39285B18', c_float), real(z'48467FA6', c_float), &
        real(z'36B7AB84', c_float), real(z'37E0E081', c_float), real(z'3ABCDB38', c_float), &
        real(z'3ED923A0', c_float), real(z'4888C144', c_float), real(z'3850CFFE', c_float), &
        real(z'3779253C', c_float), real(z'3AA94130', c_float), real(z'36CDB0E2', c_float), &
        real(z'3DB488E1', c_float), real(z'477FDB82', c_float), real(z'446B710A', c_float), &
        real(z'40681B5D', c_float), real(z'448C6D2B', c_float), real(z'37099CA2', c_float), &
        real(z'493EA577', c_float), real(z'4288BB0B', c_float)]
    real(c_float), parameter :: powf_hard_y(48) = [real(z'0CD18D80', c_float), &
        real(z'38B8F411', c_float), real(z'3599DE8E', c_float), real(z'3207E724', c_float), &
        real(z'3D362D65', c_float), real(z'BF1B9B2C', c_float), real(z'B7C81D86', c_float), &
        real(z'B4B48760', c_float), real(z'B12536D1', c_float), real(z'BC39134D', c_float), &
        real(z'430B3411', c_float), real(z'4331A9CB', c_float), real(z'435BE8B5', c_float), &
        real(z'438D01F2', c_float), real(z'43CA0FCE', c_float), real(z'441D7CF9', c_float), &
        real(z'44A4DE62', c_float), real(z'42FDB9EA', c_float), real(z'4336C548', c_float), &
        real(z'437A0E28', c_float), real(z'43D3ABAA', c_float), real(z'446B91EB', c_float), &
        real(z'40000000', c_float), real(z'40000000', c_float), real(z'B9D7C2D7', c_float), &
        real(z'3F40A33A', c_float), real(z'C0829A31', c_float), real(z'BE884B7C', c_float), &
        real(z'BAA4B4CA', c_float), real(z'BD3C8FAF', c_float), real(z'3A2D0AB4', c_float), &
        real(z'3FF56732', c_float), real(z'399A5B04', c_float), real(z'3AF9477C', c_float), &
        real(z'3D01303E', c_float), real(z'BC30EDF9', c_float), real(z'BC1DC8C0', c_float), &
        real(z'BC08A6AF', c_float), real(z'3A8D9EAC', c_float), real(z'BF4A2216', c_float), &
        real(z'BB73D5F5', c_float), real(z'3D422CA6', c_float), real(z'BD9FB497', c_float), &
        real(z'3F316544', c_float), real(z'BBEDFA98', c_float), real(z'BF3006F6', c_float), &
        real(z'C0331598', c_float), real(z'BED2DEDB', c_float)]
    integer(c_int), bind(c, name="oracle_powf_n") :: powf_n = n + size(powf_hard_x)
    real(c_float), bind(c, name="oracle_powf_x") :: powf_x(n + size(powf_hard_x)) = &
        [powx32, powf_hard_x]
    real(c_float), bind(c, name="oracle_powf_y") :: powf_y(n + size(powf_hard_x)) = &
        [powy32, powf_hard_y]
    real(c_float), bind(c, name="oracle_powf_r") :: powf_r(n + size(powf_hard_x)) = &
        [powx32, powf_hard_x] ** [powy32, powf_hard_y]

    real(c_double), parameter :: atan2_hard_y(48) = [real(z'0010000000000000', c_double), &
        real(z'4321E1E21E1AA22C', c_double), real(z'4339B4B7326C67A6', c_double), &
        real(z'44931385AE1B90CC', c_double), real(z'43728628A4EBF0E5', c_double), &
        real(z'432F785FB16AD182', c_double), real(z'4332396E703CAE0B', c_double), &
        real(z'43402DDB744DC8E1', c_double), real(z'432CD0A025FC1FA2', c_double), &
        real(z'43385E5FFD762C85', c_double), real(z'4338BAA400779E37', c_double), &
        real(z'432F4FBB6A8BB79E', c_double), real(z'432E60333840D01E', c_double), &
        real(z'433A250C72A53534', c_double), real(z'433426AFAD602274', c_double), &
        real(z'4333B2A21DBECC08', c_double), real(z'4333A8884DCB2706', c_double), &
        real(z'4333DBB93191792A', c_double), real(z'43363C316DE949BA', c_double), &
        real(z'4333BBC23F0FAE37', c_double), real(z'43389216DE7DD262', c_double), &
        real(z'433D635E5D1E685D', c_double), real(z'433EAE65DD09B60A', c_double), &
        real(z'032AD19A1331FC5B', c_double), real(z'C71881A6B7F4A281', c_double), &
        real(z'368B4B180AE569D7', c_double), real(z'BA9734DC394EFAC8', c_double), &
        real(z'B3A865C043144062', c_double), real(z'D3D3788393A3D275', c_double), &
        real(z'BFC7099682AB831F', c_double), real(z'B9ED8C978B29D1FF', c_double), &
        real(z'35746494DFAEB20A', c_double), real(z'CA731DFFECC1BF22', c_double), &
        real(z'2B8CEE45A13046FF', c_double), real(z'A7B7118869807ACD', c_double), &
        real(z'C15829077F9F226D', c_double), real(z'A99BB0ABE8EB27EE', c_double), &
        real(z'48F0879BC40B2E93', c_double), real(z'2A6CBDE46A4BE7DA', c_double), &
        real(z'276E55D1887C9338', c_double), real(z'2A11138D0E187E9D', c_double), &
        real(z'B6F8933025D893D3', c_double), real(z'2E78BDD0516538E6', c_double), &
        real(z'49B90942F89F87A5', c_double), real(z'CAF50DAE2CE73278', c_double), &
        real(z'A815A719F3CDDEFD', c_double), real(z'BEBEBEB5E1580737', c_double), &
        real(z'2CAC500A7230FE0F', c_double)]
    real(c_double), parameter :: atan2_hard_x(48) = [real(z'0010000000000000', c_double), &
        real(z'431FAACB28FA50F0', c_double), real(z'43343D36EF3CBFF6', c_double), &
        real(z'433323128FA2CFCF', c_double), real(z'433DE5A1B1FD9FCE', c_double), &
        real(z'433BBC78A7C5C384', c_double), real(z'433389FD0BBAF3EF', c_double), &
        real(z'433C2901D68D63AF', c_double), real(z'43325D33C9327A8B', c_double), &
        real(z'4339C0A7DF5AB65D', c_double), real(z'43405BAD6A2443EE', c_double), &
        real(z'433643CE07887ED7', c_double), real(z'43313DD8019EB172', c_double), &
        real(z'4339E2716AB08CBB', c_double), real(z'432C6E783F93F316', c_double), &
        real(z'433012FCEE9939CF', c_double), real(z'43397DB51AD0D359', c_double), &
        real(z'43363599571A4D6D', c_double), real(z'432F8123BDA6465C', c_double), &
        real(z'4335D187BA455CFB', c_double), real(z'43344B9AB958BD40', c_double), &
        real(z'4346FE798FA0CF2E', c_double), real(z'433B0425682D1E11', c_double), &
        real(z'0374BBCB79381355', c_double), real(z'474D833969594189', c_double), &
        real(z'36C563ECF1B55B3F', c_double), real(z'3ADABC2FF6EA8E62', c_double), &
        real(z'33D7DCE63DACE9CD', c_double), real(z'5407913D3DEF059B', c_double), &
        real(z'3FFCE07CBD665891', c_double), real(z'3A24DC8A88F1723A', c_double), &
        real(z'35B0138380A02E82', c_double), real(z'4A9E6881A6A92FE9', c_double), &
        real(z'2BADE6B8DFFAE5B4', c_double), real(z'27F3A8714C1C2964', c_double), &
        real(z'4174D597832952C8', c_double), real(z'29B47CA322C99C65', c_double), &
        real(z'49291C72A475BA1B', c_double), real(z'2AA15C6865434411', c_double), &
        real(z'279A8AE2D7EA9CEE', c_double), real(z'2A4C2FC5E0E940AD', c_double), &
        real(z'372C49573C9065AB', c_double), real(z'2EB9851C9CFCE910', c_double), &
        real(z'49F3F9EDF5566782', c_double), real(z'4B29356F231BA463', c_double), &
        real(z'284EEF4EC08C1F6C', c_double), real(z'3EFCD63ECD5826E2', c_double), &
        real(z'2CD75837D38FD8AF', c_double)]
    integer(c_int), bind(c, name="oracle_atan2_n") :: atan2_n = n + size(atan2_hard_x)
    real(c_double), bind(c, name="oracle_atan2_y") :: atan2_y(n + size(atan2_hard_x)) = &
        [atan2y64, atan2_hard_y]
    real(c_double), bind(c, name="oracle_atan2_x") :: atan2_x(n + size(atan2_hard_x)) = &
        [atan2x64, atan2_hard_x]
    real(c_double), bind(c, name="oracle_atan2_r") :: atan2_r(n + size(atan2_hard_x)) = &
        atan2([atan2y64, atan2_hard_y], [atan2x64, atan2_hard_x])

    real(c_double), parameter :: pow_hard_x(48) = [real(z'431C4269C893FD34', c_double), &
        real(z'4000000000000000', c_double), real(z'3FFE530C3A320983', c_double), &
        real(z'3FF6B5A82E701B59', c_double), real(z'3FF27CDB1CFB87A4', c_double), &
        real(z'3FE409307017FBAC', c_double), real(z'3FE15B134466DCF8', c_double), &
        real(z'3FE1D52CB57788EA', c_double), real(z'3FEE6F3BFE2B93BC', c_double), &
        real(z'3FEFAC214F90EBD6', c_double), real(z'3FECF091BCAD2AC3', c_double), &
        real(z'3FF1881D3EB84C22', c_double), real(z'3FF0E518AA3FE768', c_double), &
        real(z'3FF06BF910521C9F', c_double), real(z'3FF0272A1A880AF2', c_double), &
        real(z'3FF12BDC703C8215', c_double), real(z'3FF085A0FAE56595', c_double), &
        real(z'3FEE0068748C236B', c_double), real(z'3FEED09B862B7D42', c_double), &
        real(z'17B0000000000000', c_double), real(z'4030000000000000', c_double), &
        real(z'4270000000000000', c_double), real(z'5FF0000000000000', c_double), &
        real(z'1F7CFB15C7A84531', c_double), real(z'42246E049371C7D7', c_double), &
        real(z'3D41B0AC020576D3', c_double), real(z'4330EBD15162E0DD', c_double), &
        real(z'403ECF386449372A', c_double), real(z'3CAD4FA559185679', c_double), &
        real(z'3CE017BE77DC05AE', c_double), real(z'434BBB3434C6E4FA', c_double), &
        real(z'3DF4F6DA64CB7CA9', c_double), real(z'428CC719DCEB39C7', c_double), &
        real(z'42982B5B6D27328A', c_double), real(z'3F60B44F802D08E2', c_double), &
        real(z'42A62E659D71473F', c_double), real(z'419435A1793BAAB3', c_double), &
        real(z'43A8D0B2F5FC3D0B', c_double), real(z'3C7355B93F83EBA2', c_double), &
        real(z'4087F5C3B91BACCB', c_double), real(z'410D9BB756C089E7', c_double), &
        real(z'400C5FBF005EBB2B', c_double), real(z'403EC92C72CCF93B', c_double), &
        real(z'3FDCA526C026AF25', c_double), real(z'41D50ECB83B84ACB', c_double), &
        real(z'3FAF80EE4DB2E2D5', c_double), real(z'3D60806153FED2C3', c_double), &
        real(z'3DB5ACDFE9BCC15F', c_double)]
    real(c_double), parameter :: pow_hard_y(48) = [real(z'3FD4000000000000', c_double), &
        real(z'4087680000000000', c_double), real(z'C038000000000000', c_double), &
        real(z'4068800000000000', c_double), real(z'407A700000000000', c_double), &
        real(z'4084400000000000', c_double), real(z'408B400000000000', c_double), &
        real(z'4091440000000000', c_double), real(z'4095840000000000', c_double), &
        real(z'409AC40000000000', c_double), real(z'40A0B20000000000', c_double), &
        real(z'40A4BE0000000000', c_double), real(z'40A9CE0000000000', c_double), &
        real(z'40B0060000000000', c_double), real(z'40B3F50000000000', c_double), &
        real(z'40B8CA0000000000', c_double), real(z'40BEBD0000000000', c_double), &
        real(z'40C3130000000000', c_double), real(z'40C7970000000000', c_double), &
        real(z'BFE0000000000000', c_double), real(z'C06D500000000000', c_double), &
        real(z'C031200000000000', c_double), real(z'3FF6A00000000000', c_double), &
        real(z'BC3C74F715822FD4', c_double), real(z'3FF668790F9576A2', c_double), &
        real(z'BF44C5FEB4241A74', c_double), real(z'BF84C02C97109747', c_double), &
        real(z'BFAA2F3CD345EA17', c_double), real(z'BFBF973D613E780E', c_double), &
        real(z'4026041BAC5876FA', c_double), real(z'C01ACFF4126421C9', c_double), &
        real(z'3F2881331E142BB7', c_double), real(z'BF31C162ADA50622', c_double), &
        real(z'3F1B9BDC334F5DA9', c_double), real(z'3FA7842F33B80299', c_double), &
        real(z'3F73AE8C04D3A4D6', c_double), real(z'BF938FDC4DE8AC32', c_double), &
        real(z'3F15CB4974ED56D0', c_double), real(z'3FC4AA7187A47B52', c_double), &
        real(z'BF7FDFD9D76670E8', c_double), real(z'C000D0755FBD5BEE', c_double), &
        real(z'BF822066136B99AD', c_double), real(z'BFFF3EF5F98F9D59', c_double), &
        real(z'3F6E827687A10C08', c_double), real(z'BF07228362D39E6E', c_double), &
        real(z'3FDF29D500F3FC37', c_double), real(z'401F36469C781D7F', c_double), &
        real(z'BFD14917D29E44AE', c_double)]
    integer(c_int), bind(c, name="oracle_pow_n") :: pow_n = n + size(pow_hard_x)
    real(c_double), bind(c, name="oracle_pow_x") :: pow_x(n + size(pow_hard_x)) = &
        [powx64, pow_hard_x]
    real(c_double), bind(c, name="oracle_pow_y") :: pow_y(n + size(pow_hard_x)) = &
        [powy64, pow_hard_y]
    real(c_double), bind(c, name="oracle_pow_r") :: pow_r(n + size(pow_hard_x)) = &
        [powx64, pow_hard_x] ** [powy64, pow_hard_y]

    real(c_double), parameter :: hypot_hard_x(48) = [real(z'433000001CC784CB', c_double), &
        real(z'3FE9C3147EC6C2AA', c_double), real(z'3FE010AF7CA132B8', c_double), &
        real(z'3FE0A599BC34D63A', c_double), real(z'3FEC6097274A8509', c_double), &
        real(z'3FE1A6E81E162A3F', c_double), real(z'3FE643F6466A0411', c_double), &
        real(z'3FEB80B2F94F9C41', c_double), real(z'3FE44851BCE2AC45', c_double), &
        real(z'3FE5FC1BC76EFDA2', c_double), real(z'3FE4C3A4381B7D3C', c_double), &
        real(z'3FE5FF8313B8E248', c_double), real(z'3FEF2F812E29CA98', c_double), &
        real(z'3FE1AE1DEABB82FC', c_double), real(z'3FEB1BAF1D53667E', c_double), &
        real(z'3FE278461DF2D2D6', c_double), real(z'3FEA88BE0861EDE6', c_double), &
        real(z'3FEA8B73C891ABA2', c_double), real(z'3FEDACF6FACB98E8', c_double), &
        real(z'3FE7AC4A91ADB548', c_double), real(z'299CEDBEA4C2A3FE', c_double), &
        real(z'7EFCEDBEA4C2A3FE', c_double), real(z'54978854804D5A08', c_double), &
        real(z'055CC26A5E15D271', c_double), real(z'A47FD992DEC2BC5D', c_double), &
        real(z'D9B2301045BAD253', c_double), real(z'2CE856BB2719D781', c_double), &
        real(z'AB0EA1304A02576E', c_double), real(z'AEF1A5FD16152E6D', c_double), &
        real(z'4B4D20708E0FE8D5', c_double), real(z'A5F207283B6A0975', c_double), &
        real(z'5F298E700BD6E025', c_double), real(z'3771688C32AFC269', c_double), &
        real(z'B9233DA46838D53F', c_double), real(z'44D116BF956268E7', c_double), &
        real(z'212CD75277499915', c_double), real(z'A497A8C02EC9B1D9', c_double), &
        real(z'2ECDA4A5DA850A26', c_double), real(z'A7788B40B91F7ADB', c_double), &
        real(z'BDEB7A2328789548', c_double), real(z'DEEBF2AC5C09BB0A', c_double), &
        real(z'CF54F153DB751BC4', c_double), real(z'3EE85FF7A2D0C819', c_double), &
        real(z'3D40B448825E8387', c_double), real(z'DEC3A15D65FCF658', c_double), &
        real(z'4212C399594F5041', c_double), real(z'47F2582961A0A329', c_double), &
        real(z'A1F65FA479FB95CB', c_double)]
    real(c_double), parameter :: hypot_hard_y(48) = [real(z'433FDD67BCEB35F0', c_double), &
        real(z'3FCD700D2F978878', c_double), real(z'3FBF2594C5A626FB', c_double), &
        real(z'3F9A2DA5A44D4F7B', c_double), real(z'3F8DE6C102DD5676', c_double), &
        real(z'3F7FFA716B79B2A1', c_double), real(z'3F52CB129C56D60C', c_double), &
        real(z'3F4A9E6860531F6A', c_double), real(z'3F357E37348BAD66', c_double), &
        real(z'3F1C2F703A80B575', c_double), real(z'3F02FEA444DF2087', c_double), &
        real(z'3EF830DFB0A83F3F', c_double), real(z'3ED38EBA85947854', c_double), &
        real(z'3EC38E22AB99DDD1', c_double), real(z'3EA22BA8CC1798E6', c_double), &
        real(z'3E958595902FE059', c_double), real(z'3E8FFCE459E97E07', c_double), &
        real(z'3E6EE9B717177D46', c_double), real(z'3E5ED0DFC845EA8F', c_double), &
        real(z'3E4376438BE5818A', c_double), real(z'29AC8B5DBD5E4E60', c_double), &
        real(z'7F0C8B5DBD5E4E60', c_double), real(z'54ADC21E4607BBFD', c_double), &
        real(z'054C10583B5AFC0B', c_double), real(z'24949F63E4E770CA', c_double), &
        real(z'D9C5CB3FC9CC263B', c_double), real(z'2CEDAB9A86BB5911', c_double), &
        real(z'AAF47731D654E556', c_double), real(z'2F1EBC5F4D5FC682', c_double), &
        real(z'CB54832AA7B51049', c_double), real(z'2620A578B6AB5226', c_double), &
        real(z'DEEAEED9A3C9B812', c_double), real(z'B7871562EA52566C', c_double), &
        real(z'3921FD5D4F200898', c_double), real(z'C4EA836846E8B9E2', c_double), &
        real(z'A12D562AD896013E', c_double), real(z'A4806214ED69D264', c_double), &
        real(z'AEA13B4C96709DDF', c_double), real(z'A74BD3E3F32FB29E', c_double), &
        real(z'BDC07F252F392358', c_double), real(z'DEC92A9E1BAA0F8D', c_double), &
        real(z'4F50DF971715D525', c_double), real(z'3EE61553E45F50A0', c_double), &
        real(z'3D3D3E78ABD9EBE1', c_double), real(z'5EC5C93E9A4889EA', c_double), &
        real(z'422D6833CF1D280D', c_double), real(z'47F316D2F685976C', c_double), &
        real(z'21DA1EAFAD4FFD02', c_double)]
    integer(c_int), bind(c, name="oracle_hypot_n") :: hypot_n = n + size(hypot_hard_x)
    real(c_double), bind(c, name="oracle_hypot_x") :: hypot_x(n + size(hypot_hard_x)) = &
        [hypotx64, hypot_hard_x]
    real(c_double), bind(c, name="oracle_hypot_y") :: hypot_y(n + size(hypot_hard_x)) = &
        [hypoty64, hypot_hard_y]
    real(c_double), bind(c, name="oracle_hypot_r") :: hypot_r(n + size(hypot_hard_x)) = &
        hypot([hypotx64, hypot_hard_x], [hypoty64, hypot_hard_y])

contains

    ! Each intrinsic again, of an argument known only at run time: the
    ! reference's own code, which calls the C library's function by name.
    function ref_acosf(x) result(r) bind(c, name="ref_acosf")
        real(c_float), value :: x
        real(c_float) :: r
        r = acos(x)
    end function

    function ref_asinf(x) result(r) bind(c, name="ref_asinf")
        real(c_float), value :: x
        real(c_float) :: r
        r = asin(x)
    end function

    function ref_atanf(x) result(r) bind(c, name="ref_atanf")
        real(c_float), value :: x
        real(c_float) :: r
        r = atan(x)
    end function

    function ref_atan2f(y, x) result(r) bind(c, name="ref_atan2f")
        real(c_float), value :: y, x
        real(c_float) :: r
        r = atan2(y, x)
    end function

    function ref_cosf(x) result(r) bind(c, name="ref_cosf")
        real(c_float), value :: x
        real(c_float) :: r
        r = cos(x)
    end function

    function ref_coshf(x) result(r) bind(c, name="ref_coshf")
        real(c_float), value :: x
        real(c_float) :: r
        r = cosh(x)
    end function

    function ref_expf(x) result(r) bind(c, name="ref_expf")
        real(c_float), value :: x
        real(c_float) :: r
        r = exp(x)
    end function

    function ref_logf(x) result(r) bind(c, name="ref_logf")
        real(c_float), value :: x
        real(c_float) :: r
        r = log(x)
    end function

    function ref_log10f(x) result(r) bind(c, name="ref_log10f")
        real(c_float), value :: x
        real(c_float) :: r
        r = log10(x)
    end function

    function ref_powf(x, y) result(r) bind(c, name="ref_powf")
        real(c_float), value :: x, y
        real(c_float) :: r
        r = x**y
    end function

    function ref_sinf(x) result(r) bind(c, name="ref_sinf")
        real(c_float), value :: x
        real(c_float) :: r
        r = sin(x)
    end function

    function ref_sinhf(x) result(r) bind(c, name="ref_sinhf")
        real(c_float), value :: x
        real(c_float) :: r
        r = sinh(x)
    end function

    function ref_tanf(x) result(r) bind(c, name="ref_tanf")
        real(c_float), value :: x
        real(c_float) :: r
        r = tan(x)
    end function

    function ref_tanhf(x) result(r) bind(c, name="ref_tanhf")
        real(c_float), value :: x
        real(c_float) :: r
        r = tanh(x)
    end function

    ! GCC computes a SIN and a COS of one argument with one sincosf call.
    subroutine ref_sincosf(x, s, c) bind(c, name="ref_sincosf")
        real(c_float), value :: x
        real(c_float), intent(out) :: s, c
        s = sin(x)
        c = cos(x)
    end subroutine

    function ref_atan2(y, x) result(r) bind(c, name="ref_atan2")
        real(c_double), value :: y, x
        real(c_double) :: r
        r = atan2(y, x)
    end function

    function ref_cos(x) result(r) bind(c, name="ref_cos")
        real(c_double), value :: x
        real(c_double) :: r
        r = cos(x)
    end function

    function ref_log(x) result(r) bind(c, name="ref_log")
        real(c_double), value :: x
        real(c_double) :: r
        r = log(x)
    end function

    function ref_pow(x, y) result(r) bind(c, name="ref_pow")
        real(c_double), value :: x, y
        real(c_double) :: r
        r = x**y
    end function

    function ref_sin(x) result(r) bind(c, name="ref_sin")
        real(c_double), value :: x
        real(c_double) :: r
        r = sin(x)
    end function

    subroutine ref_sincos(x, s, c) bind(c, name="ref_sincos")
        real(c_double), value :: x
        real(c_double), intent(out) :: s, c
        s = sin(x)
        c = cos(x)
    end subroutine

    ! ABS of a DOUBLE COMPLEX, which gfortran computes with cabs.
    function ref_cabs(x, y) result(r) bind(c, name="ref_cabs")
        real(c_double), value :: x, y
        real(c_double) :: r
        r = abs(cmplx(x, y, c_double))
    end function

    ! NINT of a DOUBLE PRECISION argument, which gfortran computes with lround.
    function ref_nint_double(x) result(r) bind(c, name="ref_nint_double")
        real(c_double), value :: x
        integer(c_int) :: r
        r = nint(x)
    end function
end module
