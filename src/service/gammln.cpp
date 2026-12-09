// Ported from swanser.ftn.

#include "service/gammln.hpp"

#include <array>
#include <cstddef>

#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD float gammln(float xx) {
    constexpr std::array<double, 6> cof = {76.18009173,  -86.50532033,  24.01409822,
                                           -1.231739516, .120858003E-2, -.536382E-5};
    constexpr double stp = 2.50662827465;
    constexpr double half = 0.5;
    constexpr double one = 1.0;
    constexpr double fpf = 5.5;

    double x = static_cast<double>(xx) - one;
    double tmp = x + fpf;
    tmp = ((x + half) * math::log(tmp)) - tmp;
    double ser = one;
    for (int j = 1; j <= 6; ++j) {
        x = x + one;
        ser = ser + cof[static_cast<std::size_t>(j - 1)] / x;
    }
    return static_cast<float>(tmp + math::log(stp * ser));
}

}  // namespace barracuda::swan
