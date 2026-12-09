#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// How CVMESH locates points in a curvilinear grid, and the standard set of
// points that the tests of CVMESH and of its callers try.
//
// CVMESH prints a message, whatever ITEST and INTES are, when its second
// attempt fails or the point lies in a cell whose lower left corner is dry.
// The tests compare no printed output, so they skip those points, which
// SWAN's own NEWTON and INMESH pick out, and the points that might lie on a
// segment of the outline where that corner is dry. NEWTON and INMESH read
// MXC, MYC, NGRBND and the extent of the wet points from the reference's
// modules, which must hold the grid's whenever a point is located.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "grid/curvilinear_grids.hpp"

extern "C" void cvmesh_(const float* xp, const float* yp, float* xc, float* yc, const int* kgrpnt,
                        const float* xcgrid, const float* ycgrid, const int* kgrbnd);
extern "C" void newton_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                        const int* mxitnr, int* iter, float* xc, float* yc, int* find);
extern "C" int inmesh_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                       const int* kgrbnd);

namespace barracuda::differential {

// How CVMESH locates a point.
enum class CvmeshPath : std::uint8_t {
    kOned,  // on a 1-D grid
    kFirst,  // from the first grid point
    kSecond,  // from around the nearest wet grid point
    kOutline,  // on the outline, if anywhere
    kSkipped,  // with a message, which the tests cannot take
};

// v between pad zeros on either side.
inline std::vector<float> padded(const std::vector<float>& v, std::size_t pad) {
    std::vector<float> p(pad, 0.F);
    p.insert(p.end(), v.begin(), v.end());
    p.insert(p.end(), pad, 0.F);
    return p;
}

// A grid, 1-D or not, and an outline in KGRBND of NGRBND pairs, in which
// SWAN's NEWTON and INMESH tell how CVMESH locates a point.
class CvmeshLocator {
public:
    CvmeshLocator(const CurvilinearGrid& g, std::vector<int> kgrbnd, int ngrbnd, bool oned)
        : g_(g),
          kgrbnd_(std::move(kgrbnd)),
          ngrbnd_(ngrbnd),
          oned_(oned),
          pad_((2 * static_cast<std::size_t>(g.mxc)) + 4),
          xcgrid_(padded(g.xcgrid, pad_)),
          ycgrid_(padded(g.ycgrid, pad_)) {
        // On a segment of the outline, the lower left corner of the cell
        // that CVMESH checks is an end of the segment, unless the segment
        // joins the upper left and lower right corners of a cell. Each such
        // segment whose cell has a dry lower left corner is kept. CVMESH
        // pairs each grid point in KGRBND with the last before it.
        int ix1 = 0;
        int iy1 = 0;
        for (std::size_t n = 0; n < static_cast<std::size_t>(ngrbnd); ++n) {
            const int ix2 = kgrbnd_[2 * n];
            const int iy2 = kgrbnd_[(2 * n) + 1];
            if (ix2 != 0) {
                if (ix1 > 0 && ix2 > 0 && (ix2 - ix1) * (iy2 - iy1) == -1 &&
                    !g.wet(std::min(ix1, ix2), std::min(iy1, iy2))) {
                    dry_corners_.push_back(
                        {static_cast<double>(g.x(ix1, iy1)), static_cast<double>(g.y(ix1, iy1)),
                         static_cast<double>(g.x(ix2, iy2)), static_cast<double>(g.y(ix2, iy2))});
                }
                ix1 = ix2;
                iy1 = iy2;
            }
        }
    }

    // XCGRID and YCGRID between zeros. From a guess 0.2 before the first
    // column or row, NEWTON reads before them, where SWAN's values are
    // undefined and the port's are 0. The zeros make the reference read 0
    // as well.
    [[nodiscard]] const float* x() const { return &xcgrid_[pad_]; }
    [[nodiscard]] const float* y() const { return &ycgrid_[pad_]; }
    [[nodiscard]] const int* kgrbnd() const { return kgrbnd_.data(); }

    // The pairs of grid points in KGRBND that join one outline to the next,
    // which CVMESH scans as segments when they are adjacent.
    [[nodiscard]] std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> joins() const {
        std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> joins;
        std::pair<int, int> last{0, 0};
        bool separated = false;
        for (std::size_t n = 0; n < static_cast<std::size_t>(ngrbnd_); ++n) {
            const std::pair<int, int> next{kgrbnd_[2 * n], kgrbnd_[(2 * n) + 1]};
            if (next.first == 0) {
                separated = true;
            } else {
                if (separated && last.first > 0 && next.first > 0) {
                    joins.emplace_back(last, next);
                }
                separated = false;
                last = next;
            }
        }
        return joins;
    }

    // How CVMESH locates (xp, yp), as SWAN's NEWTON and INMESH decide. Sets
    // before if the second attempt tries a guess before the first column
    // or row.
    CvmeshPath locate(float xp, float yp, bool& before) const {
        if (oned_) {
            return CvmeshPath::kOned;
        }
        float xc = 1.F;
        float yc = 1.F;
        int mxitnr = 5;
        int iter = 0;
        int find = 0;
        newton_(&xp, &yp, x(), y(), &mxitnr, &iter, &xc, &yc, &find);
        if (find != 0) {
            return active(xc, yc) ? CvmeshPath::kFirst : CvmeshPath::kSkipped;
        }
        if (inmesh_(&xp, &yp, x(), y(), kgrbnd_.data()) == 0) {
            return near_dry_corner(xp, yp) ? CvmeshPath::kSkipped : CvmeshPath::kOutline;
        }
        float dismin = 1.E20F;
        int ixmin = 0;
        int iymin = 0;
        for (int ix = 1; ix <= g_.mxc; ++ix) {
            for (int iy = 1; iy <= g_.myc; ++iy) {
                const float dx = xp - g_.x(ix, iy);
                const float dy = yp - g_.y(ix, iy);
                const float dis = std::sqrt((dx * dx) + (dy * dy));
                if (g_.wet(ix, iy) && dis < dismin) {
                    ixmin = ix;
                    iymin = iy;
                    dismin = dis;
                }
            }
        }
        mxitnr = 20;
        for (const auto& [sx, sy] : {std::pair{0.2F, 0.2F}, std::pair{-0.2F, 0.2F},
                                     std::pair{-0.2F, -0.2F}, std::pair{0.2F, -0.2F}}) {
            xc = static_cast<float>(ixmin) + sx;
            yc = static_cast<float>(iymin) + sy;
            before = before || xc < 1.F || yc < 1.F;
            newton_(&xp, &yp, x(), y(), &mxitnr, &iter, &xc, &yc, &find);
            if (find != 0) {
                return active(xc, yc) ? CvmeshPath::kSecond : CvmeshPath::kSkipped;
            }
        }
        return CvmeshPath::kSkipped;
    }

private:
    // Whether the grid point that CVMESH checks for a point that it finds at
    // (xc, yc), counting from 0, is wet: the lower left corner of its cell.
    [[nodiscard]] bool active(float xc, float yc) const {
        return g_.wet(static_cast<int>(xc + 3.001F) - 2, static_cast<int>(yc + 3.001F) - 2);
    }

    // Whether (xp, yp) might lie on a segment of the outline in
    // dry_corners_, with a wide margin on the distance from it and the
    // location along it that CVMESH accepts.
    [[nodiscard]] bool near_dry_corner(float xp, float yp) const {
        return std::any_of(dry_corners_.begin(), dry_corners_.end(), [xp, yp](const Segment& s) {
            const double dx = s.x2 - s.x1;
            const double dy = s.y2 - s.y1;
            const double rx = static_cast<double>(xp) - s.x1;
            const double ry = static_cast<double>(yp) - s.y1;
            const double slen2 = (dx * dx) + (dy * dy);
            const double reldis = std::abs((rx * dy) - (ry * dx)) / slen2;
            const double relloc = ((rx * dx) + (ry * dy)) / slen2;
            return reldis < 0.02 && relloc > -0.01 && relloc < 1.01;
        });
    }

    const CurvilinearGrid& g_;
    std::vector<int> kgrbnd_;
    int ngrbnd_;
    bool oned_;
    std::size_t pad_;
    std::vector<float> xcgrid_;
    std::vector<float> ycgrid_;
    // A segment of the outline, from (x1, y1) to (x2, y2).
    struct Segment {
        double x1;
        double y1;
        double x2;
        double y2;
    };
    std::vector<Segment> dry_corners_;
};

// RELLOC of the points beside each segment of the outline: beyond either
// end of the range that CVMESH accepts, inside it where CVMESH rounds it to
// 0 or 1, just past that, and in the middle.
inline constexpr std::array kRelloc{-0.0015, -0.0005, 0.005,  0.015, 0.5,
                                    0.985,   0.995,   1.0005, 1.0015};
// Their distance from the segment's line, relative to its length, on either
// side: on it, close enough to lie on the outline, and too far.
inline constexpr std::array kReldis{-0.02, -0.005, 0., 0.005, 0.02};

// Calls visit(xp, yp, where) for each of the standard set of points on the
// 2-D grid g, where describing the point after what: on grid points and just
// beside them, inside cells, beside each segment of the outline that CGBOUN
// drew and of the joins between the outlines in locator's KGRBND, scattered
// over and around the grid, and far away.
template <typename Visit>
void visit_points(const CurvilinearGrid& g, const CvmeshLocator& locator, std::mt19937& rng,
                  const std::string& what, const Visit& visit) {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            const float x = g.x(ix, iy);
            const float y = g.y(ix, iy);
            visit(x, y, what + ", grid point");
            visit(std::nextafter(x, -kInfinity), std::nextafter(y, -kInfinity),
                  what + ", just beside a grid point");
            if (ix < g.mxc && iy < g.myc) {
                for (int k = 0; k < 3; ++k) {
                    const float s = unit(rng);
                    const float t = unit(rng);
                    const auto at = [s, t](float a, float b, float c, float d) {
                        return ((1.F - t) * (((1.F - s) * a) + (s * b))) +
                               (t * (((1.F - s) * c) + (s * d)));
                    };
                    visit(at(g.x(ix, iy), g.x(ix + 1, iy), g.x(ix, iy + 1), g.x(ix + 1, iy + 1)),
                          at(g.y(ix, iy), g.y(ix + 1, iy), g.y(ix, iy + 1), g.y(ix + 1, iy + 1)),
                          what + ", in a cell");
                }
            }
        }
    }

    const auto beside = [&](std::pair<int, int> p1, std::pair<int, int> p2,
                            const std::string& where) {
        const auto x1 = static_cast<double>(g.x(p1.first, p1.second));
        const auto y1 = static_cast<double>(g.y(p1.first, p1.second));
        const double dx = static_cast<double>(g.x(p2.first, p2.second)) - x1;
        const double dy = static_cast<double>(g.y(p2.first, p2.second)) - y1;
        for (const double r : kRelloc) {
            for (const double d : kReldis) {
                visit(static_cast<float>(x1 + (r * dx) - (d * dy)),
                      static_cast<float>(y1 + (r * dy) + (d * dx)), where);
            }
        }
    };
    // Each segment of each outline that CGBOUN drew, the closing one
    // included, and the segments that join the outlines in KGRBND.
    const std::string on_outline = what + ", beside the outline";
    const std::string on_join = what + ", beside a join between outlines";
    for (const Outline& outline : split(g.kgrbnd, g.ngrbnd)) {
        for (std::size_t n = 0; n < outline.size(); ++n) {
            beside(outline[n], outline[(n + 1) % outline.size()], on_outline);
        }
    }
    for (const auto& [p1, p2] : locator.joins()) {
        beside(p1, p2, on_join);
    }

    const auto [xmin, xmax] = std::minmax_element(g.xcgrid.begin(), g.xcgrid.end());
    const auto [ymin, ymax] = std::minmax_element(g.ycgrid.begin(), g.ycgrid.end());
    const float wx = *xmax - *xmin;
    const float wy = *ymax - *ymin;
    std::uniform_real_distribution<float> px(*xmin - (0.2F * wx), *xmax + (0.2F * wx));
    std::uniform_real_distribution<float> py(*ymin - (0.2F * wy), *ymax + (0.2F * wy));
    for (int k = 0; k < 200; ++k) {
        const float xp = px(rng);
        const float yp = py(rng);
        visit(xp, yp, what + ", scattered");
    }
    for (const float f : {-2.F, 0.5F, 3.F}) {
        for (const float h : {-2.F, 0.5F, 3.F}) {
            visit(*xmin + (f * wx), *ymin + (h * wy), what + ", far away");
        }
    }
}

}  // namespace barracuda::differential
