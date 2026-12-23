// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2026 The Computer Aided Validation Team
// ================================================================================

#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

#include "rtmaterials.h"
#include "rtrayintersection.h"
#include "rtshapefuncs.h"

namespace {

struct Point {
    double x, y;
};

constexpr std::array<Point, 6> TRI_NODES{{{0, 0}, {1, 0}, {0, 1}, {0.5, 0}, {0.5, 0.5}, {0, 0.5}}};
constexpr std::array<Point, 9> QUAD_NODES{
    {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {0, -1}, {1, 0}, {0, 1}, {-1, 0}, {0, 0}}};

void check_close(std::string_view quantity, double actual, double expected,
                 double tolerance = 1e-12) {
    // Exact equality also handles the +infinity returned for a missed ray.
    if (actual == expected || std::abs(actual - expected) <= tolerance) {
        return;
    }
    std::cerr << std::setprecision(17) << quantity << ": expected " << expected << ", got "
              << actual << " (tolerance " << tolerance << ")\n";
    std::exit(EXIT_FAILURE);
}

template <std::size_t N>
void test_shape_functions(std::span<const Point, N> nodes, auto shape, auto jacobian) {
    std::cout << "Shape functions and Jacobian, " << N << " nodes\n";
    std::array<EiVector3d, N> surface;
    for (std::size_t i = 0; i < N; ++i) {
        const auto [x, y] = nodes[i];
        const auto weights = shape(x, y);
        for (std::size_t j = 0; j < N; ++j) {
            check_close("Nodal weight", weights[j], i == j ? 1.0 : 0.0);
        }
        surface[i] = {x, y, 1 + x * y};
    }

    // All four bases can represent this saddle and its tangents exactly.
    for (const auto [x, y] : {Point{0.2, 0.3}, Point{0.6, 0.1}}) {
        const auto weights = shape(x, y);
        check_close("Partition of unity", std::accumulate(weights.begin(), weights.end(), 0.0), 1);
        EiVector3d position = EiVector3d::Zero();
        for (std::size_t i = 0; i < N; ++i) {
            position += weights[i] * surface[i];
        }
        check_close("Position error", (position - EiVector3d{x, y, 1 + x * y}).norm(), 0);

        const auto tangents = jacobian(x, y, surface);
        check_close("First tangent error", (tangents.col(0) - Eigen::Vector3d{1, 0, y}).norm(), 0);
        check_close("Second tangent error", (tangents.col(1) - Eigen::Vector3d{0, 1, x}).norm(), 0);
    }
}

void test_intersection(std::span<const Point> nodes, auto intersect, double curvature) {
    std::cout << "Ray intersection, " << nodes.size() << " nodes, curvature " << curvature << '\n';
    const auto height = [curvature](double x, double y) {
        return x - y + curvature * (x * x + 2 * y * y);
    };
    std::vector<double> coordinates;
    for (const auto [x, y] : nodes) {
        coordinates.insert(coordinates.end(), {x, y, height(x, y)});
    }

    // Aim an oblique unit ray at a known surface point, independently of the FE interpolation.
    constexpr double X = 0.2, Y = 0.3;
    const EiVector3d point{X, Y, height(X, Y)};
    const EiVector3d normal{-1 - 2 * curvature * X, 1 - 4 * curvature * Y, 1};
    const EiVector3d direction = EiVector3d{0.1, -0.2, -1}.normalized();
    const Ray ray{point - 2 * direction, direction};
    const auto hit = intersect(ray, coordinates, 1);

    // Newton's stopping criterion is relative to the element diagonal.
    check_close("Hit distance", hit.t_values(0), 2, 1e-9);
    const EiVector3d actual_normal = hit.geometric_normals.row(0).normalized();
    check_close("Oriented normal error", (actual_normal - normal.normalized()).norm(), 0, 1e-9);
}

void test_ray_segment() {
    // The ray crosses all three triangles, but only the middle one lies inside the segment.
    std::vector<double> coordinates;
    for (double z : {1.0, 2.0, 3.0}) {
        coordinates.insert(coordinates.end(), {0, 0, z, 1, 0, z, 0, 1, z});
    }
    Ray ray{{0.2, 0.3, 0}, {0, 0, 1}};
    ray.t_min = 1.5;
    ray.t_max = 2.5;
    const auto hits = intersect_bvh_tri3(ray, coordinates, 3);

    constexpr double MISS = std::numeric_limits<double>::infinity();
    check_close("Before t_min", hits.t_values(0), MISS);
    check_close("Inside segment", hits.t_values(1), 2);
    check_close("After t_max", hits.t_values(2), MISS);
    const EiVector3d weights = hits.elem_interp_coords.row(1);
    check_close("Barycentric error", (weights - EiVector3d{0.5, 0.2, 0.3}).norm(), 0);
}

void test_optics() {
    check_close("Normal incidence", reflectance_fresnel(1, 1.5, 1, 1), 0.04);
    check_close("Matched indices", reflectance_fresnel(1.5, 1.5, 0.6, 0.6), 0);

    // At Brewster's angle for n2/n1 = 3/2, Rp = 0 and Rs = (5/13)^2.
    const double incident = 2 / std::sqrt(13.0);
    const double transmitted = 3 / std::sqrt(13.0);
    check_close("Brewster reflectance", reflectance_fresnel(1, 1.5, incident, transmitted),
                25.0 / 338);

    const EiVector3d absorption{0, std::numbers::ln2, 2 * std::numbers::ln2};
    EiVector3d colour{0.5, 0.8, 1};
    apply_absorption(colour, absorption, 0.5);
    apply_absorption(colour, absorption, 1.5);
    check_close("Beer-Lambert error", (colour - EiVector3d{0.5, 0.2, 0.0625}).norm(), 0);
}

} // namespace

int main() {
    namespace shape = shapefuncs;
    constexpr auto tri6 = std::span{TRI_NODES};
    constexpr auto tri3 = tri6.first<3>();
    constexpr auto quad9 = std::span{QUAD_NODES};
    constexpr auto quad8 = quad9.first<8>();
    constexpr auto quad4 = quad9.first<4>();

    test_shape_functions(tri6, shape::compute_shape_tri6, shape::get_face_Jacobian_tri6);
    test_shape_functions(quad4, shape::compute_shape_quad4, shape::get_face_Jacobian_quad4);
    test_shape_functions(quad8, shape::compute_shape_quad8, shape::get_face_Jacobian_quad8);
    test_shape_functions(quad9, shape::compute_shape_quad9, shape::get_face_Jacobian_quad9);

    test_intersection(tri3, intersect_bvh_tri3, 0);
    test_intersection(quad4, intersect_bvh_quad4, 0);
    for (double curvature : {0.0, 0.5}) {
        test_intersection(tri6, intersect_bvh_tri6, curvature);
        test_intersection(quad8, intersect_bvh_quad8, curvature);
        test_intersection(quad9, intersect_bvh_quad9, curvature);
    }
    test_ray_segment();
    test_optics();
}
