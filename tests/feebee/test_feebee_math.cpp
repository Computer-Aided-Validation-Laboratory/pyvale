// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2026 The Computer Aided Validation Team
// ================================================================================

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <sstream>
#include <string_view>
#include <vector>

#include <Eigen/Geometry>

#include "rtbvh.h"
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

constexpr double MISS = std::numeric_limits<double>::infinity();

struct Checks {
    int failures = 0;
    int failures_at_group_start = 0;
    std::ostringstream context;

    void finish_group(std::string_view name) {
        if (failures == failures_at_group_start) {
            std::cout << "[PASS] " << name << '\n';
        }
        failures_at_group_start = failures;
    }

    std::ostream& test(std::string_view name, std::size_t nodes = 0) {
        context.str("");
        if (nodes != 0) {
            context << (nodes == TRI3 || nodes == TRI6 ? "TRI" : "QUAD") << nodes << ' ';
        }
        return context << name;
    }

    std::ostream& fail() {
        ++failures;
        return std::cerr << "[FAIL] " << context.str() << ": "
                         << std::setprecision(std::numeric_limits<double>::max_digits10);
    }

    void close(std::string_view quantity, double actual, double expected,
               double tolerance = 1e-12) {
        // Exact equality also handles the +infinity returned for a missed ray.
        if (actual == expected || std::abs(actual - expected) <= tolerance) {
            return;
        }
        fail() << quantity << ": expected " << expected << ", got " << actual << " (tolerance "
               << std::setprecision(6) << tolerance << ")\n";
    }
};

template <std::size_t N>
void test_interpolation_and_jacobian(Checks& checks, std::span<const Point, N> nodes, auto shape,
                                     auto jacobian) {
    // At node i, only basis function i should contribute, with weight 1.
    std::array<EiVector3d, N> surface;
    for (std::size_t i = 0; i < N; ++i) {
        const auto [x, y] = nodes[i];
        const auto weights = shape(x, y);
        for (std::size_t j = 0; j < N; ++j) {
            checks.test("Nodal interpolation", N) << " at node " << i << ", basis " << j;
            checks.close("Nodal weight", weights[j], i == j ? 1.0 : 0.0);
        }
        surface[i] = {x, y, 1 + x * y};
    }

    // The weights must sum to one and reproduce z = 1 + xy and both tangents exactly.
    for (const auto [x, y] : {Point{0.2, 0.3}, Point{0.6, 0.1}}) {
        checks.test("Saddle interpolation", N) << " at (" << x << ", " << y << ')';
        const auto weights = shape(x, y);
        checks.close("Partition of unity", std::accumulate(weights.begin(), weights.end(), 0.0), 1);
        EiVector3d position = EiVector3d::Zero();
        for (std::size_t i = 0; i < N; ++i) {
            position += weights[i] * surface[i];
        }
        checks.close("Position error", (position - EiVector3d{x, y, 1 + x * y}).norm(), 0);

        const auto tangents = jacobian(x, y, surface);
        checks.close("xi tangent error", (tangents.col(0) - Eigen::Vector3d{1, 0, y}).norm(), 0);
        checks.close("eta tangent error", (tangents.col(1) - Eigen::Vector3d{0, 1, x}).norm(), 0);
    }

    // Lift one node at a time to isolate each basis derivative. Centred differences
    // are exact here: each basis is at most quadratic in either coordinate alone.
    constexpr double X = 0.25, Y = 0.375, H = 0.125;
    for (auto& node : surface) {
        node.z() = 0;
    }
    for (std::size_t i = 0; i < N; ++i) {
        checks.test("Jacobian vs centred differences", N) << ", basis " << i;
        surface[i].z() = 1;
        const auto derivatives = jacobian(X, Y, surface);
        const double dx = (shape(X + H, Y)[i] - shape(X - H, Y)[i]) / (2 * H);
        const double dy = (shape(X, Y + H)[i] - shape(X, Y - H)[i]) / (2 * H);
        checks.close("dN/dxi", derivatives(2, 0), dx);
        checks.close("dN/deta", derivatives(2, 1), dy);
        surface[i].z() = 0;
    }
}

std::vector<double> sample_nodes(std::span<const Point> nodes, auto height) {
    std::vector<double> coordinates;
    coordinates.reserve(3 * nodes.size());
    for (const auto [x, y] : nodes) {
        coordinates.insert(coordinates.end(), {x, y, height(x, y)});
    }
    return coordinates;
}

void test_hit_under_scale_and_rigid_motion(Checks& checks, std::span<const Point> nodes,
                                           auto intersect, double curvature) {
    const auto height = [curvature](double x, double y) {
        return x - y + curvature * (x * x + 2 * y * y);
    };
    const auto coordinates = sample_nodes(nodes, height);
    constexpr double X = 0.2, Y = 0.3;
    const Eigen::Vector3d point{X, Y, height(X, Y)};
    const Eigen::Vector3d normal{-1 - 2 * curvature * X, 1 - 4 * curvature * Y, 1};
    const Eigen::Vector3d direction = Eigen::Vector3d{0.1, -0.2, -1}.normalized();

    // Transform the ray and surface together. The distance scales, the normal rotates,
    // and the hit retains its original parent coordinates (X, Y).
    const auto check_hit = [&](double scale, const Eigen::Isometry3d& pose) {
        checks.test("Intersection", nodes.size())
            << " (curvature=" << curvature << ", scale=" << scale
            << (pose.matrix().isIdentity() ? ")" : ", rigid motion)");
        auto transformed = coordinates;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            Eigen::Map<Eigen::Vector3d> node(transformed.data() + 3 * i);
            node = pose * (scale * node);
        }
        const Ray ray{pose * (scale * (point - 2 * direction)), pose.linear() * direction};
        const auto hit = intersect(ray, transformed, 1);
        const double distance_tol = 1e-12 + 1e-9 * scale;
        checks.close("Hit distance", hit.t_values(0), 2 * scale, distance_tol);
        if (!std::isfinite(hit.t_values(0))) {
            return;
        }

        // Convert the absolute residual floor to parent units. The steepest slope
        // in these fixtures changes by two per unit of eta.
        const double parent_tol = distance_tol / scale;
        const double normal_tol = 2 * parent_tol;

        // TRI3 stores (1-x-y, x, y); the other kernels put x and y first.
        const int first = nodes.size() == TRI3 ? 1 : 0;
        checks.close("Parent xi", hit.elem_interp_coords(0, first), X, parent_tol);
        checks.close("Parent eta", hit.elem_interp_coords(0, first + 1), Y, parent_tol);
        const Eigen::Vector3d actual = hit.geometric_normals.row(0).normalized();
        checks.close("Oriented normal error", (actual - pose.linear() * normal.normalized()).norm(),
                     0, normal_tol);
    };

    // Reference triangles span [0, 1] and quads span [-1, 1].
    const double width = nodes[1].x - nodes[0].x;
    for (double scale : {1e-3 / width, 1.0, 1e3}) {
        check_hit(scale, Eigen::Isometry3d::Identity());
    }
    const Eigen::AngleAxisd rotation(0.7, Eigen::Vector3d{1, 2, 3}.normalized());
    check_hit(1, Eigen::Translation3d{3, -2, 5} * rotation);
}

TLAS build_test_bvh(std::span<const double> coordinates, std::size_t nodes_per_element) {
    const auto elements = coordinates.size() / (3 * nodes_per_element);
    const std::vector<double> normals(coordinates.size());
    const std::vector<double> colours(3 * elements, 1.0);
    const FeebeeMesh mesh{.element_count = elements,
                          .nodes_per_element = static_cast<int>(nodes_per_element),
                          .material = FEEBEE_UNLIT,
                          .coordinates = {coordinates.data(), coordinates.size()},
                          .normals = {normals.data(), normals.size()},
                          .colors = {colours.data(), colours.size()}};
    const FeebeeScene scene{.meshes = &mesh, .mesh_count = 1, .frame_count = 1};
    return build_acceleration_structures(scene, FEEBEE_FLAT, 0, 0);
}

void test_bvh_bounds_contain_surface(Checks& checks, std::span<const Point> nodes, auto height) {
    checks.test("BVH surface containment", nodes.size());
    const auto tree = build_test_bvh(sample_nodes(nodes, height), nodes.size());
    if (tree.blases.size() != 1 || tree.blases.front().tree_nodes.empty()) {
        checks.fail() << "Expected one BLAS with a root node\n";
        return;
    }
    const auto& box = tree.blases.front().tree_nodes.front().bounding_box;

    const bool triangle = nodes.size() == TRI3 || nodes.size() == TRI6;
    const double lower = triangle ? 0 : -1;
    for (double x = lower; x <= 1; x += 0.25) {
        for (double y = lower; y <= (triangle ? 1 - x : 1); y += 0.25) {
            const EiVector3d point{x, y, height(x, y)};
            for (int axis = 0; axis < 3; ++axis) {
                if (!(box.corner_min[axis] <= point[axis] && point[axis] <= box.corner_max[axis])) {
                    checks.fail() << "Point (" << point << ") outside " << "xyz"[axis]
                                  << " bounds [" << box.corner_min[axis] << ", "
                                  << box.corner_max[axis] << "]\n";
                    return;
                }
            }
        }
    }
}

void test_nearest_root_in_segment(Checks& checks, std::span<const Point> nodes, auto intersect,
                                  auto height, double y, double z, double root) {
    const auto coordinates = sample_nodes(nodes, height);
    // Starting at x = +/-2 gives hits at t = 2 - root and 2 + root in either direction.
    // Reversing the ray swaps which physical point is nearer.
    for (double direction : {-1.0, 1.0}) {
        const auto check_segment = [&](double t_min, double t_max, double expected_t) {
            checks.test("Nearest root", nodes.size())
                << (direction > 0 ? " (+x)" : " (-x)") << ", t in [" << t_min << ", " << t_max
                << ']';
            Ray ray{{-2 * direction, y, z}, {direction, 0, 0}};
            ray.t_min = t_min;
            ray.t_max = t_max;
            const auto hit = intersect(ray, coordinates, 1);
            checks.close("Distance", hit.t_values(0), expected_t, 1e-9);
            if (expected_t != MISS && std::isfinite(hit.t_values(0))) {
                const double expected_xi = direction * (expected_t - 2);
                checks.close("Parent xi", hit.elem_interp_coords(0, 0), expected_xi, 1e-9);
            }
        };

        constexpr double UNBOUNDED = std::numeric_limits<double>::infinity();
        const double near_t = 2 - root;
        const double far_t = 2 + root;
        check_segment(0, UNBOUNDED, near_t);
        check_segment(2, UNBOUNDED, far_t);
        check_segment(0, 2, near_t);
        check_segment(0, 1, MISS);
    }
}

std::vector<double> make_triangle_layers(std::initializer_list<double> depths) {
    std::vector<double> coordinates;
    for (double z : depths) {
        coordinates.insert(coordinates.end(), {0, 0, z, 1, 0, z, 0, 1, z});
    }
    return coordinates;
}

void test_triangle_clipping_and_barycentrics(Checks& checks) {
    checks.test("Ray segment clipping", TRI3);
    // The ray crosses all three triangles, but only the middle one lies inside the segment.
    const auto coordinates = make_triangle_layers({1, 2, 3});
    Ray ray{{0.2, 0.3, 0}, {0, 0, 1}};
    ray.t_min = 1.5;
    ray.t_max = 2.5;
    const auto hits = intersect_bvh_tri3(ray, coordinates, 3);

    checks.close("Before t_min", hits.t_values(0), MISS);
    checks.close("Inside segment", hits.t_values(1), 2);
    checks.close("After t_max", hits.t_values(2), MISS);
    if (!std::isfinite(hits.t_values(1))) {
        return; // A miss leaves the interpolation coordinates uninitialised.
    }

    const EiVector3d weights = hits.elem_interp_coords.row(1);
    checks.close("Barycentric error", (weights - EiVector3d{0.5, 0.2, 0.3}).norm(), 0);
}

void test_bvh_nearest_hit(Checks& checks) {
    // Shuffle the layers across multiple leaves, then clip away one hit at a time.
    const auto tree = build_test_bvh(make_triangle_layers({4, 1, 6, 3, 5, 2}), TRI3);
    Ray ray{{0.2, 0.3, 0}, {0, 0, 1}};
    ray.t_min = 0.5;
    for (double expected : {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, MISS}) {
        checks.test("Nearest BVH hit", TRI3) << ", t_min=" << ray.t_min;
        HitRecord hit;
        const bool found = intersect_TLAS(ray, tree, hit);
        checks.close("Distance", found ? hit.t : MISS, expected);
        ray.t_min += 1;
    }
}

void test_medium_priority(Checks& checks) {
    const InteriorEntry glass{{0.1, 0.2, 0.3}, 1.5, 1, 7};
    const InteriorEntry water{{0.4, 0.1, 0.0}, 1.33, 2, 3};
    const InteriorEntry air{1.0};
    std::array<InteriorEntry, INTERIOR_LIST_MAX> media;
    std::uint8_t count = 0;
    const auto cross = [&](const InteriorEntry& boundary, const InteriorEntry& expected) {
        const bool entering =
            interior_toggle(media.data(), count, boundary.blas_idx, boundary.priority,
                            boundary.refractive_index, boundary.absorption);
        checks.test("Active medium")
            << (entering ? " entering " : " leaving ") << boundary.blas_idx;
        checks.close("Refractive index", interior_top_ri(media.data(), count, air.refractive_index),
                     expected.refractive_index);
        const auto absorption = interior_top_absorption(media.data(), count);
        checks.close("Absorption error", (absorption - expected.absorption).norm(), 0);
    };

    // Water takes priority even when glass is entered last.
    cross(glass, glass);
    cross(water, water);
    cross(glass, water);
    cross(glass, water);
    cross(water, glass);
    cross(glass, air);
}

void test_fresnel_and_absorption(Checks& checks) {
    checks.test("Fresnel reflectance");
    checks.close("Normal incidence", reflectance_fresnel(1, 1.5, 1, 1), 0.04);
    checks.close("Matched indices", reflectance_fresnel(1.5, 1.5, 0.6, 0.6), 0);

    // At Brewster's angle for n2/n1 = 3/2, Rp = 0 and Rs = (5/13)^2.
    const double incident = 2 / std::sqrt(13.0);
    const double transmitted = 3 / std::sqrt(13.0);
    checks.close("Brewster reflectance", reflectance_fresnel(1, 1.5, incident, transmitted),
                 25.0 / 338);

    // Over two units of travel, the channels retain 1, 1/4 and 1/16 of their input.
    checks.test("Beer-Lambert absorption over two segments");
    const EiVector3d absorption{0, std::numbers::ln2, 2 * std::numbers::ln2};
    EiVector3d colour{0.5, 0.8, 1};
    apply_absorption(colour, absorption, 0.5);
    apply_absorption(colour, absorption, 1.5);
    checks.close("Colour error", (colour - EiVector3d{0.5, 0.2, 0.0625}).norm(), 0);
}

} // namespace

int main() {
    Checks checks;
    namespace shape = shapefuncs;
    constexpr auto tri6 = std::span{TRI_NODES};
    constexpr auto tri3 = tri6.first<3>();
    constexpr auto quad9 = std::span{QUAD_NODES};
    constexpr auto quad8 = quad9.first<8>();
    constexpr auto quad4 = quad9.first<4>();

    test_interpolation_and_jacobian(checks, tri6, shape::compute_shape_tri6,
                                    shape::get_face_Jacobian_tri6);
    test_interpolation_and_jacobian(checks, quad4, shape::compute_shape_quad4,
                                    shape::get_face_Jacobian_quad4);
    test_interpolation_and_jacobian(checks, quad8, shape::compute_shape_quad8,
                                    shape::get_face_Jacobian_quad8);
    test_interpolation_and_jacobian(checks, quad9, shape::compute_shape_quad9,
                                    shape::get_face_Jacobian_quad9);
    checks.finish_group("Nodal interpolation, partition of unity and surface derivatives");

    test_hit_under_scale_and_rigid_motion(checks, tri3, intersect_bvh_tri3, 0);
    test_hit_under_scale_and_rigid_motion(checks, quad4, intersect_bvh_quad4, 0);
    for (double curvature : {0.0, 0.5}) {
        test_hit_under_scale_and_rigid_motion(checks, tri6, intersect_bvh_tri6, curvature);
        test_hit_under_scale_and_rigid_motion(checks, quad8, intersect_bvh_quad8, curvature);
        test_hit_under_scale_and_rigid_motion(checks, quad9, intersect_bvh_quad9, curvature);
    }
    checks.finish_group(
        "Hit distance, parent coordinates and normals under scale and rigid motion");

    test_triangle_clipping_and_barycentrics(checks);
    checks.finish_group("Ray segment clipping and barycentric coordinates");

    test_bvh_nearest_hit(checks);
    checks.finish_group("BVH finds the nearest unclipped triangle regardless of mesh order");

    const auto plane = [](double x, double y) { return x - y; };
    // Place each peak on the sampling grid but between element nodes.
    const auto dome = [](double centre, double curvature) {
        return [centre, curvature](double x, double y) {
            x -= centre;
            y -= centre;
            return 2 - curvature * (x * x + y * y);
        };
    };
    test_bvh_bounds_contain_surface(checks, tri3, plane);
    test_bvh_bounds_contain_surface(checks, quad4, plane);
    test_bvh_bounds_contain_surface(checks, tri6, dome(0.25, 2));
    test_bvh_bounds_contain_surface(checks, quad8, dome(0, 1));
    test_bvh_bounds_contain_surface(checks, quad9, dome(0.5, 1));
    checks.finish_group("BVH bounds contain the sampled surface, including non-nodal peaks");

    const auto cylinder = [](double x, double) { return x * x; };
    const auto bulge = [](double x, double y) { return (1 - x * x) * (1 - y * y); };
    test_nearest_root_in_segment(checks, quad8, intersect_bvh_quad8, cylinder, 0.75, 0.75,
                                 std::sqrt(0.75));
    test_nearest_root_in_segment(checks, quad9, intersect_bvh_quad9, bulge, 0, 0.75, 0.5);
    checks.finish_group("Nearest root within the ray segment from either direction");

    test_medium_priority(checks);
    checks.finish_group("Overlapping media select optical properties by priority, not entry order");

    test_fresnel_and_absorption(checks);
    checks.finish_group("Fresnel reflection and Beer-Lambert absorption");

    if (checks.failures != 0) {
        std::cerr << "\nFeebee math: " << checks.failures << " checks failed.\n";
        return EXIT_FAILURE;
    }
    std::cout << "\nFeebee math: all checks passed.\n";
    return EXIT_SUCCESS;
}
