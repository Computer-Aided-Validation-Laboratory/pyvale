// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

// STD header files
#include <iostream>
#include <limits>

// ray tracer header files
#include "rtrayintersection.h"
#include "rtelemconstants.h"
#include "rtmathutils.h"
#include "rtbvh.h"
#include "rtcolorsampling.h"
#include "rtshapefuncs.h"
#include "rtmaterials.h"
#include "rteigentypes.h"



// ================================================================================
// Scalar element hit result and direct planar kernels (Step A2)
// ================================================================================

struct ScalarElemHit {
    double t {std::numeric_limits<double>::infinity()};
    EiVector3d interp_coords {0.0, 0.0, 0.0};
    EiVector3d geometric_normal {0.0, 0.0, 0.0};
};

static inline EiVector3d load_vec3(const double* ptr) {
    return EiVector3d(ptr[0], ptr[1], ptr[2]);
}

static inline EiVector3d lerp_vec3(const EiVector3d& a, const EiVector3d& b, double alpha) {
    return a + alpha * (b - a);
}

static inline bool intersect_tri3_scalar(
    const Ray& ray,
    const double* elem_coords,
    double max_t,
    ScalarElemHit& hit_out) {
    static constexpr double EPSILON = 1e-12;
    const EiVector3d node0 = load_vec3(elem_coords + 0);
    const EiVector3d node1 = load_vec3(elem_coords + 3);
    const EiVector3d node2 = load_vec3(elem_coords + 6);

    const EiVector3d edge0 = node1 - node0;
    const EiVector3d edge2 = node2 - node0;
    const EiVector3d p_vec = ray.direction.cross(edge2);
    const double det = edge0.dot(p_vec);
    if (std::abs(det) <= EPSILON) {
        return false;
    }

    const double inv_det = 1.0 / det;
    const EiVector3d t_vec = ray.origin - node0;
    const double bary_u = t_vec.dot(p_vec) * inv_det;
    if (bary_u < 0.0 || bary_u > 1.0) {
        return false;
    }

    const EiVector3d q_vec = t_vec.cross(edge0);
    const double bary_v = ray.direction.dot(q_vec) * inv_det;
    if (bary_v < 0.0 || (bary_u + bary_v) > 1.0) {
        return false;
    }

    const double t_val = edge2.dot(q_vec) * inv_det;
    if (t_val < ray.t_min || t_val > ray.t_max || t_val >= max_t) {
        return false;
    }

    hit_out.t = t_val;
    hit_out.interp_coords = EiVector3d(1.0 - bary_u - bary_v, bary_u, bary_v);
    hit_out.geometric_normal = edge0.cross(edge2);
    return true;
}

static inline bool intersect_quad4_scalar(
    const Ray& ray,
    const double* elem_coords,
    double max_t,
    ScalarElemHit& hit_out) {
    static constexpr double EPSILON = 1e-11;
    const EiVector3d corner_bl = load_vec3(elem_coords + 0);
    const EiVector3d corner_br = load_vec3(elem_coords + 3);
    const EiVector3d corner_tr = load_vec3(elem_coords + 6);
    const EiVector3d corner_tl = load_vec3(elem_coords + 9);

    const EiVector3d edge_left = corner_tl - corner_bl;
    const EiVector3d edge_right = corner_tr - corner_br;
    const EiVector3d edge_top = corner_tr - corner_tl;

    const EiVector3d quad_normal = (corner_br - corner_bl).cross(corner_tl - corner_tr);
    const EiVector3d rel_bl = corner_bl - ray.origin;
    const EiVector3d rel_br = corner_br - ray.origin;

    const double a_coef = rel_bl.cross(ray.direction).dot(edge_left);
    const double c_coef = quad_normal.dot(ray.direction);
    const double b_coef = rel_br.cross(ray.direction).dot(edge_right) - (a_coef + c_coef);
    const double disc_sq = b_coef * b_coef - 4.0 * a_coef * c_coef;
    if (disc_sq <= EPSILON) {
        return false;
    }
    const double disc = std::sqrt(disc_sq);

    double root_u1 = -1.0;
    double root_u2 = -1.0;
    if (std::abs(c_coef) < EPSILON) {
        if (std::abs(b_coef) >= EPSILON) {
            root_u1 = -a_coef / b_coef;
        }
    } else {
        const double signed_disc = (b_coef >= 0.0) ? disc : -disc;
        const double tmp_root = (-b_coef - signed_disc) * 0.5;
        root_u1 = tmp_root / c_coef;
        if (std::abs(tmp_root) >= EPSILON) {
            root_u2 = a_coef / tmp_root;
        }
    }

    double best_t = std::numeric_limits<double>::infinity();
    double best_u = -1.0;
    double best_v = -1.0;

    if (root_u1 >= 0.0 && root_u1 <= 1.0) {
        const EiVector3d pa = lerp_vec3(rel_bl, rel_br, root_u1);
        const EiVector3d pb = lerp_vec3(edge_left, edge_right, root_u1);
        const EiVector3d n_vec = ray.direction.cross(pb);
        const double det = n_vec.squaredNorm();
        if (det > EPSILON) {
            const EiVector3d n_cross = n_vec.cross(pa);
            const double t1 = n_cross.dot(pb) / det;
            const double v_num = n_cross.dot(ray.direction);
            if (t1 > EPSILON && v_num >= 0.0 && det >= v_num) {
                best_t = t1;
                best_u = root_u1;
                best_v = v_num / det;
            }
        }
    }

    if (root_u2 >= 0.0 && root_u2 <= 1.0) {
        const EiVector3d pa = lerp_vec3(rel_bl, rel_br, root_u2);
        const EiVector3d pb = lerp_vec3(edge_left, edge_right, root_u2);
        const EiVector3d n_vec = ray.direction.cross(pb);
        const double det = n_vec.squaredNorm();
        if (det > EPSILON) {
            const EiVector3d n_cross = n_vec.cross(pa);
            const double t2 = n_cross.dot(pb) / det;
            const double v_num = n_cross.dot(ray.direction);
            if (t2 > EPSILON && t2 < best_t && v_num >= 0.0 && det >= v_num) {
                best_t = t2;
                best_u = root_u2;
                best_v = v_num / det;
            }
        }
    }

    if (best_t < ray.t_min || best_t > ray.t_max || best_t >= max_t || !std::isfinite(best_t)) {
        return false;
    }

    const EiVector3d du = lerp_vec3(edge_left, edge_top, best_v);
    const EiVector3d dv = lerp_vec3(edge_left, edge_right, best_u);
    hit_out.t = best_t;
    hit_out.interp_coords = EiVector3d(2.0 * best_u - 1.0, 2.0 * best_v - 1.0, 0.0);
    hit_out.geometric_normal = du.cross(dv);
    return true;
}

// ================================================================================
// TRI3 intersection
// ================================================================================

IntersectionOutput intersect_bvh_tri3(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count,
    const unsigned int element_offset) {
    static constexpr size_t COORDS_PER_ELEMENT = static_cast<size_t>(ElementNodeCount::TRI3) * NODE_COORDINATES;
    const unsigned int active_count = std::min(bvh_node_triangle_count, MAX_ELEMENTS_PER_LEAF);

    IntersectionOutput output{
        EiLeafArray3d::Zero(),
        EiLeafMatrix3d::Zero(),
        EiLeafArray1d::Constant(std::numeric_limits<double>::infinity()),
        active_count
    };
    for (unsigned int lane = 0; lane < active_count; ++lane) {
        const size_t base = (static_cast<size_t>(element_offset) + lane) * COORDS_PER_ELEMENT;
        ScalarElemHit hit;
        if (intersect_tri3_scalar(ray, node_coords.data() + base, std::numeric_limits<double>::infinity(), hit)) {
            output.t_values(lane) = hit.t;
            output.elem_interp_coords.row(lane) = hit.interp_coords.array();
            output.geometric_normals.row(lane) = hit.geometric_normal;
        }
    }
    return output;
}

// ================================================================================
 //  QUAD4 intersection
// ================================================================================

IntersectionOutput intersect_bvh_quad4(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count,
    const unsigned int element_offset){
    static constexpr size_t COORDS_PER_ELEMENT = static_cast<size_t>(ElementNodeCount::QUAD4) * NODE_COORDINATES;
    const unsigned int active_count = std::min(bvh_node_quad_count, MAX_ELEMENTS_PER_LEAF);

    IntersectionOutput output{
        EiLeafArray3d::Zero(),
        EiLeafMatrix3d::Zero(),
        EiLeafArray1d::Constant(std::numeric_limits<double>::infinity()),
        active_count
    };
    for (unsigned int lane = 0; lane < active_count; ++lane) {
        const size_t base = (static_cast<size_t>(element_offset) + lane) * COORDS_PER_ELEMENT;
        ScalarElemHit hit;
        if (intersect_quad4_scalar(ray, node_coords.data() + base, std::numeric_limits<double>::infinity(), hit)) {
            output.t_values(lane) = hit.t;
            output.elem_interp_coords.row(lane) = hit.interp_coords.array();
            output.geometric_normals.row(lane) = hit.geometric_normal;
        }
    }
    return output;
}


// ================================================================================
//  TRI6, QUAD8, QUAD9: initial guess generation for the Newton solver
// ================================================================================

struct InitialGuess
{
    bool valid = false;
    Eigen::Vector2d gh;
    double t;
};

inline double edgeFunction(
    const EiVector2d& a,
    const EiVector2d& b,
    const EiVector2d& p)
{
    return (p.x() - a.x()) * (b.y() - a.y())
         - (p.y() - a.y()) * (b.x() - a.x());
}

bool barycentric_test(
    EiVector2d p,
    EiVector2d a,
    EiVector2d b,
    EiVector2d c,
    EiVector3d& bc)
{
    EiVector2d v0=b-a;
    EiVector2d v1=c-a;
    EiVector2d v2=p-a;

    double d00=v0.dot(v0);
    double d01=v0.dot(v1);
    double d11=v1.dot(v1);
    double d20=v2.dot(v0);
    double d21=v2.dot(v1);

    double denom=d00*d11-d01*d01;
    if(std::abs(denom)<1e-12) return false;

    double v=(d11*d20-d01*d21)/denom;
    double w=(d00*d21-d01*d20)/denom;
    double u=1.0-v-w;

    bc={u,v,w};

    return u>=0 && v>=0 && w>=0;
}

// Reference coordinates and edge connectivity for QUAD8 and QUAD9
static const Eigen::Vector2d uv_nodes_quad8[8] =
{
    {-1.0,-1.0},
    { 1.0,-1.0},
    { 1.0, 1.0},
    {-1.0, 1.0},
    { 0.0,-1.0},
    { 1.0, 0.0},
    { 0.0, 1.0},
    {-1.0, 0.0}
};
static const Eigen::Vector2d uv_nodes_quad9[9] =
{
    {-1.0,-1.0},
    { 1.0,-1.0},
    { 1.0, 1.0},
    {-1.0, 1.0},
    { 0.0,-1.0},
    { 1.0, 0.0},
    { 0.0, 1.0},
    {-1.0, 0.0},
    { 0.0, 0.0}
};
static const int edge_nodes_quad[4][3] =
{
    {0,4,1},
    {1,5,2},
    {2,6,3},
    {3,7,0}
};

// Reference coordinates and edge connectivity for TRI6
EiVector2d uv_nodes[6] = {
    {0.0,0.0},
    {1.0,0.0},
    {0.0,1.0},
    {0.5,0.0},
    {0.5,0.5},
    {0.0,0.5}
};
const int edge_nodes[3][3] =
{
    {0,3,1},
    {1,4,2},
    {2,5,0}
};


// Reference coordinates and edge connectivity for TRI6
static const Eigen::Vector2d uv_nodes_tri[6] = {
    {0.0,0.0},
    {1.0,0.0},
    {0.0,1.0},
    {0.5,0.0},
    {0.5,0.5},
    {0.0,0.5}
};
static const int edge_nodes_tri[3][3] =
{
    {0,3,1},
    {1,4,2},
    {2,5,0}
};


// Evaluate S(xi, eta) = sum_i N_i(xi, eta) * x_i for the TRI6, QUAD8, and QUAD9.
template<ElementNodeCount element_node_count>
static inline EiVector3d evaluate_surface(
    const double xi,
    const double eta,
    const std::array<EiVector3d, element_node_count>& nodes)
{
    static constexpr int NODES_PER_ELEMENT = static_cast<int>(element_node_count);

    std::array<double, NODES_PER_ELEMENT> N;

    if constexpr (element_node_count == ElementNodeCount::QUAD8) {
        N = shapefuncs::compute_shape_quad8(xi, eta);
    }
    else if constexpr (element_node_count == ElementNodeCount::QUAD9) {
        N = shapefuncs::compute_shape_quad9(xi, eta);
    }
    else if constexpr (element_node_count == ElementNodeCount::TRI6) {
        N = shapefuncs::compute_shape_tri6(xi, eta);
    }
    else {
        static_assert(
            element_node_count == ElementNodeCount::QUAD8 ||
            element_node_count == ElementNodeCount::QUAD9 ||
            element_node_count == ElementNodeCount::TRI6,
            "Unsupported ElementNodeCount. Supported values are "
            "QUAD8, QUAD9, and TRI6."
        );
    }

    EiVector3d S = EiVector3d::Zero();
    for (std::size_t i = 0; i < NODES_PER_ELEMENT; ++i) {
        S += N[i] * nodes[i];
    }

    return S;
}

double compute_winding_tri(const EiVector2d* proj)
{
    double winding = edgeFunction(proj[0], proj[1], proj[2]);
    return winding;
}

double compute_winding_quad(const EiVector2d* proj)
{
    double winding = 0.0;

    for(int i=0;i<4;i++)
    {
        int j=(i+1)&3;
        winding -= proj[i].x()*proj[j].y() - proj[j].x()*proj[i].y();
    }

    return winding;
}

void boundary_limit_quad(Eigen::Vector2d& gh)
{
    gh.x() = std::max(-1.0,std::min(1.0,gh.x()));

    gh.y() = std::max(-1.0,std::min(1.0,gh.y()));
}

// void boundary_limit_quad(Eigen::Vector2d& gh)
// {
//     double tol = 0.5;
//     gh.x() = std::max(-1.0 - tol, std::min(1.0 + tol, gh.x()));
//     gh.y() = std::max(-1.0 - tol, std::min(1.0 + tol, gh.y()));
// }


void boundary_limit_tri(Eigen::Vector2d& gh)
{
    gh = gh.cwiseMax(0.0).cwiseMin(1.0);
    if (gh.x() + gh.y() > 1.0)
    {
        double s = gh.x() + gh.y();
        gh /= s;
    }
}

static constexpr size_t MAX_HULL_POINTS = 12;

static void remove_duplicate_hull_points(
    std::array<EiVector2d, MAX_HULL_POINTS>& hull,
    std::array<Eigen::Vector2d, MAX_HULL_POINTS>& hull_uv,
    size_t& hull_count,
    double tol)
{
    if (hull_count < 2)
        return;

    const double tol2 = tol * tol;

    size_t write_idx = 1;
    for (size_t i = 1; i < hull_count; ++i)
    {
        if ((hull[i] - hull[write_idx - 1]).squaredNorm() > tol2)
        {
            hull[write_idx] = hull[i];
            hull_uv[write_idx] = hull_uv[i];
            ++write_idx;
        }
    }

    if (write_idx > 1 &&
        (hull[0] - hull[write_idx - 1]).squaredNorm() <= tol2)
    {
        --write_idx;
    }

    hull_count = write_idx;
}


// ================================================================================
//  Precision parameters for Newton solver and initial guess
// ================================================================================

// Minimum |det| accepted in the sub-triangle MT solve
static const double eps_sub_det = 1e-12;
// Minimum t accepted (initial guess and final acceptance floor)
static const double eps_t_min = 1e-7;

// Newton residual tolerance: max(eps_res_abs, eps_res_rel * find_element_diagonal)
static const double eps_res_rel = 1e-10;
static const double eps_res_abs = 1e-12;

// Parametric slack on [-1, 1]^2 for final acceptance
static const double eps_param_accept = 1e-6;
// Trust region: abort the Newton seed if (xi, eta) leaves this box
// static const double xi_eta_trust = 1.6;

// Newton iteration budget
static const int iter_max = 30;
static const double offset_perc = 0.00; // offset_perc*100% of element size

// Damping parameter for damped interpolation toward the center for initial guess
// It preserves the direction from center_uv toward the barycentric estimate, but limits the distance to alpha*100%.
// Alpha decreases, the point moves closer to the centre from the standard barycentric interpolation
// alpha = 1.0 -> standard barycentric interpolation
// alpha = 0.5 -> halfway toward center
// alpha = 0.0 -> always center
static const double alpha = 0.90;


// nodes[i] - Physical space, R3, Actual element node positions
// proj[i] - Projected space, R2, Node positions in the plane perpendicular to the ray
// hull[i] - Projected space, R2, Vertices of the adaptive hull
// hull_uv[i] - Reference space, R2, Reference coordinates associated with the hull vertices
// center - Projected space, R2, Arithmetic mean of the projected hull vertices
// center_uv - Reference space, R2, Arithmetic mean of the corresponding reference coordinates
// result.gh - Reference space, R2, Initial guess for the non-linear solver

// ================================================================================
//  TRI6, QUAD8, QUAD9 adaptive hulls and initial guess for Newton solver
// ================================================================================

struct RayProjectionBasis {
    EiVector3d ex;
    EiVector3d ey;
};

// The projection plane depends only on the ray, so all elements in a leaf
// can use the same axes.
static inline RayProjectionBasis build_ray_projection_basis(const Ray& ray)
{
    const EiVector3d& ez = ray.direction;
    assert(std::abs(ez.squaredNorm() - 1.0) < 1e-5);
    const double ez_x = ez.x();
    const double ez_y = ez.y();
    const double ez_z = ez.z();
    if (std::abs(ez_x) < 0.9) {
        const double inv_len = 1.0 / std::sqrt(ez_y * ez_y + ez_z * ez_z);
        const EiVector3d ex(0.0, ez_z * inv_len, -ez_y * inv_len);
        return {ex, ez.cross(ex)};
    } else {
        const double inv_len = 1.0 / std::sqrt(ez_x * ez_x + ez_z * ez_z);
        const EiVector3d ex(-ez_z * inv_len, 0.0, ez_x * inv_len);
        return {ex, ez.cross(ex)};
    }
}

template<ElementNodeCount element_node_count>
InitialGuess compute_initial_guess_newton_solver(
    const Ray& ray,
    const RayProjectionBasis& basis,
    const std::array<EiVector3d, element_node_count>& nodes)
{
    /*
    Initial guess based on the projected adaptive hull:
        1. Project the curved element into the plane normal to the ray
        2. Approximate its boundary by a adaptive hull
        3. Triangulate adaptive hull with a fan.
        4. Find which fan triangle contains the projected ray
        5. Compute barycentric coordinates in that fan triangle
        6. Apply those same barycentric coordinates to the corresponding points in the reference triangle
        7. Calculate t from projection on ray direction
    */

    static constexpr int NODES_PER_ELEMENT = static_cast<int>(element_node_count);
    static const Eigen::Vector2d* uv_nodes_ptr;
    static const int (*edge_nodes_ptr)[3];
    double (*compute_winding)(const EiVector2d*);
    void (*boundary_limit)(Eigen::Vector2d&);
    int edge_number; // number of edges in an element
    if constexpr (element_node_count == ElementNodeCount::QUAD8) {
        uv_nodes_ptr = uv_nodes_quad8;
        edge_nodes_ptr = edge_nodes_quad;
        compute_winding = compute_winding_quad;
        boundary_limit = boundary_limit_quad;
        edge_number = 4;
    }
    else if constexpr (element_node_count == ElementNodeCount::QUAD9) {
        uv_nodes_ptr = uv_nodes_quad9;
        edge_nodes_ptr = edge_nodes_quad;
        compute_winding = compute_winding_quad;
        boundary_limit = boundary_limit_quad;
        edge_number = 4;
    }
    else if constexpr (element_node_count == ElementNodeCount::TRI6) {
        uv_nodes_ptr = uv_nodes_tri;
        edge_nodes_ptr = edge_nodes_tri;
        compute_winding = compute_winding_tri;
        boundary_limit = boundary_limit_tri;
        edge_number = 3;
    }
    else {
        static_assert(
            element_node_count == ElementNodeCount::QUAD8 ||
            element_node_count == ElementNodeCount::QUAD9 ||
            element_node_count == ElementNodeCount::TRI6,
            "Unsupported ElementNodeCount. Supported values are "
            "QUAD8, QUAD9, and TRI6."
        );
    }

    InitialGuess result;

    // Project nodes onto plane perpendicular to ray
    EiVector2d proj[NODES_PER_ELEMENT];

    for(int i=0;i<NODES_PER_ELEMENT;i++)
    {
        EiVector3d d = nodes[i]-ray.origin;
        proj[i] = EiVector2d(d.dot(basis.ex), d.dot(basis.ey));
    }

    // Determine element orientation
    double winding = compute_winding(proj);
    
    const double diagonal = find_element_diagonal(&nodes[0], element_node_count);
    const double offset = offset_perc * diagonal; // offset_perc*100% of element size

    // Construct adaptive hull (fixed-capacity, max 4 edges * 3 points = 12)
    std::array<EiVector2d, MAX_HULL_POINTS> hull;
    std::array<Eigen::Vector2d, MAX_HULL_POINTS> hull_uv;
    size_t hull_count = 0;

    for(int e=0;e<edge_number;e++)
    {
        int a=edge_nodes_ptr[e][0];
        int m=edge_nodes_ptr[e][1];
        int b=edge_nodes_ptr[e][2];

        EiVector2d A=proj[a];
        EiVector2d M=proj[m];
        EiVector2d B=proj[b];

        Eigen::Vector2d uvA=uv_nodes_ptr[a];
        Eigen::Vector2d uvM=uv_nodes_ptr[m];
        Eigen::Vector2d uvB=uv_nodes_ptr[b];

        double ef=edgeFunction(A,B,M);

        if (winding < 0.0)
            ef = -ef;

        bool use_midpoint = (ef >= 0.0);

        EiVector2d support;
        Eigen::Vector2d support_uv;

        if(use_midpoint) // Concave edge
        {
            // midpoint lies inside
            support=M;
            support_uv=uvM;
        }
        else // Convex edge
        {
            // quadratic Bézier control point
            support = 2.0*M - 0.5*(A+B);

            // Buffer for edge points
            // double buffer = 1.0;
            EiVector2d D = M - 0.5*(A + B);
            double D_norm = D.norm();
            if (D_norm > 1e-12)
            {
                D *= offset / D_norm;   // D now has magnitude = 5% of diagonal
            }
            
            A += D;
            B += D;
            // A = A + buffer*D;
            // B = B + buffer*D;
            // support = M + buffer*D;

            support_uv = uvM;
        }

        hull[hull_count] = A;
        hull_uv[hull_count] = uvA;
        ++hull_count;

        hull[hull_count] = support;
        hull_uv[hull_count] = support_uv;
        ++hull_count;

        hull[hull_count] = B;
        hull_uv[hull_count] = uvB;
        ++hull_count;
    }

    remove_duplicate_hull_points(hull, hull_uv, hull_count, 1e-10 * std::max(diagonal, 1.0));

    // Compute centroid
    EiVector2d center(0.0,0.0);
    for(size_t i = 0; i < hull_count; ++i)
        center += hull[i];
    center /= double(hull_count);

    Eigen::Vector2d center_uv(0.0,0.0);
    for(size_t i = 0; i < hull_count; ++i)
        center_uv += hull_uv[i];
    center_uv /= double(hull_count);

    // Search the fan for intersection with the projected ray
    EiVector2d P(0.0,0.0);

    for(size_t i=0;i<hull_count;i++)
    {
        size_t j=(i+1)%hull_count;

        EiVector3d bc;

        if(!barycentric_test(P, center, hull[i], hull[j], bc))
            continue;

        // Standard barycentric interpolation for linear triangle
        // result.gh =
        //       bc.x()*center_uv
        //     + bc.y()*hull_uv[i]
        //     + bc.z()*hull_uv[j];

        // Damped interpolation toward the center
        // It preserves the direction from center_uv toward the barycentric estimate, but limits the distance to alpha*100%.
        // Alpha decreases, the point moves closer to the centre from the standard barycentric interpolation
        // alpha = 1.0 -> standard barycentric interpolation
        // alpha = 0.5 -> halfway toward center
        // alpha = 0.0 -> always center

        Eigen::Vector2d gh_bary =
             bc.x() * center_uv
           + bc.y() * hull_uv[i]
           + bc.z() * hull_uv[j];
        
        result.gh =
              center_uv
            + alpha * (gh_bary - center_uv);

        boundary_limit(result.gh);

        // t from projection on ray direction

        EiVector3d X =
            evaluate_surface<element_node_count>(result.gh.x(),result.gh.y(), nodes);

        result.t = (X - ray.origin).dot(ray.direction);

        result.valid = true;
        return result;
    }

    return result;
}

bool boundary_check_quad(Eigen::Vector2d gh) 
{
    return std::fabs(gh.x()) <= 1.0 + eps_param_accept &&
           std::fabs(gh.y()) <= 1.0 + eps_param_accept;
}

bool boundary_check_tri(Eigen::Vector2d gh) 
{
    return gh.x() >= 0 - eps_param_accept &&
           gh.y() >= 0 - eps_param_accept &&
           (gh.x() + gh.y()) <= 1 + eps_param_accept;
}

// ================================================================================
//  TRI6, QUAD8, QUAD9 element intersection using Newton solver
// ================================================================================

template<ElementNodeCount element_node_count>
double intersect_newton_solver(const Ray& ray,
    const RayProjectionBasis& basis,
    const std::array<EiVector3d, element_node_count>& nodes,
    EiVector3d& surface_normals_out,
    Eigen::Vector2d& xi_eta_out,
    int* iterations_out) {
    static_assert(
        element_node_count == ElementNodeCount::QUAD8 ||
        element_node_count == ElementNodeCount::QUAD9 ||
        element_node_count == ElementNodeCount::TRI6,
        "Unsupported ElementNodeCount. Supported values are QUAD8, QUAD9, and TRI6."
    );

    const double diagonal = find_element_diagonal(&nodes[0], element_node_count);
    double res_tol_local = eps_res_rel * diagonal;
    if (res_tol_local < eps_res_abs) res_tol_local = eps_res_abs;
    const double res_tol_sq = res_tol_local * res_tol_local;

    // Find initial guess and confirm that it is valid
    InitialGuess guess = compute_initial_guess_newton_solver<element_node_count>(ray, basis, nodes);
    if (!guess.valid) {
        if (iterations_out) *iterations_out = 0;
        return std::numeric_limits<double>::infinity();
    }

    // Search for the intersection if the initial guess is found
    double min_t = std::numeric_limits<double>::infinity();
    bool converged = false;
    Eigen::Vector2d gh = guess.gh;
    double t = guess.t;
    int iter_used = 0;

    for (int iter = 0; iter < iter_max; ++iter) {
        EiVector3d P;
        EiVector3d d_xi;
        EiVector3d d_eta;
        shapefuncs::eval_surface_and_jacobian<element_node_count>(
            gh.x(), gh.y(), nodes, P, d_xi, d_eta
        );

        const EiVector3d residual = ray.origin + t * ray.direction - P;

        if (residual.squaredNorm() < res_tol_sq) {
            iter_used = iter + 1;
            const bool in_bounds = [&]() {
                if constexpr (element_node_count == ElementNodeCount::TRI6) {
                    return boundary_check_tri(gh);
                } else {
                    return boundary_check_quad(gh);
                }
            }();
            if (in_bounds) {
                if (t < min_t && t > eps_t_min &&
                    t >= ray.t_min && t <= ray.t_max) {
                    min_t = t;
                    surface_normals_out = d_xi.cross(d_eta);
                    xi_eta_out = gh;
                    converged = true;
                }
            }
            break;
        }

        const EiVector3d col0 = ray.direction;
        const EiVector3d col1 = -d_xi;
        const EiVector3d col2 = -d_eta;
        const EiVector3d rhs = -residual;

        const EiVector3d c1_x_c2 = col1.cross(col2);
        const double det = col0.dot(c1_x_c2);
        if (std::abs(det) < eps_sub_det) break;

        const double inv_det = 1.0 / det;
        t += rhs.dot(c1_x_c2) * inv_det;
        gh.x() += rhs.dot(col2.cross(col0)) * inv_det;
        gh.y() += rhs.dot(col0.cross(col1)) * inv_det;

        if constexpr (element_node_count == ElementNodeCount::TRI6) {
            boundary_limit_tri(gh);
        } else {
            boundary_limit_quad(gh);
        }

        iter_used = iter + 1;
    }

    if (iterations_out) *iterations_out = iter_used;
    return converged ? min_t : std::numeric_limits<double>::infinity();
}

// ================================================================================
//  QUAD9
// ================================================================================

IntersectionOutput intersect_bvh_quad9(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count,
    const unsigned int element_offset) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);
    const unsigned int active_count = std::min(bvh_node_quad_count, MAX_ELEMENTS_PER_LEAF);

    IntersectionOutput negative_output{
        EiLeafArray3d::Zero(),
        EiLeafMatrix3d::Zero(),
        EiLeafArray1d::Constant(std::numeric_limits<double>::infinity()),
        active_count
    };
    if (active_count == 0) {
        return negative_output;
    }

    EiLeafMatrix3d geometric_normals = EiLeafMatrix3d::Zero();
    EiLeafArray1d t_values = EiLeafArray1d::Constant(std::numeric_limits<double>::infinity());
    EiLeafArray1d xi_values = EiLeafArray1d::Zero();
    EiLeafArray1d eta_values = EiLeafArray1d::Zero();
    EiLeafBoolMask lane_active = EiLeafBoolMask::Constant(false);

    for (unsigned int element_idx = 0; element_idx < active_count; ++element_idx) {
        lane_active(element_idx) = true;
        std::array<EiVector3d, ElementNodeCount::QUAD9> quad9_node_coords;
        get_face_data_vector(element_offset + element_idx, node_coords, ElementNodeCount::QUAD9, &quad9_node_coords[0]);
        EiVector3d n_tmp;
        Eigen::Vector2d xe_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::QUAD9>(ray, basis, quad9_node_coords, n_tmp, xe_tmp, nullptr);

        t_values(element_idx) = t;
        xi_values(element_idx) = xe_tmp.x();
        eta_values(element_idx) = xe_tmp.y();
        if (std::isfinite(t)) {
            for (int k = 0; k < 3; ++k) {
                geometric_normals(element_idx, k) = n_tmp(k);
            }
        }
    }

    EiLeafBoolMask valid_mask = lane_active && (t_values > 0.0) && (t_values >= ray.t_min) && (t_values <= ray.t_max);
    if (!valid_mask.any()) return negative_output;

    for (unsigned int i = 0; i < MAX_ELEMENTS_PER_LEAF; ++i) {
        if (!valid_mask(i)) {
            t_values(i) = std::numeric_limits<double>::infinity();
        }
    }

    EiLeafArray3d quad_coords = EiLeafArray3d::Zero();
    quad_coords.col(0) = xi_values;
    quad_coords.col(1) = eta_values + 1.0;

    return IntersectionOutput{ quad_coords, geometric_normals, t_values, active_count };
}

// ================================================================================
//  QUAD8
// ================================================================================

IntersectionOutput intersect_bvh_quad8(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count,
    const unsigned int element_offset) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);
    const unsigned int active_count = std::min(bvh_node_quad_count, MAX_ELEMENTS_PER_LEAF);

    IntersectionOutput negative_output{
        EiLeafArray3d::Zero(),
        EiLeafMatrix3d::Zero(),
        EiLeafArray1d::Constant(std::numeric_limits<double>::infinity()),
        active_count
    };
    if (active_count == 0) {
        return negative_output;
    }

    EiLeafMatrix3d geometric_normals = EiLeafMatrix3d::Zero();
    EiLeafArray1d t_values = EiLeafArray1d::Constant(std::numeric_limits<double>::infinity());
    EiLeafArray1d xi_values = EiLeafArray1d::Zero();
    EiLeafArray1d eta_values = EiLeafArray1d::Zero();
    EiLeafBoolMask lane_active = EiLeafBoolMask::Constant(false);

    for (unsigned int element_idx = 0; element_idx < active_count; ++element_idx) {
        lane_active(element_idx) = true;
        std::array<EiVector3d, ElementNodeCount::QUAD8> quad8_node_coords;
        get_face_data_vector(element_offset + element_idx, node_coords, ElementNodeCount::QUAD8, &quad8_node_coords[0]);

        EiVector3d n_tmp;
        Eigen::Vector2d xe_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::QUAD8>(ray, basis, quad8_node_coords, n_tmp, xe_tmp, nullptr);

        t_values(element_idx) = t;
        xi_values(element_idx) = xe_tmp.x();
        eta_values(element_idx) = xe_tmp.y();
        if (std::isfinite(t)) {
            for (int k = 0; k < 3; ++k) {
                geometric_normals(element_idx, k) = n_tmp(k);
            }
        }
    }

    EiLeafBoolMask valid_mask = lane_active && (t_values > 0.0) && (t_values >= ray.t_min) && (t_values <= ray.t_max);
    if (!valid_mask.any()) return negative_output;

    for (unsigned int i = 0; i < MAX_ELEMENTS_PER_LEAF; ++i) {
        if (!valid_mask(i)) {
            t_values(i) = std::numeric_limits<double>::infinity();
        }
    }

    EiLeafArray3d quad_coords = EiLeafArray3d::Zero();
    quad_coords.col(0) = xi_values;
    quad_coords.col(1) = eta_values;

    return IntersectionOutput{ quad_coords, geometric_normals, t_values, active_count };
}

// ================================================================================
//  TRI6
// ================================================================================

IntersectionOutput intersect_bvh_tri6(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count,
    const unsigned int element_offset) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);
    const unsigned int active_count = std::min(bvh_node_triangle_count, MAX_ELEMENTS_PER_LEAF);

    IntersectionOutput negative_output{
        EiLeafArray3d::Zero(),
        EiLeafMatrix3d::Zero(),
        EiLeafArray1d::Constant(std::numeric_limits<double>::infinity()),
        active_count
    };
    if (active_count == 0) {
        return negative_output;
    }

    EiLeafMatrix3d geometric_normals = EiLeafMatrix3d::Zero();
    EiLeafArray1d t_values = EiLeafArray1d::Constant(std::numeric_limits<double>::infinity());
    EiLeafArray1d barycentric_u = EiLeafArray1d::Zero();
    EiLeafArray1d barycentric_v = EiLeafArray1d::Zero();
    EiLeafBoolMask lane_active = EiLeafBoolMask::Constant(false);

    for (unsigned int triangle_idx = 0; triangle_idx < active_count; ++triangle_idx) {
        lane_active(triangle_idx) = true;
        std::array<EiVector3d, ElementNodeCount::TRI6> tri6_node_coords;
        get_face_data_vector(element_offset + triangle_idx, node_coords, ElementNodeCount::TRI6, &tri6_node_coords[0]);

        EiVector3d n_tmp;
        Eigen::Vector2d uv_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::TRI6>(ray, basis, tri6_node_coords, n_tmp, uv_tmp, nullptr);

        for (int i = 0; i < 3; ++i) {
            geometric_normals(triangle_idx, i) = n_tmp(i);
        }
        t_values(triangle_idx) = t;
        barycentric_u(triangle_idx) = uv_tmp.x();
        barycentric_v(triangle_idx) = uv_tmp.y();
    }

    EiLeafBoolMask valid_mask = lane_active && (t_values > 0.0);
    if (!valid_mask.any()) {
        return negative_output;
    }

    valid_mask = valid_mask && (t_values >= ray.t_min) && (t_values <= ray.t_max);

    for (unsigned int i = 0; i < MAX_ELEMENTS_PER_LEAF; ++i) {
        if (!valid_mask(i)) {
            t_values(i) = std::numeric_limits<double>::infinity();
        }
    }

    EiLeafArray3d barycentric_coordinates = EiLeafArray3d::Zero();
    barycentric_coordinates.col(0) = barycentric_u;
    barycentric_coordinates.col(1) = barycentric_v;
    barycentric_coordinates.col(2) = 1.0 - barycentric_u - barycentric_v;

    return IntersectionOutput{ barycentric_coordinates, geometric_normals, t_values, active_count };
}

// ================================================================================
//  AABB
// ================================================================================

bool intersect_AABB (const Ray& ray,
    const AABB& AABB,
    const EiVector3d& inverse_direction, // Passed inversed ray direction to avoid re-computing it 
    double& t_near){ // OUTPUT variable that returns ray-distance to the box, used for child traversal (nearer first) to cull boxes that start beyond the closest hit

    // Slab method for ray-AABB intersection
    double t_axis[6]; // t values for each axis, so [0,1] are for x, [2,3] for y, and [4,5] for z

    // Find ray intersections with planes defining the AABB in X, Y, Z
    for (int i = 0; i < 3; ++i) {
        t_axis[2*i] = (AABB.corner_min[i] - ray.origin(i)) * inverse_direction(i);
        t_axis[2*i + 1] = (AABB.corner_max[i] - ray.origin(i)) * inverse_direction(i);
    }
    //Overlap test
    // Find the minimum t for each axis (x, y, z), then find maximum of these for (x,y,z)
    double t_min = std::max(std::max(std::min(t_axis[0], t_axis[1]), std::min(t_axis[2], t_axis[3])), std::min(t_axis[4], t_axis[5]));
    // Find the maximum t for each axis (x, y, z), then find minimum of these for (x,y,z)
    double t_max = std::min(std::min(std::max(t_axis[0], t_axis[1]), std::max(t_axis[2], t_axis[3])), std::max(t_axis[4], t_axis[5]));

    // Entry distance used for near/far child ordering (clamped so an enclosing box sorts first)
    t_near = std::max(t_min, 0.0);

    // Uncomment below for debug - often indicates something went wrong with secondary rays
    /*
    if (std::isnan(t_min) || std::isnan(t_max)) {
    std::cerr << "NaN slab: origin=" << ray.origin.transpose()
              << " dir=" << ray.direction.transpose()
              << " min=" << AABB.corner_min[0] << "," << AABB.corner_min[1] << "," << AABB.corner_min[2]
              << " max=" << AABB.corner_max[0] << "," << AABB.corner_max[1] << "," << AABB.corner_max[2]
              << "\n";
    }
    */
    
    // t_min < t_max - Ray which just touches a corner, edge, or face of the AABB will be considered non-intersecting
    // t_min <= t_max - Rays which touch the box boundary are considered intersecting. A bit of a degenerate case, but decided to include it here, hence more relaxed inequality.
    // t_min < ray.t_max - Clip to ray segment
    return t_min <= t_max && t_max > 0.0 && t_min < ray.t_max; // False => No overlap => Ray does not intersect the AABB.
}

// ================================================================================
//  Ray slab data & fast AABB slab test (Step B2)
// ================================================================================

struct RaySlabData {
    double inv_dir[3];
    double neg_orig_inv_dir[3];
    double t_lo;
    double t_hi;
};

struct TraversalEntry {
    uint32_t node_idx;
    double t_near;
};

static inline double safe_inv_dir(double dir_comp) {
    if (std::abs(dir_comp) < 1e-150) {
        return (dir_comp < 0.0) ? -1e150 : 1e150;
    }
    return 1.0 / dir_comp;
}

static inline RaySlabData init_ray_slab_data(const Ray& ray) {
    RaySlabData slab;
    for (int i = 0; i < 3; ++i) {
        const double inv = safe_inv_dir(ray.direction[i]);
        slab.inv_dir[i] = inv;
        slab.neg_orig_inv_dir[i] = -ray.origin[i] * inv;
    }
    slab.t_lo = std::max(ray.t_min, 0.0);
    slab.t_hi = ray.t_max;
    return slab;
}

static inline bool intersect_AABB_slab(
    const AABB& box,
    const RaySlabData& slab,
    double t_max_limit,
    double& t_near_out) {
    double t_min = slab.t_lo;
    double t_max = std::min(slab.t_hi, t_max_limit);

    for (int i = 0; i < 3; ++i) {
        const double t0 = box.corner_min[i] * slab.inv_dir[i] + slab.neg_orig_inv_dir[i];
        const double t1 = box.corner_max[i] * slab.inv_dir[i] + slab.neg_orig_inv_dir[i];
        t_min = std::max(t_min, std::min(t0, t1));
        t_max = std::min(t_max, std::max(t0, t1));
    }

    t_near_out = t_min;
    return t_min <= t_max;
}

template <ElementNodeCount ElemType>
static inline bool intersect_curved_scalar(
    const Ray& ray,
    const RayProjectionBasis& basis,
    const double* elem_coords,
    double max_t,
    ScalarElemHit& hit_out) {
    static constexpr size_t N = static_cast<size_t>(ElemType);
    std::array<EiVector3d, N> nodes;
    for (size_t ii = 0; ii < N; ++ii) {
        nodes[ii] = EiVector3d(
            elem_coords[ii * 3 + 0],
            elem_coords[ii * 3 + 1],
            elem_coords[ii * 3 + 2]
        );
    }

    EiVector3d n_tmp;
    Eigen::Vector2d xe_tmp;
    const double t = intersect_newton_solver<ElemType>(ray, basis, nodes, n_tmp, xe_tmp, nullptr);
    if (!(t > 0.0 && t >= ray.t_min && t <= ray.t_max && t < max_t)) {
        return false;
    }

    hit_out.t = t;
    hit_out.geometric_normal = n_tmp;
    if constexpr (ElemType == ElementNodeCount::TRI6) {
        hit_out.interp_coords = EiVector3d(xe_tmp.x(), xe_tmp.y(), 1.0 - xe_tmp.x() - xe_tmp.y());
    } else if constexpr (ElemType == ElementNodeCount::QUAD8) {
        hit_out.interp_coords = EiVector3d(xe_tmp.x(), xe_tmp.y(), 0.0);
    } else {
        // Preserve existing C++ QUAD9 parity (bug #2 logged separately in handoff)
        hit_out.interp_coords = EiVector3d(xe_tmp.x(), xe_tmp.y() + 1.0, 0.0);
    }
    return true;
}

struct ClosestHit {
    double t {std::numeric_limits<double>::infinity()};
    EiVector3d interp_coords {0.0, 0.0, 0.0};
    EiVector3d geometric_normal {0.0, 0.0, 0.0};
    const BLAS* mesh_bvh {nullptr};
    size_t elem_idx {0};
};

static inline void finalize_closest_hit(
    const Ray& ray,
    const ClosestHit& closest,
    HitRecord& intersection_record) {
    const BLAS& mesh_bvh = *closest.mesh_bvh;
    intersection_record.t = closest.t;
    intersection_record.elem_interp_coords = closest.interp_coords.array();
    intersection_record.point_intersection = ray_at_t(closest.t, ray);
    intersection_record.normal_surface = closest.geometric_normal;
    intersection_record.ray_material_ptr = mesh_bvh.ray_material_ptr;
    intersection_record.hit_blas_idx = mesh_bvh.blas_idx;
    intersection_record.hit_blas_priority = mesh_bvh.priority;
    intersection_record.refractive_index = mesh_bvh.refractive_index;
    intersection_record.thickness = mesh_bvh.thickness;
    mesh_bvh.overwrite_intersection_function_ptr(
        intersection_record, mesh_bvh, mesh_bvh.texture, closest.elem_idx
    );
}

template <ElementNodeCount ElemType>
static void intersect_BLAS_elem(
    const Ray& ray,
    const RaySlabData& slab,
    const BLAS& mesh_bvh,
    ClosestHit& closest) {
    if (mesh_bvh.root_idx < 0 || mesh_bvh.tree_nodes.empty()) {
        return;
    }
    const BLAS_Node* nodes = mesh_bvh.tree_nodes.data();
    uint32_t node_idx = static_cast<uint32_t>(mesh_bvh.root_idx);
    double root_t_near = 0.0;
    if (!intersect_AABB_slab(nodes[node_idx].bounding_box, slab, closest.t, root_t_near)) {
        return;
    }

    static constexpr bool IS_CURVED =
        (ElemType == ElementNodeCount::TRI6 ||
         ElemType == ElementNodeCount::QUAD8 ||
         ElemType == ElementNodeCount::QUAD9);
    static constexpr size_t COORDS_PER_ELEM = static_cast<size_t>(ElemType) * NODE_COORDINATES;

    RayProjectionBasis basis;
    if constexpr (IS_CURVED) {
        basis = build_ray_projection_basis(ray);
    }

    const double* coords_base = mesh_bvh.leaf_coords.data();

    TraversalEntry stack[128];
    int sp = 0;

    while (true) {
        const BLAS_Node& Node = nodes[node_idx];

        if (Node.is_leaf()) {
            const size_t leaf_base = static_cast<size_t>(Node.first_child_or_elem);
            for (uint32_t ll = 0; ll < Node.element_count; ++ll) {
                const size_t elem_idx = leaf_base + static_cast<size_t>(ll);
                const double* elem_ptr = coords_base + elem_idx * COORDS_PER_ELEM;
                ScalarElemHit hit;
                bool is_hit = false;
                if constexpr (ElemType == ElementNodeCount::TRI3) {
                    is_hit = intersect_tri3_scalar(ray, elem_ptr, closest.t, hit);
                } else if constexpr (ElemType == ElementNodeCount::QUAD4) {
                    is_hit = intersect_quad4_scalar(ray, elem_ptr, closest.t, hit);
                } else {
                    is_hit = intersect_curved_scalar<ElemType>(ray, basis, elem_ptr, closest.t, hit);
                }

                if (is_hit) {
                    closest.t = hit.t;
                    closest.interp_coords = hit.interp_coords;
                    closest.geometric_normal = hit.geometric_normal;
                    closest.mesh_bvh = &mesh_bvh;
                    closest.elem_idx = elem_idx;
                }
            }
        } else {
            const uint32_t left = Node.first_child_or_elem;
            const uint32_t right = left + 1;
            double t_left = 0.0;
            double t_right = 0.0;
            const bool hit_left = intersect_AABB_slab(nodes[left].bounding_box, slab, closest.t, t_left);
            const bool hit_right = intersect_AABB_slab(nodes[right].bounding_box, slab, closest.t, t_right);

            if (hit_left && hit_right) {
                if (t_left <= t_right) {
                    if (sp < 128) {
                        stack[sp++] = {right, t_right};
                    }
                    node_idx = left;
                    continue;
                } else {
                    if (sp < 128) {
                        stack[sp++] = {left, t_left};
                    }
                    node_idx = right;
                    continue;
                }
            } else if (hit_left) {
                node_idx = left;
                continue;
            } else if (hit_right) {
                node_idx = right;
                continue;
            }
        }

        bool found_next = false;
        while (sp > 0) {
            const TraversalEntry entry = stack[--sp];
            if (entry.t_near <= closest.t) {
                node_idx = entry.node_idx;
                found_next = true;
                break;
            }
        }
        if (!found_next) {
            return;
        }
    }
}

static void intersect_BLAS_slab(
    const Ray& ray,
    const RaySlabData& slab,
    const BLAS& mesh_bvh,
    ClosestHit& closest) {
    switch (mesh_bvh.nodes_per_element) {
        case ElementNodeCount::TRI3:
            intersect_BLAS_elem<ElementNodeCount::TRI3>(ray, slab, mesh_bvh, closest);
            break;
        case ElementNodeCount::QUAD4:
            intersect_BLAS_elem<ElementNodeCount::QUAD4>(ray, slab, mesh_bvh, closest);
            break;
        case ElementNodeCount::TRI6:
            intersect_BLAS_elem<ElementNodeCount::TRI6>(ray, slab, mesh_bvh, closest);
            break;
        case ElementNodeCount::QUAD8:
            intersect_BLAS_elem<ElementNodeCount::QUAD8>(ray, slab, mesh_bvh, closest);
            break;
        case ElementNodeCount::QUAD9:
            intersect_BLAS_elem<ElementNodeCount::QUAD9>(ray, slab, mesh_bvh, closest);
            break;
    }
}

void intersect_BLAS(const Ray& ray,
    const BLAS& mesh_bvh,
    HitRecord& intersection_record,
    const EiVector3d& /*inverse_direction*/) {
    const RaySlabData slab = init_ray_slab_data(ray);
    ClosestHit closest;
    closest.t = intersection_record.t;
    intersect_BLAS_slab(ray, slab, mesh_bvh, closest);
    if (closest.mesh_bvh != nullptr) {
        finalize_closest_hit(ray, closest, intersection_record);
    }
}

// ================================================================================
// TLAS
// ================================================================================

bool intersect_TLAS(const Ray& ray,
    const TLAS& scene_TLAS,
    HitRecord& out_intersection_record){
    if (scene_TLAS.tlas_nodes.empty()) {
        return false;
    }
    const RaySlabData slab = init_ray_slab_data(ray);
    const TLAS_Node* nodes = scene_TLAS.tlas_nodes.data();
    ClosestHit closest;
    closest.t = out_intersection_record.t;

    uint32_t node_idx = 0;
    double root_t_near = 0.0;
    if (!intersect_AABB_slab(nodes[0].bounding_box, slab, closest.t, root_t_near)) {
        return false;
    }

    TraversalEntry stack[128];
    int sp = 0;

    while (true) {
        const TLAS_Node& Node = nodes[node_idx];

        if (Node.left_child_idx == -1) {
            const int node_max_index = Node.min_blas_idx + Node.blas_count;
            for (int i = Node.min_blas_idx; i < node_max_index; ++i) {
                intersect_BLAS_slab(ray, slab, scene_TLAS.blases[i], closest);
            }
        } else {
            const uint32_t left = static_cast<uint32_t>(Node.left_child_idx);
            const uint32_t right = left + 1;
            double t_left = 0.0;
            double t_right = 0.0;
            const bool hit_left = intersect_AABB_slab(nodes[left].bounding_box, slab, closest.t, t_left);
            const bool hit_right = intersect_AABB_slab(nodes[right].bounding_box, slab, closest.t, t_right);

            if (hit_left && hit_right) {
                if (t_left <= t_right) {
                    if (sp < 128) {
                        stack[sp++] = {right, t_right};
                    }
                    node_idx = left;
                    continue;
                } else {
                    if (sp < 128) {
                        stack[sp++] = {left, t_left};
                    }
                    node_idx = right;
                    continue;
                }
            } else if (hit_left) {
                node_idx = left;
                continue;
            } else if (hit_right) {
                node_idx = right;
                continue;
            }
        }

        bool found_next = false;
        while (sp > 0) {
            const TraversalEntry entry = stack[--sp];
            if (entry.t_near <= closest.t) {
                node_idx = entry.node_idx;
                found_next = true;
                break;
            }
        }
        if (!found_next) {
            break;
        }
    }

    if (closest.mesh_bvh != nullptr) {
        finalize_closest_hit(ray, closest, out_intersection_record);
        return true;
    }
    return out_intersection_record.t != std::numeric_limits<double>::infinity();
}
        
           