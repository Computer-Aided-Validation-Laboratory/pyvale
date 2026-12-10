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
// TRI3 intersection
// ================================================================================

IntersectionOutput intersect_bvh_tri3(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count) {

    // Go through all the triangles and find an intersection of each triangle with a ray
    static constexpr int NODES_PER_ELEMENT = static_cast<int>(ElementNodeCount::TRI3); // Number of nodes per triangle/quad. Used for some of flat indexing.
    static constexpr double EPSILON = 1e-12;
    // Ray data broadcasted to use in vectorised operations on matrices
    // This is faster than doing it in a loop
    EiVectorD3d ray_directions = ray.direction.replicate(bvh_node_triangle_count, 1);
    EiArrayD3d ray_origins = ray.origin.replicate(bvh_node_triangle_count, 1).array();

    // Define default negative output if there is no intersection
    IntersectionOutput negative_output{
        Eigen::ArrayXXd(bvh_node_triangle_count, NODE_COORDINATES),
        EiVectorD3d::Zero(bvh_node_triangle_count, NODE_COORDINATES),
        Eigen::Vector<double, Eigen::Dynamic>::Constant(bvh_node_triangle_count, 1, std::numeric_limits<double>::infinity())
    };

    // Calculations - edges and normals
    EiMatrixDd edge0(bvh_node_triangle_count, NODE_COORDINATES), nEdge2(bvh_node_triangle_count, NODE_COORDINATES); // shape (faces, 3) each
    EiArrayDd  nodes0(bvh_node_triangle_count, NODE_COORDINATES);
    // Go over all TRI3s in the node to find corner and edge coordinates
    // Node coords are stored as [xyz, xyz, xyz...]
    for (int triangle_idx = 0; triangle_idx < bvh_node_triangle_count; triangle_idx++) {
        int base_stride = triangle_idx * NODES_PER_ELEMENT * NODE_COORDINATES;
        // Go over x, y, z coordinates
        for (int j = 0; j < NODE_COORDINATES; j++) {
            // Access n-th node via base_stride + n, where n e [0, 2] for TRI3
            // Then use access x, y, z coordinates in flattened array
            // E.g., [base_stride + 1 * NODE_COORDINATES + 2] would be node_1, coordinate z
            nodes0(triangle_idx, j) = node_coords[base_stride + 0 * NODE_COORDINATES + j];
            edge0(triangle_idx, j) = node_coords[base_stride + 1 * NODE_COORDINATES + j] - node_coords[base_stride + 0 * NODE_COORDINATES + j];
            nEdge2(triangle_idx, j) = node_coords[base_stride + 2 * NODE_COORDINATES + j] - node_coords[base_stride + 0 * NODE_COORDINATES + j];
        }
    }

    EiVectorD3d geometric_normals = cross_rowwise(edge0, nEdge2); // not normalised! Shape (faces, 3)

    // Step 1: Quantities for the Moller Trumbore method
    EiArrayD3d p_vec = cross_rowwise(ray_directions, nEdge2); // Assigns a vector to an array variable, but Eigen automatically converts so long as the underlying sizes are correct at initialization. Shape (faces, 3)
    EiArrayD1d discriminants = dot_rowwise(edge0, p_vec);  // Row-wise dot product; shape (faces, 1)

    // Step 2: Culling.
    //Discriminant negative -> triangle is back-facing. If discriminant is close to 0, ray and triangle are parallel and ray misses the triangle.
    EiBoolMask valid_mask = discriminants.abs() > EPSILON;
    // PREVIOUS VERSION 
    /*
    EiBoolMask valid_mask = (discriminants > EPSILON) && (discriminants > 0); // old
    if (!valid_mask.any()) {
        //std::cout << "Condition 1 triggered" << std::endl;
        return negative_output; // No intersection - return infinity
    }
*/
    // Step 3: Test if ray is in front of the triangle
    EiArrayD1d inverse_discriminants = discriminants.inverse(); // Element-wise inverse. shape (faces, 1)
    EiArrayD3d t_vec = ray_origins - nodes0; // shape (faces, 3)
    EiArrayD1d barycentric_u = dot_rowwise(t_vec, p_vec) * inverse_discriminants; // shape (faces, 1)
    valid_mask = valid_mask && (barycentric_u >= 0) && (barycentric_u <= 1);
    if (!valid_mask.any()) {
        //std::cout << "Condition 2 triggered" << std::endl;
        return negative_output; // No intersection - return infinity
    }

    EiArrayD3d q_vec = cross_rowwise(t_vec.matrix(), edge0); // shape (faces, 3)
    EiArrayD1d barycentric_v = dot_rowwise(ray_directions, q_vec) * inverse_discriminants; // shape (faces, 1)
    // Check barycentric_v and sum
    valid_mask = valid_mask && (barycentric_v >= 0) && ((barycentric_u + barycentric_v) <= 1);
    // t values
    EiArrayD1d t_values = dot_rowwise(nEdge2, q_vec) * inverse_discriminants; // shape (faces, 1)
    valid_mask = valid_mask && (t_values >= ray.t_min) && (t_values <= ray.t_max);

    // Iterate through all t_values and set them to infinity if they don't satisfy the conditions imposed by the mask
    for (int i = 0; i < t_values.rows(); ++i) {
        for (int j = 0; j < t_values.cols(); ++j) {
            if (!valid_mask(i, j)) {
                t_values(i, j) = std::numeric_limits<double>::infinity();
            }
        }
    }
    // Create an array for barycentric coordinates so we can do things element-wise with those
    Eigen::ArrayXXd barycentric_coordinates(bvh_node_triangle_count, NODE_COORDINATES);
    EiArrayD1d barycentric_w = 1.0 - barycentric_u - barycentric_v; // barycentric_w
    barycentric_coordinates.col(0) = barycentric_w;
    barycentric_coordinates.col(1) = barycentric_u;
    barycentric_coordinates.col(2) = barycentric_v;
    //EiVectorD3d shading_normals = ;
    /* Original order (u, v, w), but not representative of our and the texture does not render correctly 
    barycentric_coordinates.col(0) = barycentric_u;
    barycentric_coordinates.col(1) = barycentric_v;
    barycentric_coordinates.col(2) = barycentric_w;
    */
    return IntersectionOutput{ barycentric_coordinates, geometric_normals, t_values };
}

// ================================================================================
 //  QUAD4 intersection
// ================================================================================

IntersectionOutput intersect_bvh_quad4(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count){
    // Go through all the quads and find an intersection of each quad with a ray
    // Method based on NVIDIA 2019, E. Haines, T. Akenine-Möller (eds.), Ray Tracing Gems, https://doi.org/10.1007/978-1-4842-4427-2_8 that should work for non-planar quads
    // More specifically: Chapter 8, "Cool Patches: A Geometric Approach to Ray/Bilinear Patch Intersections" by A. Reshetov

    static constexpr int COORDS_PER_ELEMENT = static_cast<int>(ElementNodeCount::QUAD4) * NODE_COORDINATES;
    // TO DO:
    // Either scale these based on average element length (available in Python; but has to be individual per mesh (in case we have big and small quad in the scene);or
    // Stop users from making their quads too small and keep a single value
    // QUAD4 seem to be very sensitive to this epsilon and it's hard to find a common ground. Particularly sensitive for refractive materials if using Schlick (Fresnel seems more forgiving?))
    //static constexpr double EPSILON = 1e-8; // Usually fixes bigger quads
    static constexpr double EPSILON = 1e-11; // This is better for smaller meshes, where average element length is 1e-4 or smaller
    
    // 1. COORDINATES AND EDGES
    // Ray data broadcasted to use in vectorised operations on matrices
    // This is faster than doing it in a loop
    EiVectorD3d ray_directions = ray.direction.replicate(bvh_node_quad_count, 1);
    EiArrayD3d ray_origins = ray.origin.replicate(bvh_node_quad_count, 1).array();

    // Define default negative output if there is no intersection
    IntersectionOutput negative_output{
        Eigen::ArrayXXd(bvh_node_quad_count, NODE_COORDINATES), // elem_interp_coords
        EiVectorD3d::Zero(bvh_node_quad_count, NODE_COORDINATES), //  geometric_normals
        Eigen::Vector<double, Eigen::Dynamic>::Constant(bvh_node_quad_count, 1, std::numeric_limits<double>::infinity()) // t_values
    };

    // 4 corner coordinates, where bl - bottom left, br - bottom right, tr - top right, tl - top left. 
    EiArrayD3d corners_bl(bvh_node_quad_count, NODE_COORDINATES), corners_br(bvh_node_quad_count, NODE_COORDINATES), corners_tr(bvh_node_quad_count, NODE_COORDINATES), corners_tl(bvh_node_quad_count, NODE_COORDINATES); // shape (faces, 3) each
    EiArrayD3d edges_bottom(bvh_node_quad_count, NODE_COORDINATES), edges_top(bvh_node_quad_count, NODE_COORDINATES), edges_right(bvh_node_quad_count, NODE_COORDINATES), edges_left(bvh_node_quad_count, NODE_COORDINATES); // shape (faces, 3) each

    // Go over all quads in the node to find corner and edge coordinates
    // Node coords are stored as [xyz, xyz, xyz...]
    for (int quad_idx = 0; quad_idx < bvh_node_quad_count; quad_idx++) {
        int base_stride = quad_idx * COORDS_PER_ELEMENT;
        // Go over x, y, z coordinates
        for (int j = 0; j < NODE_COORDINATES; j++) {
            // Access n-th node via base_stride + n, where n e [0, 3] for QUAD4
            // Then use access x, y, z coordinates in flattened array
            // E.g., [base_stride + 1 * NODE_COORDINATES + 2] would be node_1, coordinate z
            corners_bl(quad_idx, j) = node_coords[base_stride + 0 * NODE_COORDINATES + j]; // Bottom left corner coordinates; q00 in paper
            corners_br(quad_idx, j) = node_coords[base_stride + 1 * NODE_COORDINATES + j]; // Bottom right corner coordinates; q10 in paper
            corners_tr(quad_idx, j) = node_coords[base_stride + 2 * NODE_COORDINATES + j]; // Top right corner coordinates; q11 in paper
            corners_tl(quad_idx, j) = node_coords[base_stride + 3 * NODE_COORDINATES + j]; // Top left corner coordinates; q01 in paper
            edges_left(quad_idx, j) = corners_tl(quad_idx, j) - corners_bl(quad_idx, j); // Left edge; e00 in paper
            edges_right(quad_idx, j) = corners_tr(quad_idx, j) -corners_br(quad_idx, j); // Right edge; e11 in paper
            edges_bottom(quad_idx, j) = corners_br(quad_idx,j) - corners_bl(quad_idx, j); // Bottom edge; e10 in paper
            edges_top(quad_idx, j) = corners_tr(quad_idx, j) - corners_tl(quad_idx, j); // Top edge
        }
    }

    EiArrayD3d normals = cross_rowwise(corners_br-corners_bl, corners_tl-corners_tr).array(); // not normalised! Shape (faces,3); original code
    // Translate only the coordinates that need ray-origin subtraction
    corners_bl -= ray_origins;
    corners_br -= ray_origins;

    // 2. SOLVING THE INTERSECTION

    // 1. Solve quadratic a + b*u + c*u^2
    EiArrayD1d a = dot_rowwise(cross_rowwise(corners_bl, ray_directions), edges_left); // Row-wise dot product; shape (faces, 1)
    EiArrayD1d c = dot_rowwise(normals, ray_directions); //
    EiArrayD1d b = dot_rowwise(cross_rowwise(corners_br, ray_directions), edges_right);
    b = b - (a + c); 
    EiArrayD1d discriminants = b.square() - 4*a*c; // Shape (faces, 1)
    // Discriminant negative -> triangle is back-facing. If discriminant is close to 0, ray and triangle are parallel and ray misses the triangle.
    //EiBoolMask valid_mask = (discriminants > EPSILON) && (discriminants > 0); // Shape (faces, 1)
    EiBoolMask valid_mask = (discriminants > EPSILON); // Shape (faces, 1)
    if (!valid_mask.any()) {
        //std::cout << "Condition 1 triggered" << std::endl;
        return negative_output; // No intersection - return infinity
    }
    discriminants = discriminants.sqrt(); // Pre-compute square root of discriminant
    // Two roots (u_1, u_2)
    EiArrayD1d u1(bvh_node_quad_count, 1), u2(bvh_node_quad_count, 1);

    // We can have c == 0 or c!=0 so create two masks for these cases to handle the vectorised version properly
    // c == 0 => Trapezoid, only one root
    EiBoolMask c_zero_mask = c.abs() < EPSILON; // Shape (faces, 1)
    // c != 0 => Stanford model
    EiBoolMask c_nonzero_mask = !c_zero_mask; // Shape (faces, 1)

    // Additionally check b values to avoid division by 0
    EiBoolMask b_zero_mask = b.abs() < EPSILON;
    EiArrayD1d safe_b = (!b_zero_mask).select(b, 1.0);

    // 2. Compute roots
    // 2.1. Trapezoid branch
    //u1 = c_zero_mask.select(-a/b, u1); // Equivalent of if (c == 0) { u_1 = -a/b; } else { u_1 = u1; } (where u1 is undefined here, but will be found for the other branch)
    // Safer version with avoiding division by b ~ 0. Set to -1 otherwise as solution not found
    EiArrayD1d trapezoid_u1 = (!b_zero_mask).select(-a / safe_b, -1.0);
    u1 = c_zero_mask.select(trapezoid_u1, u1); // 
    u2 = c_zero_mask.select(-1.0, u2);

    // 2.2. Stanford branch
    //std::cout << "Stanford branch" << std::endl;
    // We cannot use copysign for Eigen arrays, so use Eigen's boolean selections instead
    // If b>=0, we want to add the discriminant, else we subtract it
    
    // Copysign will not work on an Eigen array, so create a mask based on the sign of b, which updates the sign of the discriminant
    EiArrayD1d copysign_disc_b = (b >= 0.0).select(discriminants, -discriminants); // Shape (faces, 1)
    EiArrayD1d tmp_root = (-b - copysign_disc_b) / 2.0; // Shape (faces, 1). Part of the quadratic root (-b +/- sqrt(discriminant))/ 2 with missing "a" in the denominator
    EiBoolMask tmp_zero_mask = tmp_root.abs() < EPSILON; // Shape (faces, 1). Check that tmp != 0
    u1 = (c_nonzero_mask).select(tmp_root/c, u1); // Numerically stable root
    // tmp_root ~ 0 branch to avoid division by 0
    u2 = (c_nonzero_mask && tmp_zero_mask).select(-1.0, u2);
    // tmp_root != 0 branch - use Viete's formula for u1*u2
    u2 = (c_nonzero_mask && !tmp_zero_mask).select(a/tmp_root, u2);

    // 3. Evaluate and check whether the solution lies inside the patch (quad)
    // Initialize output values with default negatives. (u,v) are the solutions; we are looking for (u,v) for the smallest t > 0 
    EiArrayD1d t_values = EiArrayD1d::Constant(bvh_node_quad_count, 1, std::numeric_limits<double>::infinity()); // Array, not a vector for now as this enables element-wise access in Eigen
    EiArrayD1d u_values = EiArrayD1d::Constant(bvh_node_quad_count, 1, -1.0);
    EiArrayD1d v_values = EiArrayD1d::Constant(bvh_node_quad_count, 1, -1.0);

    // 3.1. Evaluate case 0.0 <= u1 <= 1.0
    //EiBoolMask u1_valid = valid_mask && (0.0 <= u1) && (u1 <= 1.0);
    //EiBoolMask u1_valid = valid_mask && (EPSILON <= u1) && (u1 <= 1.0);
    EiBoolMask u1_valid = valid_mask && (0.0 <= u1) && (u1 <= 1.0);
    EiArrayD3d pa1 = lerp_vectorised(corners_bl, corners_br, u1);
    EiArrayD3d pb1 = lerp_vectorised(edges_left, edges_right, u1);
    EiVectorD3d n1 = cross_rowwise(ray_directions, pb1.matrix());
    EiArrayD1d det1 = n1.array().square().rowwise().sum();
    EiBoolMask det1_valid = det1 > EPSILON; // Non-zero discriminant
    EiVectorD3d n1_cross = cross_rowwise(n1, pa1);
    //EiArrayD1d t1 = dot_rowwise(n1_cross, pb1); 
    EiArrayD1d t1 = dot_rowwise(n1_cross, pb1) / det1; 
    EiArrayD1d nodes_1 = dot_rowwise(n1_cross, ray_directions);
    // Create a hit mask if we are in the u1 branch, discriminant is valid, and t1 > 0 and 0.0 <= nodes_1 <= det1
    //EiBoolMask hit_mask1 = u1_valid && det1_valid && (t1 > 0.0) && (nodes_1 >= 0.0) && (det1 >= nodes_1);
    //EiBoolMask hit_mask1 = u1_valid && det1_valid && (t1 > EPSILON) && (nodes_1 >= EPSILON) && (det1 >= nodes_1);
    EiBoolMask hit_mask1 = u1_valid && det1_valid && (t1 > EPSILON) && (nodes_1 >= 0.0) && (det1 >= nodes_1);


    // Update values where we have a hit
    t_values = hit_mask1.select(t1, t_values);
    u_values = hit_mask1.select(u1, u_values);
    v_values = hit_mask1.select(nodes_1/det1, v_values);

    // 3.2. Evaluate case 0.0 <= u2 <= 1.0 - Slightly different since u1 might be good and we need 0 < t2 < t1
    EiBoolMask u2_valid = valid_mask && (0.0 <= u2) && (u2 <= 1.0);
    EiArrayD3d pa2 = lerp_vectorised(corners_bl, corners_br, u2);
    EiArrayD3d pb2 = lerp_vectorised(edges_left, edges_right, u2);
    EiVectorD3d n2 = cross_rowwise(ray_directions, pb2.matrix());
    EiArrayD1d det2 = n2.array().square().rowwise().sum();
    EiBoolMask det2_valid = det2 > EPSILON; // Non-zero discriminant
    EiVectorD3d n2_cross = cross_rowwise(n2, pa2);
    EiArrayD1d t2 = dot_rowwise(n2_cross, pb2) / det2; //
    EiArrayD1d nodes_2 = dot_rowwise(n2_cross, ray_directions);
    // Hit mask for u2 branch, discriminant is valid, 0 < t2 < t and 0 <= nodes_2 <= det2
    //EiBoolMask hit_mask2 = u2_valid && det2_valid && (t2 > 0.0) && (t_values > t2) && (det2 >= nodes_2) && (nodes_2 >= 0);
    EiBoolMask hit_mask2 = u2_valid && det2_valid && (t2 > EPSILON) && (t_values > t2) && (det2 >= nodes_2) && (nodes_2 >= 0);

    // Update values where we have a hit
    t_values = hit_mask2.select(t2, t_values);
    u_values = hit_mask2.select(u2, u_values);
    v_values = hit_mask2.select(nodes_2/det2, v_values);

    // Apply ray segment bounds
    EiBoolMask in_range = (t_values >= ray.t_min) && (t_values <= ray.t_max);
    for (int i = 0; i < t_values.rows(); ++i){
        if (!in_range(i, 0)){
            t_values(i, 0) = std::numeric_limits<double>::infinity();
        } 
    }

    // 4. Interpolate final results, find geometric normals and texture coordinates
    //std::cout << "Final results" << std::endl;
    EiArrayD3d du = lerp_vectorised(edges_left, edges_top, v_values);
    EiArrayD3d dv = lerp_vectorised(edges_left, edges_right, u_values);
    EiVectorD3d geometric_normals = cross_rowwise(du, dv);

    // Assign the final outputs and return
    // Create an array for barycentric coordinates so we can do things element-wise with those
    // Convert the bilinear solver coordinates to the quadrilateral parent domain.
    Eigen::ArrayXXd quad_coordinates = Eigen::ArrayXXd::Zero(bvh_node_quad_count, NODE_COORDINATES);
    quad_coordinates.col(0) = 2.0 * u_values - 1.0;
    quad_coordinates.col(1) = 2.0 * v_values - 1.0;
    return IntersectionOutput{ quad_coordinates, geometric_normals, t_values };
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

static void remove_duplicate_hull_points(
    std::vector<EiVector2d>& hull,
    std::vector<Eigen::Vector2d>& hull_uv,
    double tol)
{
    if (hull.size() < 2)
        return;

    const double tol2 = tol * tol;

    std::vector<EiVector2d> new_hull;
    std::vector<Eigen::Vector2d> new_hull_uv;

    new_hull.reserve(hull.size());
    new_hull_uv.reserve(hull_uv.size());

    new_hull.push_back(hull[0]);
    new_hull_uv.push_back(hull_uv[0]);

    // Remove consecutive duplicates
    for (size_t i = 1; i < hull.size(); ++i)
    {
        if ((hull[i] - new_hull.back()).squaredNorm() > tol2)
        {
            new_hull.push_back(hull[i]);
            new_hull_uv.push_back(hull_uv[i]);
        }
    }

    if (new_hull.size() > 1 &&
        (new_hull.front() - new_hull.back()).squaredNorm() <= tol2)
    {
        new_hull.pop_back();
        new_hull_uv.pop_back();
    }

    hull.swap(new_hull);
    hull_uv.swap(new_hull_uv);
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
    const EiVector3d ez = ray.direction.normalized();
    const EiVector3d axis = std::abs(ez.x()) < 0.9
        ? EiVector3d(1.0, 0.0, 0.0)
        : EiVector3d(0.0, 1.0, 0.0);
    const EiVector3d ex = ez.cross(axis).normalized();
    return {ex, ez.cross(ex)};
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

    // Construct adaptive hull
    std::vector<EiVector2d> hull;
    std::vector<Eigen::Vector2d> hull_uv;

    hull.reserve(edge_number*3);
    hull_uv.reserve(edge_number*3);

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

        hull.push_back(A);
        hull_uv.push_back(uvA);

        hull.push_back(support);
        hull_uv.push_back(support_uv);

        hull.push_back(B);
        hull_uv.push_back(uvB);
    }

    remove_duplicate_hull_points(hull, hull_uv, 1e-10 * std::max(diagonal, 1.0));

    // Compute centroid
    EiVector2d center(0.0,0.0);
    for(auto const& p : hull)
        center += p;
    center /= double(hull.size());

    Eigen::Vector2d center_uv(0.0,0.0);
    for(auto const& uv : hull_uv)
        center_uv += uv;
    center_uv /= double(hull_uv.size());

    // Search the fan for intersection with the projected ray
    EiVector2d P(0.0,0.0);

    for(size_t i=0;i<hull.size();i++)
    {
        size_t j=(i+1)%hull.size();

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

    Eigen::Matrix<double, 3, 2> (*get_face_Jacobian_ptr)(double, double, 
            const std::array<EiVector3d, element_node_count>&);
    bool (*boundary_check)(Eigen::Vector2d);
    void (*boundary_limit_ptr)(Eigen::Vector2d&);
    if constexpr (element_node_count == ElementNodeCount::QUAD8) {
        get_face_Jacobian_ptr = shapefuncs::get_face_Jacobian_quad8;
        boundary_check = boundary_check_quad;
        boundary_limit_ptr = boundary_limit_quad;
    }
    else if constexpr (element_node_count == ElementNodeCount::QUAD9) {
        get_face_Jacobian_ptr = shapefuncs::get_face_Jacobian_quad9;
        boundary_check = boundary_check_quad;
        boundary_limit_ptr = boundary_limit_quad;
    }
    else if constexpr (element_node_count == ElementNodeCount::TRI6) {
        get_face_Jacobian_ptr = shapefuncs::get_face_Jacobian_tri6;
        boundary_check = boundary_check_tri;
        boundary_limit_ptr = boundary_limit_tri;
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
    
    const double diagonal = find_element_diagonal(&nodes[0], element_node_count);
    double res_tol_local = eps_res_rel * diagonal;
    if (res_tol_local < eps_res_abs) res_tol_local = eps_res_abs;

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

    // Uncomment this and comment out Newton solver if just initial guesses are required
    // converged = true;
    // min_t = t;
    // Eigen::Matrix<double, 3, 2> J = get_face_Jacobian_ptr(gh.x(), gh.y(), nodes);
    // EiVector3d normal =
    //     (J.col(0).cross(J.col(1))).transpose();
    // surface_normals_out = normal;
    // xi_eta_out = gh;
    
    for (int iter = 0; iter < iter_max; ++iter) {

        EiVector3d P =
            evaluate_surface<element_node_count>(gh.x(),gh.y(), nodes);

        Eigen::Matrix<double, 3, 2> J = get_face_Jacobian_ptr(gh.x(), gh.y(), nodes);

        EiVector3d residual = ray.origin + t * ray.direction - P;

        if (residual.norm() < res_tol_local) {
            iter_used = iter + 1;
            if (boundary_check(gh))
                {
                    if (t < min_t && t > eps_t_min && 
                        t >= ray.t_min && t <= ray.t_max) {
                        min_t = t;
    
                        EiVector3d normal =
                            (J.col(0).cross(J.col(1))).transpose();
    
                        surface_normals_out = normal;
                        xi_eta_out = gh;
                        converged = true;
                    }
                }
            break;
        }

        Eigen::Matrix3d M;
        M.col(0) = ray.direction.transpose();
        M.col(1) = -J.col(0);
        M.col(2) = -J.col(1);

        if (std::abs(M.determinant()) < eps_sub_det) break;

        Eigen::Vector3d delta = M.inverse() * (-residual.transpose());

        t += delta.x();
        gh.x() += delta.y();
        gh.y() += delta.z();

        boundary_limit_ptr(gh);

        iter_used = iter + 1;

        // if (gh.x() < -0.5 || gh.y() < -0.5 || (gh.x() + gh.y()) > 1.5)
        //     break;
    }

    if (iterations_out) *iterations_out = iter_used;
    return converged ? min_t : std::numeric_limits<double>::infinity();
}

// ================================================================================
//  QUAD9
// ================================================================================

IntersectionOutput intersect_bvh_quad9(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);

    // Default "no intersection" output
    IntersectionOutput negative_output{
        Eigen::ArrayXXd(bvh_node_quad_count, NODE_COORDINATES),
        EiVectorD3d::Zero(bvh_node_quad_count, NODE_COORDINATES),
        Eigen::Vector<double, Eigen::Dynamic>::Constant(
            bvh_node_quad_count, 1, std::numeric_limits<double>::infinity())
    };

    EiVectorD3d geometric_normals = EiVectorD3d::Zero(bvh_node_quad_count, 3);
    Eigen::ArrayXXd t_values(bvh_node_quad_count, 1);
    Eigen::ArrayXXd xi_values(bvh_node_quad_count, 1);
    Eigen::ArrayXXd eta_values(bvh_node_quad_count, 1);

    for (unsigned int element_idx = 0; element_idx < bvh_node_quad_count; ++element_idx) {
        std::array<EiVector3d, ElementNodeCount::QUAD9> quad9_node_coords; // Single QUAD9 as an array of its constituent nodal coordinates in the EiVector3d format for Jacobian calculations
        get_face_data_vector(element_idx, node_coords, ElementNodeCount::QUAD9, &quad9_node_coords[0]);
        EiVector3d n_tmp;
        Eigen::Vector2d xe_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::QUAD9>(ray, basis, quad9_node_coords, n_tmp, xe_tmp, nullptr);

        t_values  (element_idx, 0) = t;
        xi_values (element_idx, 0) = xe_tmp.x();
        eta_values(element_idx, 0) = xe_tmp.y();
        if (std::isfinite(t)) {
            for (int k = 0; k < 3; ++k){
                geometric_normals(element_idx, k) = n_tmp(k);
            }
        }
    }

    // Mask out anything outside the ray segment
    Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic> valid_mask =
        (t_values > 0.0) && (t_values >= ray.t_min) && (t_values <= ray.t_max);
    if (!valid_mask.any()) return negative_output;

    for (Eigen::Index i = 0; i < t_values.rows(); ++i) {
        for (Eigen::Index j = 0; j < t_values.cols(); ++j) {
            if (!valid_mask(i, j)) {
                t_values(i, j) = std::numeric_limits<double>::infinity();
            }
        }
    }

    // Pack output: (xi, eta, 0)
    Eigen::ArrayXXd quad_coords = Eigen::ArrayXXd::Zero(bvh_node_quad_count, NODE_COORDINATES);
    quad_coords.col(0) = xi_values.col(0);
    quad_coords.col(1) = eta_values.col(0) + 1.0;
    // Column 2 left at 0

    return IntersectionOutput{ quad_coords, geometric_normals, t_values };
}

// ================================================================================
//  QUAD8
// ================================================================================
// Same structure as QUAD9, but:
// - Shape-function set has 8 entries (no centre node),

IntersectionOutput intersect_bvh_quad8(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);

    IntersectionOutput negative_output{
        Eigen::ArrayXXd(bvh_node_quad_count, NODE_COORDINATES),
        EiVectorD3d::Zero(bvh_node_quad_count, NODE_COORDINATES),
        Eigen::Vector<double, Eigen::Dynamic>::Constant(bvh_node_quad_count, 1, std::numeric_limits<double>::infinity())};

    EiVectorD3d geometric_normals = EiVectorD3d::Zero(bvh_node_quad_count, 3);
    Eigen::ArrayXXd t_values(bvh_node_quad_count, 1);
    Eigen::ArrayXXd xi_values(bvh_node_quad_count, 1);
    Eigen::ArrayXXd eta_values(bvh_node_quad_count, 1);

    for (unsigned int element_idx = 0; element_idx < bvh_node_quad_count; ++element_idx) {
        std::array<EiVector3d, ElementNodeCount::QUAD8> quad8_node_coords; // Single QUAD8 as an array of its constituent nodal coordinates in the EiVector3d format for Jacobian calculations
        get_face_data_vector(element_idx, node_coords, ElementNodeCount::QUAD8, &quad8_node_coords[0]);

        EiVector3d n_tmp;
        Eigen::Vector2d xe_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::QUAD8>(ray, basis, quad8_node_coords, n_tmp, xe_tmp, nullptr);

        t_values  (element_idx, 0) = t;
        xi_values (element_idx, 0) = xe_tmp.x();
        eta_values(element_idx, 0) = xe_tmp.y();
        if (std::isfinite(t)) {
            for (int k = 0; k < 3; ++k){
                geometric_normals(element_idx, k) = n_tmp(k);
            } 
        }
    }

    Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic> valid_mask =
        (t_values > 0.0) && (t_values >= ray.t_min) && (t_values <= ray.t_max);
    if (!valid_mask.any()) return negative_output;

    for (Eigen::Index i = 0; i < t_values.rows(); ++i) {
        for (Eigen::Index j = 0; j < t_values.cols(); ++j) {
            if (!valid_mask(i, j)) {
                t_values(i, j) = std::numeric_limits<double>::infinity();
            }
        }
    }

    Eigen::ArrayXXd quad_coords = Eigen::ArrayXXd::Zero(bvh_node_quad_count, NODE_COORDINATES);
    quad_coords.col(0) = xi_values.col(0);
    quad_coords.col(1) = eta_values.col(0);

    return IntersectionOutput{ quad_coords, geometric_normals, t_values };
}

// ================================================================================
//  TRI6
// ================================================================================

IntersectionOutput intersect_bvh_tri6(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count) {
    
    const RayProjectionBasis basis = build_ray_projection_basis(ray);

    // Define default negative output if there is no intersection
    IntersectionOutput negative_output{
        Eigen::ArrayXXd(bvh_node_triangle_count, 3),
        EiVectorD3d::Zero(bvh_node_triangle_count, 3),
        Eigen::Vector<double, Eigen::Dynamic>::Constant(bvh_node_triangle_count, 1, std::numeric_limits<double>::infinity())
    };

    // Iterate through all the triangles and find an intersection of each triangle with the ray

    EiVectorD3d geometric_normals(bvh_node_triangle_count, 3);
    Eigen::ArrayXXd t_values(bvh_node_triangle_count, 1);
    Eigen::ArrayXXd barycentric_u(bvh_node_triangle_count, 1);
    Eigen::ArrayXXd barycentric_v(bvh_node_triangle_count, 1);

    for (int triangle_idx = 0; triangle_idx < bvh_node_triangle_count; triangle_idx++) {
        std::array<EiVector3d, ElementNodeCount::TRI6> tri6_node_coords; // Single TRI6 as an array of its constituent nodal coordinates in the EiVector3d format for Jacobian calculations
        get_face_data_vector(triangle_idx, node_coords, ElementNodeCount::TRI6, &tri6_node_coords[0]);

        EiVector3d n_tmp;
        Eigen::Vector2d uv_tmp;
        const double t = intersect_newton_solver<ElementNodeCount::TRI6>(ray, basis, tri6_node_coords, n_tmp, uv_tmp, nullptr);

        // Convert the intersection results to acceptable format
        for (int i = 0; i < 3; ++i) {
            geometric_normals(triangle_idx, i) = n_tmp(i);
        }
        
        // Store the results
        t_values(triangle_idx) = t;
        barycentric_u(triangle_idx) = uv_tmp.x();
        barycentric_v(triangle_idx) = uv_tmp.y();
        
    }

    // Mask inappropriate values based on t_values
    Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic> valid_mask;
    valid_mask = (t_values > 0.0); // t=0.0 means no intersection with the triangle
    if (!valid_mask.any()) {
        //std::cout << "Condition 1 triggered" << std::endl;
        return negative_output; // No intersection -> return infinity
    }

    valid_mask = valid_mask && (t_values >= ray.t_min) && (t_values <= ray.t_max);

    // Iterate through all t_values and set them to infinity if they don't satisfy the conditions imposed by the mask
    for (int i = 0; i < t_values.rows(); ++i) {
        for (int j = 0; j < t_values.cols(); ++j) {
            if (!valid_mask(i, j)) {
                t_values(i, j) = std::numeric_limits<double>::infinity();
            }
        }
    }

    // Create an array for barycentric coordinates so we can do things element-wise with those
    Eigen::ArrayXXd barycentric_coordinates(bvh_node_triangle_count, 3);
    barycentric_coordinates.col(0) = barycentric_u;
    barycentric_coordinates.col(1) = barycentric_v;
    barycentric_coordinates.col(2) = 1.0 - barycentric_u - barycentric_v; // barycentric_w

    return IntersectionOutput{ barycentric_coordinates, geometric_normals, t_values };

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
//  BLAS
// ================================================================================

void intersect_BLAS(const Ray& ray,
    const BLAS& mesh_bvh,
    HitRecord& intersection_record,
    const EiVector3d& inverse_direction) {

    //std::cout << "  BLAS: Starting BVH intersection test" << std::endl;
    Texture texture = mesh_bvh.texture;

    // this could be stored in BLAS and assigned when we build it to remove these checks
    void (*overwrite_intersection_function_ptr)(HitRecord&, const BLAS_Node&, const Texture& texture, Eigen::Index min_row_idx); // Saving data to HitRecord depending on the surface type (color/texture) and element type
    overwrite_intersection_function_ptr = mesh_bvh.overwrite_intersection_function_ptr;

    // Function pointer to the appropriate intersection function. Nb4 this syntax means that they should require the same arguments
    IntersectionOutput (*intersection_function_ptr)(const Ray&, const std::vector<double>& node_coords, const unsigned int bvh_node_element_count); // Ray-mesh element intersection (TRI3, QUAD4, etc.)
    intersection_function_ptr = mesh_bvh.intersection_function_ptr;
        
    // Create stack to intersect BLAS nodes. Stack (LIFO) so DFS
    // Store node indices on the stack
    //std::vector<int> stack; Previous version - this works with parallelisation, but heap allocates the vector every time a ray calls intersect_BLAS, which is not good for performance
    static thread_local std::vector<int> stack; // Reuse a per-thread stack. Each worker gets its own buffer so OpenMP safe
    stack.clear(); // Needed in the thread_local variant; keeps the already-reserved capacity to remove heap allocation
    // Cheap initial reserve that should cover typical trees without reallocations
    if (stack.capacity() < 64) {
        stack.reserve(64);
    }
    stack.push_back(mesh_bvh.root_idx);

     while(!stack.empty()){
        const BLAS_Node& Node = mesh_bvh.tree_nodes[stack.back()];
        int node_id = stack.back();
        //std::cout << "Intersecting BLAS node ID: " << node_id << std::endl;
        stack.pop_back();

        double node_t_near; // For culling AABBs based on their distance
        if (!intersect_AABB(ray, Node.bounding_box, inverse_direction, node_t_near)) continue; // Early exit if ray does not intersect the AABB of the node

        // CLOSEST HIT CULL
        // If the whole box starts further than the closest hit so far => Impossible to contain nearer intersections => Skip it
        // I.e., every point within the box has t >= node_t_near > intersection_record.t
        if (node_t_near > intersection_record.t) continue;

        // No children => Leaf node => Intersect triangles
        if (Node.left_child_idx == -1) {
            
            //std::cout << "We are trying to intersect elements in node now" << std::endl;
            
            IntersectionOutput out_intersection = intersection_function_ptr(ray, Node.node_coords, Node.element_count);

            Eigen::Index min_row_idx, min_col_idx;
            //std::cout << "Number of t_values: " << out_intersection.t_values.size() << std::endl;

            out_intersection.t_values.minCoeff(&min_row_idx, &min_col_idx); // Find indices of the smallest t_value
            double closest_t = out_intersection.t_values(min_row_idx, min_col_idx);
            //std::cout << "Closest t found: " << closest_t << std::endl;

            // Store the closest intersection if it is closer than the previously stored one
            if (closest_t < intersection_record.t) {
                intersection_record.t = closest_t;
                intersection_record.elem_interp_coords = out_intersection.elem_interp_coords.row(min_row_idx);
                intersection_record.point_intersection = ray_at_t(closest_t, ray);
                intersection_record.normal_surface = out_intersection.geometric_normals.row(min_row_idx);
                intersection_record.ray_material_ptr = mesh_bvh.ray_material_ptr;
                 // Uncomment the below 2 lines if deciding to go for switch-based dispatch in return_ray_color
                //intersection_record.material = mesh_bvh.material;
                //intersection_record.object_type = mesh_bvh.object_type;

                // Data for refractive indices
                intersection_record.hit_blas_idx = mesh_bvh.blas_idx;
                intersection_record.hit_blas_priority = mesh_bvh.priority;
                intersection_record.refractive_index = mesh_bvh.refractive_index;
                intersection_record.thickness = mesh_bvh.thickness;
                
                overwrite_intersection_function_ptr(intersection_record, Node, texture, min_row_idx);
            } 
        }
        else { // Not a leaf node => Test children nodes for intersections
            // DFS order
            int left = Node.left_child_idx;
            int right = left + 1;
            // Previous version - DFS order
            //if (right != 0) stack.push_back(right);
            //if(left != -1) stack.push_back(left);

            // Better version: closest-child ordering
            // 1. Stack is LIFO => We push the futher child first, then the closer one, so the nearer leaf gets traversed first
            // Starting with the nearer node shrinks intersection_record.t => We can skip more nodes in the culling above
            // => Often worth the additional AABB intersections here

            // t_near for a child that misses its AABB is left at +inf so it always sorts as the "far" child
            // (and is culled on pop anyway). We still push missed children and let the pop-time AABB test
            // reject them, keeping the control flow identical to the original DFS aside from ordering
            double t_near_left = std::numeric_limits<double>::infinity();
            double t_near_right = std::numeric_limits<double>::infinity();
            const bool has_left  = (left != -1);
            const bool has_right = (right != 0);
            if (has_left)  intersect_AABB(ray, mesh_bvh.tree_nodes[left].bounding_box, inverse_direction, t_near_left);
            if (has_right) intersect_AABB(ray, mesh_bvh.tree_nodes[right].bounding_box, inverse_direction, t_near_right);

            // Push farther child first so the nearer child is popped and traversed first
            if (has_left && has_right){
                if (t_near_left <= t_near_right){
                    stack.push_back(right); // Far
                    stack.push_back(left);  // Near (popped first)
                } else {
                    stack.push_back(left);  // Far
                    stack.push_back(right); // Near (popped first)
                }
            } else {
                // Single-child case: preserve the original DFS order
                if (has_right) stack.push_back(right);
                if (has_left)  stack.push_back(left);
            }
        }   
     }
}

// ================================================================================
// TLAS
// ================================================================================

bool intersect_TLAS(const Ray& ray,
    const TLAS& scene_TLAS,
    HitRecord& out_intersection_record){

    //std::cout << "TLAS: Starting BVH intersection test" << std::endl;

    // Precompute 1/ray_direction once for the whole traversal since it remains constant during the BVH traversal
    // => Can reuse this instead of re-computing it for every AABB
    const EiVector3d inverse_direction = 1.0/ray.direction.array();

    // Create stack to intersect BLAS nodes. Stack (LIFO) so DFS
    // Store node indices on the stack
    //std::vector<int> stack; Previous version - this works with parallelisation, but heap allocates the vector every time a ray calls intersect_BLAS, which is not good for performance
    static thread_local std::vector<int> stack; // Different thread_local buffer to the one in intersect_BLAS (separate function scope), so they do not clash in parallelised execution
    stack.clear();
    // Cheap initial reserve that should cover typical trees without reallocations
    if (stack.capacity() < 64) {
        stack.reserve(64);
    }
    stack.push_back(0); // Push root index

     while(!stack.empty()){
        const TLAS_Node& Node = scene_TLAS.tlas_nodes[stack.back()];
        stack.pop_back();

        // Early exit if the ray misses this node's AABB; also feeds into the closest hit cull below
        // Full logic explained in intersect_BLAS
        double node_t_near;
        if (!intersect_AABB(ray, Node.bounding_box, inverse_direction, node_t_near)) continue; // Ray does not intersect the AABB of the node

        // Closest-hit cull
        if (node_t_near > out_intersection_record.t) continue;

        if (Node.left_child_idx == -1) {
            // No children => Leaf node => Intersect individual meshes
            //std::cout << "TLAS: Leaf node reached with " << Node.blas_count << " BLASes." << std::endl;
            int node_max_index = Node.min_blas_idx + Node.blas_count;
            for (int i = Node.min_blas_idx; i < node_max_index; ++i){
                //std::cout << " TLAS: Intersected BLAS index: " << i << std::endl;
                intersect_BLAS(ray, scene_TLAS.blases[i], out_intersection_record, inverse_direction);
            }
        }
        else { // Not a leaf node => Test children nodes for intersections
            int left = Node.left_child_idx;
            int right = left + 1;
            // Previous DFS-order version 
            //if (right != 0) stack.push_back(right);
            //if(left != -1) stack.push_back(left);
            // New: Closest-child-first traversal
            double t_near_left = std::numeric_limits<double>::infinity();
            double t_near_right = std::numeric_limits<double>::infinity();
            const bool has_left  = (left != -1);
            const bool has_right = (right != 0);
            if (has_left)  intersect_AABB(ray, scene_TLAS.tlas_nodes[left].bounding_box, inverse_direction, t_near_left);
            if (has_right) intersect_AABB(ray, scene_TLAS.tlas_nodes[right].bounding_box, inverse_direction, t_near_right);

            // Push farther child first so the nearer child is popped and traversed first
            if (has_left && has_right){
                if (t_near_left <= t_near_right){
                    stack.push_back(right); // Far
                    stack.push_back(left);  // Near (popped first)
                } else {
                    stack.push_back(left);  // Far
                    stack.push_back(right); // Near (popped first)
                }
            } else {
                // Single-child case: preserve the original DFS order
                if (has_right) stack.push_back(right);
                if (has_left)  stack.push_back(left);
            }
        }
     }
     // To avoid having to evaluate this in the return_ray_color loop directly
     if (out_intersection_record.t == std::numeric_limits<double>::infinity()) {
        return false; // No hit
     }
     else {
        return true;
    }
}
        
           