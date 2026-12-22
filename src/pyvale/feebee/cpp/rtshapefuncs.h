// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

#ifndef RTSHAPEFUNCS_H
#define RTSHAPEFUNCS_H

// STD header files
#include <iostream>
#include <limits>
#include <array>

// ray tracer header files
#include "rtelemconstants.h"

namespace shapefuncs{

    // ================================================================================
    // Shape functions
    // ================================================================================

    /**
     * @brief Evaluates the shape functions for QUAD4 at a given point given its interpolation coordinates from the ray intersection.
     * 
     * Returns the shape weights for the bilinear interpolation based on the passed xi,eta values.
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * 
     * @return (std::array<double, ElementNodeCount::QUAD4) Array with the shape weight coefficients for all 4 nodes of QUAD4.
     */
    inline std::array<double, ElementNodeCount::QUAD4> compute_shape_quad4(const double xi, const double eta){
        // Weights for bilinear interpolation
        std::array<double, ElementNodeCount::QUAD4> N;
        // If u, v in [0,1], which they should be
        // N[0] = (1.0 - xi) * (1.0 - eta);
        // N[1] = xi * (1.0 - eta);
        // N[2] = xi * eta;
        // N[3] = (1.0 - xi) * eta;
        // If xi, eta in [-1,1]
        N[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
        N[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
        N[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
        N[3] = 0.25 * (1.0 - xi) * (1.0 + eta);
        return N;
    }

    /**
     * @brief Evaluates the shape functions for QUAD8 at a given point given its interpolation coordinates from the ray intersection.
     * 
     * Returns the shape weights for the bilinear interpolation based on the passed xi, eta values.
     * 
     * @param[in] xi (const double) First interpolation coordinate. Note xi is in the [-1, 1] range.
     * @param[in] eta (const double) Second interolation coordinate; also in the [-1,1] range.
     * 
     * @return (std::array<double, ElementNodeCount::QUAD8) Array with the shape weight coefficients for all 8 nodes of QUAD8.
     */
    inline std::array<double, ElementNodeCount::QUAD8> compute_shape_quad8(const double xi, const double eta){
        // Pre-compute squares
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        
        // Shape functions (weights) for QUAD8
        std::array<double, ElementNodeCount::QUAD8> N;
        // Corners
        N[0] = -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta); // Bottom left
        N[1] = -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta); // Bottom right
        N[2] = -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta); // Top right
        N[3] = -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta); // Top left
        // Mid-edges
        N[4] =  0.5 * (1.0 - xi2) * (1.0 - eta); // Bottom mid-edge
        N[5] =  0.5 * (1.0 + xi)  * (1.0 - eta2); // Right mid-edge
        N[6] =  0.5 * (1.0 - xi2) * (1.0 + eta); // Top mid-edge
        N[7] =  0.5 * (1.0 - xi)  * (1.0 - eta2); // Left mid-edge
        return N;
    }

    /**
     * @brief Evaluates the shape functions for QUAD9 at a given point given its interpolation coordinates from the ray intersection.
     * 
     * Returns the shape weights for the bilinear interpolation based on the passed xi, eta values.
     * 
     * @param[in] xi (const double) First interpolation coordinate. Note xi is in the [-1, 1] range.
     * @param[in] eta (const double) Second interolation coordinate; also in the [-1,1] range.
     * 
     * @return (std::array<double, ElementNodeCount::QUAD8) Array with the shape weight coefficients for all 9 nodes of QUAD9.
     */
    inline std::array<double, ElementNodeCount::QUAD9> compute_shape_quad9(const double xi, const double eta){
        // Pre-compute squares
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        
        // Shape functions (weights) for QUAD9
        std::array<double, ElementNodeCount::QUAD9> N;
        // Corners
        N[0] =  0.25 * xi * (xi - 1.0) * eta * (eta - 1.0); // Bottom left
        N[1] =  0.25 * xi * (xi + 1.0) * eta * (eta - 1.0); // Bottom right
        N[2] =  0.25 * xi * (xi + 1.0) * eta * (eta + 1.0); // Top right
        N[3] =  0.25 * xi * (xi - 1.0) * eta * (eta + 1.0); // Top left
        // Mid-edges
        N[4] =  0.5 * (1.0 - xi2) * eta * (eta - 1.0); // Bottom mid-edge
        N[5] =  0.5 * xi * (xi + 1.0) * (1.0 - eta2);  // Right mid-edge
        N[6] =  0.5 * (1.0 - xi2) * eta * (eta + 1.0); // Top mid-edge
        N[7] =  0.5 * xi * (xi - 1.0) * (1.0 - eta2);  // Left mid-edge
        // Center node
        N[8] =  (1.0 - xi2) * (1.0 - eta2);
        return N;
    }

    /**
     * @brief Computes the shape functions for a TRI6 triangle at a given point in barycentric coordinates.
     * 
     * Returns the shape weights for the bilinear interpolation based on the passed g, h values.
     * 
     * @param[in] g (const double) First barycentric coordinate. Note g is in the [-1, 1] range.
     * @param[in] h (const double) Second barycentric coordinate; also h the [-1,1] range.
     * 
     * @return (Eigen::VectorXd) Vector of shape function values, each entry corresponds to one of the 6 nodes of a TRI6 triangle
     */
    static inline std::array<double, ElementNodeCount::TRI6> compute_shape_tri6(double g, double h)
    {
        const double r = 1.0 - g - h;
        std::array<double, ElementNodeCount::TRI6> N;

        N[0] = r * (2.0 * r - 1.0);  // N1
        N[1] = g * (2.0 * g - 1.0);  // N2
        N[2] = h * (2.0 * h - 1.0);  // N3
        N[3] = 4.0 * g * r;          // N4
        N[4] = 4.0 * g * h;          // N5
        N[5] = 4.0 * h * r;          // N6
    
        return N;
    }

    // ================================================================================
    // Jacobians (for intersections and shading normals)
    // ================================================================================

     /**
     * @brief Evaluates the Jacobian matrix for QUAD4.
     * 
     * Calculates the derivatives of the shape functions based on the interpolation coordinates from the ray-element intersection,
     * then multiplies the derivatives by the corresponding nodal coordinates and sums those to find [dN/dxi, dN/deta].
     * 
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @param[in] node_coords(std::array<EiVector3d, ElementNodeCount::QUAD4>) Array of 3D Eigen vectors (x,y,z) corresponding to coordinates of each node comprising a single quad.
     * 
     * @return (Eigen::Matrix<double, 3, 2>) Jacobian matrix storing derivatives of (x,y,z) coordinates corresponding to dN/dxi, dN/deta.
     */
    static inline Eigen::Matrix<double, 3, 2> get_face_Jacobian_quad4(const double xi, const double eta,
        const std::array<EiVector3d, ElementNodeCount::QUAD4>& node_coords) {
        std::array<double, ElementNodeCount::QUAD4> dNdxi;
        dNdxi[0] = -0.25 * (1.0 - eta);
        dNdxi[1] =  0.25 * (1.0 - eta);
        dNdxi[2] =  0.25 * (1.0 + eta);
        dNdxi[3] = -0.25 * (1.0 + eta);

        std::array<double, ElementNodeCount::QUAD4> dNdeta;
        dNdeta[0] = -0.25 * (1.0 - xi);
        dNdeta[1] = -0.25 * (1.0 + xi);
        dNdeta[2] =  0.25 * (1.0 + xi);
        dNdeta[3] =  0.25 * (1.0 - xi);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD4; ++i) {
            J.col(0) += node_coords[i].transpose() * dNdxi[i];
            J.col(1) += node_coords[i].transpose() * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Evaluates the Jacobian matrix for QUAD8.
     * 
     * Calculates the derivatives of the shape functions based on the interpolation coordinates from the ray-element intersection,
     * then multiplies the derivative by the corresponding nodal coordinates and sums those to find [dN/du, dN/dv].
     * 
     * @param[in] xi (const double) First interpolation coordinate. Note xi is in the [-1, 1] range.
     * @param[in] eta (const double) Second interolation coordinate; also in the [-1,1] range.
     * @param[in] node_coords(std::array<EiVector3d, ElementNodeCount::QUAD8>) Array of 3D Eigen vectors (x,y,z) corresponding to coordinates of each node comprising a single quad.
     * 
     * @return (Eigen::Matrix<double, 3, 2>) Jacobian matrix storing derivatives of (x,y,z) coordinates corresponding to dN/du, dN/dv.
     */
    static inline Eigen::Matrix<double, 3, 2> get_face_Jacobian_quad8(double xi, double eta, 
        const std::array<EiVector3d, ElementNodeCount::QUAD8>& node_coords) {
        
        std::array<double, ElementNodeCount::QUAD8> dNdxi;
        std::array<double, ElementNodeCount::QUAD8> dNdeta;

        // Pre-compute squares and intermediate terms
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;

        // Derivatives with respect to xi
        dNdxi[0] = 0.25 * (eta - 1.0) * (-eta - 2.0 * xi);
        dNdxi[1] = 0.25 * (eta - 1.0) * (eta - 2.0 * xi);
        dNdxi[2] = 0.25 * (eta + 1.0) * (eta + 2.0 * xi);
        dNdxi[3] = 0.25 * (eta + 1.0) * (-eta + 2.0 * xi);
        dNdxi[4] = xi * (eta - 1.0);
        dNdxi[5] = 0.5 * (1.0 - eta2);
        dNdxi[6] = -xi * (eta + 1.0);
        dNdxi[7] = -0.5 * (1.0 - eta2);

        // Derivatives with respect to eta
        dNdeta[0] = 0.25 * (xi - 1.0) * (-2.0 * eta - xi);
        dNdeta[1] = 0.25 * (xi + 1.0) * (2.0 * eta - xi);
        dNdeta[2] = 0.25 * (xi + 1.0) * (2.0 * eta + xi);
        dNdeta[3] = 0.25 * (xi - 1.0) * (-2.0 * eta + xi);
        dNdeta[4] = -0.5 * (1.0 - xi2);
        dNdeta[5] = -eta * (xi + 1.0);
        dNdeta[6] = 0.5 * (1.0 - xi2);
        dNdeta[7] = eta * (xi - 1.0);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD8; ++i) {
            J.col(0) += node_coords[i] * dNdxi[i];
            J.col(1) += node_coords[i] * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Evaluates the Jacobian matrix for QUAD9.
     * 
     * Calculates the derivatives of the shape functions based on the interpolation coordinates from the ray-element intersection,
     * then multiplies the derivative by the corresponding nodal coordinates and sums those to find [dN/du, dN/dv].
     * 
     * @param[in] xi (const double) First interpolation coordinate. Note xi is in the [-1, 1] range.
     * @param[in] eta (const double) Second interolation coordinate; also in the [-1,1] range.
     * @param[in] node_coords(std::array<EiVector3d, ElementNodeCount::QUAD9>) Array of 3D Eigen vectors (x,y,z) corresponding to coordinates of each node comprising a single quad.
     * 
     * @return (Eigen::Matrix<double, 3, 2>) Jacobian matrix storing derivatives of (x,y,z) coordinates corresponding to dN/du, dN/dv.
     */
    static inline Eigen::Matrix<double, 3, 2> get_face_Jacobian_quad9(double xi, double eta, 
        const std::array<EiVector3d, ElementNodeCount::QUAD9>& node_coords) {
        
        std::array<double, ElementNodeCount::QUAD9> dNdxi;
        std::array<double, ElementNodeCount::QUAD9> dNdeta;

        // Pre-compute squares and intermediate terms
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        const double two_xi = 2.0 * xi;
        const double two_eta = 2.0 * eta;

        // Derivatives with respect to xi
        dNdxi[0] = 0.25 * eta * (eta - 1.0) * (two_xi - 1.0);
        dNdxi[1] = 0.25 * eta * (eta - 1.0) * (two_xi + 1.0);
        dNdxi[2] = 0.25 * eta * (eta + 1.0) * (two_xi + 1.0);
        dNdxi[3] = 0.25 * eta * (eta + 1.0) * (two_xi - 1.0);
        dNdxi[4] = -xi * eta * (eta - 1.0);
        dNdxi[5] = 0.5 * (1.0 - eta2) * (two_xi + 1.0);
        dNdxi[6] = -xi * eta * (eta + 1.0);
        dNdxi[7] = 0.5 * (1.0 - eta2) * (two_xi - 1.0);
        dNdxi[8] = -two_xi * (1.0 - eta2);

        // Derivatives with respect to eta
        dNdeta[0] = 0.25 * xi * (xi - 1.0) * (two_eta - 1.0);
        dNdeta[1] = 0.25 * xi * (xi + 1.0) * (two_eta - 1.0);
        dNdeta[2] = 0.25 * xi * (xi + 1.0) * (two_eta + 1.0);
        dNdeta[3] = 0.25 * xi * (xi - 1.0) * (two_eta + 1.0);
        dNdeta[4] = 0.5 * (1.0 - xi2) * (two_eta - 1.0);
        dNdeta[5] = -eta * xi * (xi + 1.0);
        dNdeta[6] = 0.5 * (1.0 - xi2) * (two_eta + 1.0);
        dNdeta[7] = -eta * xi * (xi - 1.0);
        dNdeta[8] = -two_eta * (1.0 - xi2);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD9; ++i) {
            J.col(0) += node_coords[i] * dNdxi[i];
            J.col(1) += node_coords[i] * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Computes the Jacobian matrix of a TRI6 triangle at a given point in barycentric coordinates.
     * 
     * Calculates the derivatives of the shape functions based on the interpolation coordinates from the ray-element intersection,
     * then multiplies the derivative by the corresponding nodal coordinates and sums those to find [dN/du, dN/dv].
     * 
     * @param[in] g (const double) First barycentric coordinate. Note g is in the [-1, 1] range.
     * @param[in] h (const double) Second barycentric coordinate; also h the [-1,1] range.
     * @param[in] node_coords(std::array<EiVector3d, ElementNodeCount::TRI6>) Array of 3D Eigen vectors (x,y,z) corresponding to coordinates of each node comprising a single triangle.
     * 
     * @return (Eigen::Matrix<double, 3, 2>) Jacobian matrix storing derivatives of (x,y,z) coordinates corresponding to dN/du, dN/dv.
     */
    static Eigen::Matrix<double, 3, 2> get_face_Jacobian_tri6(double g, double h, 
        const std::array<EiVector3d, ElementNodeCount::TRI6>& nodes) {
        double r = 1.0 - g - h;
        // Derivatives of N wrt g and h
        double dNdu[6] = { -(4*r-1), 4*g-1, 0, 4*(r-g), 4*h, -4*h };
        double dNdv[6] = { -(4*r-1), 0, 4*h-1, -4*g, 4*g, 4*(r-h) };

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::TRI6; ++i) {
            J.col(0) += nodes[i] * dNdu[i];
            J.col(1) += nodes[i] * dNdv[i];
        }
        return J;
    }

    // ================================================================================
    // Fused surface + Jacobian evaluation (Step C1)
    // ================================================================================

    template <ElementNodeCount ElemType>
    static inline void eval_surface_and_jacobian(
        const double xi,
        const double eta,
        const std::array<EiVector3d, ElemType>& nodes,
        EiVector3d& surf_pt,
        EiVector3d& d_xi,
        EiVector3d& d_eta) {
        std::array<double, ElemType> N;
        std::array<double, ElemType> dNdxi;
        std::array<double, ElemType> dNdeta;

        if constexpr (ElemType == ElementNodeCount::TRI6) {
            const double r = 1.0 - xi - eta;
            N[0] = r * (2.0 * r - 1.0);
            N[1] = xi * (2.0 * xi - 1.0);
            N[2] = eta * (2.0 * eta - 1.0);
            N[3] = 4.0 * xi * r;
            N[4] = 4.0 * xi * eta;
            N[5] = 4.0 * eta * r;

            const double dr = -(4.0 * r - 1.0);
            dNdxi[0] = dr;
            dNdxi[1] = 4.0 * xi - 1.0;
            dNdxi[2] = 0.0;
            dNdxi[3] = 4.0 * (r - xi);
            dNdxi[4] = 4.0 * eta;
            dNdxi[5] = -4.0 * eta;

            dNdeta[0] = dr;
            dNdeta[1] = 0.0;
            dNdeta[2] = 4.0 * eta - 1.0;
            dNdeta[3] = -4.0 * xi;
            dNdeta[4] = 4.0 * xi;
            dNdeta[5] = 4.0 * (r - eta);
        } else if constexpr (ElemType == ElementNodeCount::QUAD8) {
            const double xi2 = xi * xi;
            const double eta2 = eta * eta;
            const double one_m_xi = 1.0 - xi;
            const double one_p_xi = 1.0 + xi;
            const double one_m_eta = 1.0 - eta;
            const double one_p_eta = 1.0 + eta;
            const double one_m_xi2 = 1.0 - xi2;
            const double one_m_eta2 = 1.0 - eta2;
            const double two_xi = 2.0 * xi;
            const double two_eta = 2.0 * eta;

            N[0] = -0.25 * one_m_xi * one_m_eta * (1.0 + xi + eta);
            N[1] = -0.25 * one_p_xi * one_m_eta * (1.0 - xi + eta);
            N[2] = -0.25 * one_p_xi * one_p_eta * (1.0 - xi - eta);
            N[3] = -0.25 * one_m_xi * one_p_eta * (1.0 + xi - eta);
            N[4] =  0.5 * one_m_xi2 * one_m_eta;
            N[5] =  0.5 * one_p_xi * one_m_eta2;
            N[6] =  0.5 * one_m_xi2 * one_p_eta;
            N[7] =  0.5 * one_m_xi * one_m_eta2;

            dNdxi[0] = 0.25 * (eta - 1.0) * (-eta - two_xi);
            dNdxi[1] = 0.25 * (eta - 1.0) * (eta - two_xi);
            dNdxi[2] = 0.25 * one_p_eta * (eta + two_xi);
            dNdxi[3] = 0.25 * one_p_eta * (-eta + two_xi);
            dNdxi[4] = xi * (eta - 1.0);
            dNdxi[5] = 0.5 * one_m_eta2;
            dNdxi[6] = -xi * one_p_eta;
            dNdxi[7] = -0.5 * one_m_eta2;

            dNdeta[0] = 0.25 * (xi - 1.0) * (-two_eta - xi);
            dNdeta[1] = 0.25 * one_p_xi * (two_eta - xi);
            dNdeta[2] = 0.25 * one_p_xi * (two_eta + xi);
            dNdeta[3] = 0.25 * (xi - 1.0) * (-two_eta + xi);
            dNdeta[4] = -0.5 * one_m_xi2;
            dNdeta[5] = -eta * one_p_xi;
            dNdeta[6] = 0.5 * one_m_xi2;
            dNdeta[7] = eta * (xi - 1.0);
        } else if constexpr (ElemType == ElementNodeCount::QUAD9) {
            const double xi2 = xi * xi;
            const double eta2 = eta * eta;
            const double one_m_xi2 = 1.0 - xi2;
            const double one_m_eta2 = 1.0 - eta2;
            const double two_xi = 2.0 * xi;
            const double two_eta = 2.0 * eta;
            const double xi_m1 = xi * (xi - 1.0);
            const double xi_p1 = xi * (xi + 1.0);
            const double eta_m1 = eta * (eta - 1.0);
            const double eta_p1 = eta * (eta + 1.0);

            N[0] = 0.25 * xi_m1 * eta_m1;
            N[1] = 0.25 * xi_p1 * eta_m1;
            N[2] = 0.25 * xi_p1 * eta_p1;
            N[3] = 0.25 * xi_m1 * eta_p1;
            N[4] = 0.5 * one_m_xi2 * eta_m1;
            N[5] = 0.5 * xi_p1 * one_m_eta2;
            N[6] = 0.5 * one_m_xi2 * eta_p1;
            N[7] = 0.5 * xi_m1 * one_m_eta2;
            N[8] = one_m_xi2 * one_m_eta2;

            dNdxi[0] = 0.25 * eta_m1 * (two_xi - 1.0);
            dNdxi[1] = 0.25 * eta_m1 * (two_xi + 1.0);
            dNdxi[2] = 0.25 * eta_p1 * (two_xi + 1.0);
            dNdxi[3] = 0.25 * eta_p1 * (two_xi - 1.0);
            dNdxi[4] = -xi * eta_m1;
            dNdxi[5] = 0.5 * one_m_eta2 * (two_xi + 1.0);
            dNdxi[6] = -xi * eta_p1;
            dNdxi[7] = 0.5 * one_m_eta2 * (two_xi - 1.0);
            dNdxi[8] = -two_xi * one_m_eta2;

            dNdeta[0] = 0.25 * xi_m1 * (two_eta - 1.0);
            dNdeta[1] = 0.25 * xi_p1 * (two_eta - 1.0);
            dNdeta[2] = 0.25 * xi_p1 * (two_eta + 1.0);
            dNdeta[3] = 0.25 * xi_m1 * (two_eta + 1.0);
            dNdeta[4] = 0.5 * one_m_xi2 * (two_eta - 1.0);
            dNdeta[5] = -eta * xi_p1;
            dNdeta[6] = 0.5 * one_m_xi2 * (two_eta + 1.0);
            dNdeta[7] = -eta * xi_m1;
            dNdeta[8] = -two_eta * one_m_xi2;
        }

        surf_pt.setZero();
        d_xi.setZero();
        d_eta.setZero();
        for (int i = 0; i < static_cast<int>(ElemType); ++i) {
            const EiVector3d& node = nodes[i];
            surf_pt += node * N[i];
            d_xi += node * dNdxi[i];
            d_eta += node * dNdeta[i];
        }
    }
}

#endif // RTSHAPEFUNCS_H
