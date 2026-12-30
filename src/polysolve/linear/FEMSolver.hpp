#pragma once

////////////////////////////////////////////////////////////////////////////////
#include "Solver.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <memory>
////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{

    ///
    /// @brief         { Solve a linear system Ax = b with Dirichlet boundary
    ///                conditions. For each Dirichlet node i, we want to ensure that
    ///                x[i] = b[i]. The implementation follows
    ///                http://www.math.colostate.edu/~bangerth/videos.676.21.65.html
    ///
    ///                For memory efficiency, this function updates in place the
    ///                matrix of the linear system. We also return the modified rhs
    ///                to the user }
    ///
    /// @param[in]     solver           { Linear solver class to use for solving the
    ///                                 system }
    /// @param[in,out] A                { Matrix of the linear system without
    ///                                 boundary conditions. Output: modified
    ///                                 matrix. }
    /// @param[in,out] b                { Right-hand side of the linear system.
    ///                                 Output: modified rhs for the equivalent
    ///                                 system. }
    /// @param[in]     dirichlet_nodes  { List of ids of Dirichlet nodes }
    /// @param[in,out] x                { Unknown vector }
    /// @param[in] precond_num Size passed to the solver's symbolic analysis.
    /// @param[in] save_path Optional path at which to save the modified matrix.
    /// @param[in] compute_spectrum Estimate extremal eigenvalues with Spectra.
    /// @param[in] remove_zero_cols Remove zero columns and their corresponding rows before solving.
    /// @param[in] skip_last_cols When removing zero columns, test the leading block and retain the final variable.
    ///
    Eigen::Vector4d dirichlet_solve(Solver &solver, StiffnessMatrix &A,
                                    Eigen::VectorXd &b, const std::vector<int> &dirichlet_nodes, Eigen::VectorXd &x,
                                    const int precond_num,
                                    const std::string &save_path = "", bool compute_spectrum = false,
                                    const bool remove_zero_cols = false,
                                    const bool skip_last_cols = false);

    /// Modify A to impose homogeneous Dirichlet rows/columns and factorize it.
    /// Keep a copy of the original matrix if prescribed values may be nonzero:
    /// dirichlet_solve_prefactorized needs its original boundary couplings.
    void prefactorize(Solver &solver, StiffnessMatrix &A,
                      const std::vector<int> &dirichlet_nodes, const int precond_num,
                      const std::string &save_path = "");

    /// A must be the original matrix, before prefactorize modified its copy.
    /// This is needed to adjust free-row RHS values for nonzero prescribed values.
    void dirichlet_solve_prefactorized(Solver &solver, const StiffnessMatrix &A, Eigen::VectorXd &f,
                                       const std::vector<int> &dirichlet_nodes, Eigen::VectorXd &u);

} // namespace polysolve::linear
