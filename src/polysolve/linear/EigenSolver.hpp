#pragma once

////////////////////////////////////////////////////////////////////////////////
#include "Solver.hpp"
////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{

    // -----------------------------------------------------------------------------

    template <typename SparseSolver>
    class EigenDirect : public Solver
    {
    protected:
        // Solver class
        SparseSolver m_Solver;

        // Name of the solver
        std::string m_Name;

        // Compressed copy of the input matrix, made only when the backend needs one.
        StiffnessMatrix m_A;

        // Returns A, or m_A when A is not compressed (Accelerate and SparseQR read the
        // raw arrays) or when the solver keeps pointers to the matrix until solve (UMFPACK).
        const StiffnessMatrix &input_matrix(const StiffnessMatrix &A);

    public:
        // Name of the solver type (for debugging purposes)
        virtual std::string name() const override { return m_Name; }

        // Constructor requires a solver name used for finding parameters in the json file passed to set_parameters
        EigenDirect(const std::string &name) { m_Name = name; }

    public:
        // Get info on the last solve step
        virtual void get_info(json &params) const override;

        // Analyze sparsity pattern
        virtual void analyze_pattern(const StiffnessMatrix &A, const int precond_num) override;

        // Factorize system matrix
        virtual void factorize(const StiffnessMatrix &A) override;

        // Solve the linear system
        virtual void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;
    };

    // -----------------------------------------------------------------------------

    template <typename SparseSolver>
    class EigenIterative : public Solver
    {
    protected:
        // Solver class
        SparseSolver m_Solver;

        // Name of the solver
        std::string m_Name;

        // Copy of the input matrix.
        // We do this because Eigen iterative solver take a
        // reference and assumes A is always valid.
        StiffnessMatrix m_A;

    public:
        // Name of the solver type (for debugging purposes)
        virtual std::string name() const override { return m_Name; }

        // Constructor requires a solver name used for finding parameters in the json file passed to set_parameters
        EigenIterative(const std::string &name) { m_Name = name; }

        virtual void set_tolerance(const double tol) override {m_Solver.setTolerance(tol);}

    public:
        // Set solver parameters
        virtual void set_parameters(const json &params) override;

        // Get info on the last solve step
        virtual void get_info(json &params) const override;

        // Analyze sparsity pattern
        virtual void analyze_pattern(const StiffnessMatrix &A, const int precond_num) override;

        // Factorize system matrix
        virtual void factorize(const StiffnessMatrix &A) override;

        // Solve the linear system
        virtual void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;
    };

    // -----------------------------------------------------------------------------

    // -----------------------------------------------------------------------------

    template <typename DenseSolver>
    class EigenDenseSolver : public Solver
    {
    protected:
        // Solver class
        DenseSolver m_Solver;

        // Name of the solver
        std::string m_Name;
        bool m_computed = false;

    public:
        // Name of the solver type (for debugging purposes)
        virtual std::string name() const override { return m_Name; }

        // Constructor requires a solver name used for finding parameters in the json file passed to set_parameters
        EigenDenseSolver(const std::string &name) { m_Name = name; }

        bool is_dense() const override { return true; }

    public:
        // Get info on the last solve step
        virtual void get_info(json &params) const override;

        // Factorize system matrix
        virtual void factorize(const StiffnessMatrix &A) override;

        // Factorize system matrix
        virtual void factorize_dense(const Eigen::MatrixXd &A) override;

        // Solve the linear system
        virtual void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;
    };

    // -----------------------------------------------------------------------------

} // namespace polysolve::linear

////////////////////////////////////////////////////////////////////////////////

#include "EigenSolver.tpp"
