#pragma once

#ifdef POLYSOLVE_WITH_CUSOLVER

////////////////////////////////////////////////////////////////////////////////
#include "Solver.hpp"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <vector>
#include <type_traits>

////////////////////////////////////////////////////////////////////////////////
//
// https://docs.nvidia.com/cuda/cusolver/index.html#cuSolverDN-function-reference
//

namespace polysolve::linear
{
    template <typename T>
    class CuSolverDN : public Solver
    {

    public:
        CuSolverDN();
        ~CuSolverDN();

    private:
        POLYSOLVE_DELETE_MOVE_COPY(CuSolverDN)

    public:
        //////////////////////
        // Public interface //
        //////////////////////

        // Retrieve memory information from cuSolverDN
        virtual void get_info(json &params) const override;

        // Factorize system matrix (sparse)
        virtual void factorize(const StiffnessMatrix &A) override;

        // Factorize system matrix (dense, preferred)
        virtual void factorize_dense(const Eigen::MatrixXd &A) override;

        bool is_dense() const override { return true; }

        // Solve the linear system Ax = b
        virtual void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;

        // Name of the solver type (for debugging purposes)
        virtual std::string name() const override { return std::is_same_v<T, float> ? "cuSolverDN_float" : "cuSolverDN"; }

    protected:
        void init();

    private:
        cusolverDnHandle_t cuHandle = nullptr;
        cusolverDnParams_t cuParams = nullptr;
        cudaStream_t stream = nullptr;

        // device copies
        T *d_A = nullptr;
        T *d_b = nullptr;
        int64_t *d_Ipiv = nullptr;
        size_t matrix_capacity = 0;
        size_t rhs_capacity = 0;
        size_t pivot_capacity = 0;

        // device work buffers
        size_t d_lwork = 0;     // size of workspace
        unsigned char *d_work = nullptr; // device workspace for getrf
        size_t device_work_capacity = 0;
        size_t h_lwork = 0;     // size of workspace
        std::vector<unsigned char> h_work; // CPU workspace, sized in bytes
        int *d_info = nullptr;  // error info

        int numrows = 0;
        bool factorized = false;
        int numerical_info = 0;
        std::string solver_status = "NotFactorized";
    };

} // namespace polysolve::linear

#endif
