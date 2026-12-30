#pragma once

#include "Solver.hpp"
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cudss.h>
#include <cuda_runtime.h>
#include <vector>

// cuDSS 0.8 takes its data types as cudssDataType_t instead of cudaDataType_t,
// and gives CSR matrices separate row-offset and column-index types.
#if CUDSS_VERSION >= 800
#define POLYSOLVE_CUDSS_R_32I CUDSS_R_32I
#define POLYSOLVE_CUDSS_R_64F CUDSS_R_64F
#define POLYSOLVE_CUDSS_CSR_INDEX_TYPES CUDSS_R_32I, CUDSS_R_32I
#else
#define POLYSOLVE_CUDSS_R_32I CUDA_R_32I
#define POLYSOLVE_CUDSS_R_64F CUDA_R_64F
#define POLYSOLVE_CUDSS_CSR_INDEX_TYPES CUDA_R_32I
#endif

namespace polysolve::linear
{
    class cuDSSSolver : public Solver
    {
    public:
        cuDSSSolver();
        ~cuDSSSolver();

        void analyze_pattern(const StiffnessMatrix &A, const int precond_num) override;
        void factorize(const StiffnessMatrix &A) override;
        void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;

        std::string name() const override { return "cuDSS"; }

    private:
        void free_device_memory();

        double pattern_analysis_time, factorization_time, solve_time;
        double reordering_time, symbolic_time;

        cudssHandle_t cudss_handle = nullptr;
        cudssConfig_t config = nullptr;
        cudssData_t solverData = nullptr;

        cudssMatrix_t MatrixA = nullptr;
        cudssMatrix_t MatrixX = nullptr;
        cudssMatrix_t MatrixB = nullptr;

        int m_nrows = 0;
        int m_ncols = 0;
        int m_nnz = 0;
        std::vector<int> m_row_offsets, m_column_indices;
        bool m_factorized = false;
        bool m_symmetric = true; // LDL^T if true, LU otherwise
        int m_perturbed_pivots = 0;
        Eigen::SparseMatrix<double, Eigen::RowMajor, int> m_perturbed_matrix; // empty without perturbed pivots

        int *d_csrRowOffsets = nullptr;
        int *d_csrColIndices = nullptr;
        double *d_csrValues = nullptr;
        double *d_x = nullptr;
        double *d_b = nullptr;
    };
} // namespace polysolve::linear
