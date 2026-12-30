#include "cuDSS.hpp"
#include "Symmetry.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <string>

#include <spdlog/spdlog.h>

#ifndef CHECK_CUDA
#define CHECK_CUDA(func)                                                     \
    {                                                                        \
        cudaError_t status = (func);                                         \
        if (status != cudaSuccess)                                           \
        {                                                                    \
            std::cerr << "CUDA Error: " << cudaGetErrorString(status)        \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            throw std::runtime_error("CUDA Error");                          \
        }                                                                    \
    }
#endif

#ifndef CHECK_CUDSS
#define CHECK_CUDSS(func)                                                    \
    {                                                                        \
        cudssStatus_t status = (func);                                       \
        if (status != CUDSS_STATUS_SUCCESS)                                  \
        {                                                                    \
            std::cerr << "cuDSS Error Code: " << status                      \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            throw std::runtime_error("cuDSS Error");                         \
        }                                                                    \
    }
#endif

namespace polysolve::linear
{

    namespace
    {
        using clock = std::chrono::steady_clock;

        Eigen::SparseMatrix<double, Eigen::RowMajor, int> compressed_csr(const StiffnessMatrix &A)
        {
            if (A.rows() <= 0 || A.rows() != A.cols()
                || A.rows() > std::numeric_limits<int>::max()
                || A.nonZeros() > std::numeric_limits<int>::max())
                throw std::invalid_argument("[cuDSS] Expected a nonempty square matrix with 32-bit CSR indices.");
            Eigen::SparseMatrix<double, Eigen::RowMajor, int> result = A;
            result.makeCompressed();
            if (!result.coeffs().allFinite())
                throw std::invalid_argument("[cuDSS] Matrix coefficients must be finite.");
            return result;
        }

        // Up to round-off, which assembly leaves in the off-diagonal pairs.
        bool is_symmetric(const Eigen::SparseMatrix<double, Eigen::RowMajor, int> &A)
        {
            return detail::is_symmetric(A, 1e-12);
        }

        double elapsed_seconds(const std::chrono::time_point<clock> &begin)
        {
            return std::chrono::duration<double>(clock::now() - begin).count();
        }
    } // namespace

    cuDSSSolver::cuDSSSolver()
    {
        CHECK_CUDSS(cudssCreate(&cudss_handle));
    }

    cuDSSSolver::~cuDSSSolver()
    {
        free_device_memory();
        if (cudss_handle)
        {
            CHECK_CUDSS(cudssDestroy(cudss_handle));
            cudss_handle = nullptr;
        }
    }

    void cuDSSSolver::free_device_memory()
    {
        m_factorized = false;
        if (MatrixA)
        {
            CHECK_CUDSS(cudssMatrixDestroy(MatrixA));
            MatrixA = nullptr;
        }
        if (MatrixX)
        {
            CHECK_CUDSS(cudssMatrixDestroy(MatrixX));
            MatrixX = nullptr;
        }
        if (MatrixB)
        {
            CHECK_CUDSS(cudssMatrixDestroy(MatrixB));
            MatrixB = nullptr;
        }
        if (solverData)
        {
            CHECK_CUDSS(cudssDataDestroy(cudss_handle, solverData));
            solverData = nullptr;
        }
        if (config)
        {
            CHECK_CUDSS(cudssConfigDestroy(config));
            config = nullptr;
        }

        if (d_csrRowOffsets)
        {
            CHECK_CUDA(cudaFree(d_csrRowOffsets));
            d_csrRowOffsets = nullptr;
        }
        if (d_csrColIndices)
        {
            CHECK_CUDA(cudaFree(d_csrColIndices));
            d_csrColIndices = nullptr;
        }
        if (d_csrValues)
        {
            CHECK_CUDA(cudaFree(d_csrValues));
            d_csrValues = nullptr;
        }
        if (d_x)
        {
            CHECK_CUDA(cudaFree(d_x));
            d_x = nullptr;
        }
        if (d_b)
        {
            CHECK_CUDA(cudaFree(d_b));
            d_b = nullptr;
        }
    }

    void cuDSSSolver::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        m_factorized = false;
        const auto csr = compressed_csr(A);
        free_device_memory();
        m_symmetric = is_symmetric(csr);

        {
            auto phase_begin = clock::now();
            CHECK_CUDSS(cudssConfigCreate(&config));
            CHECK_CUDSS(cudssDataCreate(cudss_handle, &solverData));
            SPDLOG_TRACE("[cuDSS] [create_solver_objects] [{:.6f}]", elapsed_seconds(phase_begin));
        }

        {
            auto phase_begin = clock::now();
            m_nrows = csr.rows();
            m_ncols = csr.cols();
            m_nnz = csr.nonZeros();
            m_row_offsets.assign(csr.outerIndexPtr(), csr.outerIndexPtr() + m_nrows + 1);
            m_column_indices.assign(csr.innerIndexPtr(), csr.innerIndexPtr() + m_nnz);

            CHECK_CUDA(cudaMalloc(&d_csrRowOffsets, (m_nrows + 1) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_csrColIndices, m_nnz * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_csrValues, m_nnz * sizeof(double)));

            CHECK_CUDA(cudaMemcpy(d_csrRowOffsets, csr.outerIndexPtr(), (m_nrows + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_csrColIndices, csr.innerIndexPtr(), m_nnz * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_csrValues, csr.valuePtr(), m_nnz * sizeof(double), cudaMemcpyHostToDevice));

            CHECK_CUDSS(cudssMatrixCreateCsr(
                &MatrixA, m_nrows, m_ncols, m_nnz,
                d_csrRowOffsets, nullptr, d_csrColIndices, d_csrValues,
                POLYSOLVE_CUDSS_CSR_INDEX_TYPES, POLYSOLVE_CUDSS_R_64F,
                m_symmetric ? CUDSS_MTYPE_SYMMETRIC : CUDSS_MTYPE_GENERAL,
                CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));

            CHECK_CUDA(cudaDeviceSynchronize());
            SPDLOG_TRACE("[cuDSS] [copy_sparse_matrix] [{:.6f}]", elapsed_seconds(phase_begin));
        }

        {
            auto phase_begin = clock::now();

            CHECK_CUDSS(cudssExecute(cudss_handle, CUDSS_PHASE_REORDERING, config, solverData,
                                     MatrixA, nullptr, nullptr));
            CHECK_CUDSS(cudssExecute(cudss_handle, CUDSS_PHASE_SYMBOLIC_FACTORIZATION, config, solverData,
                                     MatrixA, nullptr, nullptr));
            CHECK_CUDA(cudaDeviceSynchronize());

            SPDLOG_TRACE("[cuDSS] [pattern_analysis] [{:.6f}]", elapsed_seconds(phase_begin));
        }
    }

    void cuDSSSolver::factorize(const StiffnessMatrix &A)
    {
        m_factorized = false;
        if (!MatrixA)
            throw std::logic_error("[cuDSS] Call analyze_pattern before factorize.");
        const auto csr = compressed_csr(A);
        if (csr.rows() != m_nrows || csr.cols() != m_ncols || csr.nonZeros() != m_nnz
            || !std::equal(m_row_offsets.begin(), m_row_offsets.end(), csr.outerIndexPtr())
            || !std::equal(m_column_indices.begin(), m_column_indices.end(), csr.innerIndexPtr()))
            throw std::invalid_argument("[cuDSS] Sparsity pattern changed; call analyze_pattern again.");
        if (m_symmetric != is_symmetric(csr))
            analyze_pattern(A, 0); // same pattern, different numerical matrix type
        auto phase_begin = clock::now();
        CHECK_CUDA(cudaMemcpy(d_csrValues, csr.valuePtr(), m_nnz * sizeof(double), cudaMemcpyHostToDevice));

        // cuDSS replaces pivots below an absolute threshold (1e-13), which would alter
        // every pivot of a matrix with small entries.
        const double max_entry = csr.nonZeros() > 0 ? csr.coeffs().abs().maxCoeff() : 0.0;
        double pivot_epsilon = 1e-13;
        if (max_entry > 0 && max_entry < 1)
            pivot_epsilon *= max_entry;
        CHECK_CUDSS(cudssConfigSet(config, CUDSS_CONFIG_PIVOT_EPSILON, &pivot_epsilon, sizeof(pivot_epsilon)));

        CHECK_CUDSS(cudssExecute(cudss_handle, CUDSS_PHASE_FACTORIZATION, config, solverData,
                                 MatrixA, nullptr, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        // The status above only covers the host side. Numerical failures are reported here.
        int info = 0;
        m_perturbed_pivots = 0;
        size_t written = 0;
        CHECK_CUDSS(cudssDataGet(cudss_handle, solverData, CUDSS_DATA_INFO, &info, sizeof(info), &written));
        CHECK_CUDSS(cudssDataGet(cudss_handle, solverData, CUDSS_DATA_NPIVOTS, &m_perturbed_pivots, sizeof(m_perturbed_pivots), &written));
        if (info != 0)
            throw std::runtime_error("[cuDSS] Numerical factorization failed (info " + std::to_string(info) + ").");
        // Pivots are perturbed in most saddle point problems (zero diagonal block). It leaves a relative
        // residual of about 1e-3, which a few refinement steps bring to round-off. It also hides a
        // singular matrix, so solve() checks its result then.
        int refinement_steps = m_perturbed_pivots != 0 ? 5 : 0;
        CHECK_CUDSS(cudssConfigSet(config, CUDSS_CONFIG_IR_N_STEPS, &refinement_steps, sizeof(refinement_steps)));
        if (m_perturbed_pivots != 0)
            m_perturbed_matrix = csr;
        else
            m_perturbed_matrix.resize(0, 0);
        m_factorized = true;
        SPDLOG_TRACE("[cuDSS] [numerical_factorization] [{:.6f}]", elapsed_seconds(phase_begin));
    }

    void cuDSSSolver::solve(const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        if (!m_factorized)
            throw std::logic_error("[cuDSS] A successful factorization is required before solve.");
        if (b.size() != m_nrows || x.size() != m_ncols)
            throw std::invalid_argument("[cuDSS] RHS and solution dimensions do not match the matrix.");
        {
            auto phase_begin = clock::now();
            if (d_x == nullptr || d_b == nullptr)
            {
                CHECK_CUDA(cudaMalloc(&d_x, m_nrows * sizeof(double)));
                CHECK_CUDA(cudaMalloc(&d_b, m_nrows * sizeof(double)));

                CHECK_CUDSS(cudssMatrixCreateDn(
                    &MatrixX, m_nrows, 1, m_nrows,
                    d_x, POLYSOLVE_CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR));

                CHECK_CUDSS(cudssMatrixCreateDn(
                    &MatrixB, m_nrows, 1, m_nrows,
                    d_b, POLYSOLVE_CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR));
            }

            CHECK_CUDA(cudaMemcpy(d_b, b.data(), m_nrows * sizeof(double), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, x.data(), m_nrows * sizeof(double), cudaMemcpyHostToDevice));

            CHECK_CUDA(cudaDeviceSynchronize());
            SPDLOG_TRACE("[cuDSS] [copy_vectors] [{:.6f}]", elapsed_seconds(phase_begin));
        }

        {
            auto phase_begin = clock::now();
            CHECK_CUDSS(cudssExecute(cudss_handle, CUDSS_PHASE_SOLVE, config, solverData,
                                     MatrixA, MatrixX, MatrixB));
            CHECK_CUDA(cudaDeviceSynchronize());
            SPDLOG_TRACE("[cuDSS] [solve] [{:.6f}]", elapsed_seconds(phase_begin));
        }

        CHECK_CUDA(cudaMemcpy(x.data(), d_x, m_nrows * sizeof(double), cudaMemcpyDeviceToHost));
        if (!x.allFinite())
            throw std::runtime_error("[cuDSS] Solve returned non-finite values.");
        if (m_perturbed_pivots != 0)
        {
            const double residual = (m_perturbed_matrix * x - b).norm();
            if (!(residual <= 1e-3 * b.norm()))
                throw std::runtime_error("[cuDSS] Numerically singular matrix: " + std::to_string(m_perturbed_pivots)
                                         + " perturbed pivots, residual " + std::to_string(residual) + ".");
        }
    }
} // namespace polysolve::linear
