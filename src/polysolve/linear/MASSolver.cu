#include "MASSolver.hpp"

#include <Eigen/Core>
#include <spdlog/spdlog.h>

#include <cub/cub.cuh>

#include <cuda/algorithm>
#include <cuda/devices>
#include <cuda/stream>
#include <cuda/memory_pool>
#include <cuda/std/cmath>
#include <cuda/std/span>
#include <cuda/std/optional>
#include <cuda/std/limits>

#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include <polysolve/linear/mas_utils/BSRAdjacency.hpp>
#include <polysolve/linear/mas_utils/BSRMatrix.hpp>
#include <polysolve/linear/mas_utils/CuSparseWrapper.hpp>
#include <polysolve/linear/mas_utils/CudaUtils.cuh>
#include <polysolve/linear/mas_utils/InnerProduct.hpp>
#include <polysolve/linear/mas_utils/MASPreconditioner.hpp>
#include <polysolve/linear/mas_utils/GraphPartition.hpp>

namespace polysolve::linear
{

    using namespace mas;

    namespace
    {
        using clock = std::chrono::steady_clock;

        [[maybe_unused]] double elapsed_seconds(const std::chrono::time_point<clock> &begin)
        {
            return std::chrono::duration<double>(clock::now() - begin).count();
        }

        /// Device scalar division num / denom. Small nonzero inner products
        /// remain valid at small RHS scales. A zero denominator gives a zero
        /// update: it appears by round-off after convergence, and stopping is
        /// decided on the true residual, so it cannot hide a breakdown.
        void scalar_division(
            ctd::span<const double> num,
            ctd::span<const double> denom,
            ctd::span<double> out,
            CudaRuntime rt)
        {
            auto op = [num, denom, out] __device__(int) {
                out[0] = denom[0] != 0 ? num[0] / denom[0] : 0.0;
            };
            cub::DeviceFor::Bulk(1, op, rt.stream.get());
        }

        /// Compute alpha * x + beta * y.
        /// @params h_alpha Host alpha.
        /// @params d_alpha Device alpha. nullptr implies 1.0.
        /// @params h_beta Host beta.
        /// @params d_beta Device beta. nullptr implies 1.0.
        /// @params x Device vector x.
        /// @params y Device vector y and the output.
        /// @params rt Cuda runtime.
        void axpby(
            double h_alpha,
            const double *d_alpha,
            double h_beta,
            const double *d_beta,
            ctd::span<const double> x,
            ctd::span<double> y,
            CudaRuntime rt)
        {
            auto op = [h_alpha, d_alpha, h_beta, d_beta, x, y] __device__(int idx) {
                double alpha = h_alpha * ((d_alpha == nullptr) ? 1.0 : *d_alpha);
                double beta = h_beta * ((d_beta == nullptr) ? 1.0 : *d_beta);
                y[idx] = alpha * x[idx] + beta * y[idx];
            };
            cub::DeviceFor::Bulk(x.size(), op, rt.stream.get());
        }

        /// @brief Build CSR row ptr style parition offset.
        /// Suppose all nodes are sorted by partition id, partition offset layout is:
        /// | partition 0 start | parition 1 start | ... |
        std::vector<int> build_part_offsets(ctd::span<const int> part_id, int part_num)
        {
            std::vector<int> offsets(part_num + 1, 0);
            for (int old_id = 0; old_id < part_id.size(); ++old_id)
            {
                offsets[part_id[old_id] + 1] += 1;
            }
            for (int part = 0; part < part_num; ++part)
            {
                offsets[part + 1] += offsets[part];
            }
            return offsets;
        }

        /// @brief Build permutation based such that all nodes are sorted by parition.
        std::vector<int> build_permutation(
            const std::vector<int> &part_id,
            const std::vector<int> &offsets)
        {
            std::vector<int> next = offsets;
            std::vector<int> permutation(part_id.size(), 0);
            for (int old_id = 0; old_id < part_id.size(); ++old_id)
            {
                int part = part_id[old_id];
                permutation[old_id] = next[part];
                next[part] += 1;
            }
            return permutation;
        }

        void permute_vector(
            ctd::span<const double> input,
            ctd::span<double> output,
            ctd::span<const int> block_map,
            int block_dim,
            CudaRuntime rt)
        {
            auto op = [input, output, block_map, block_dim] __device__(int idx) {
                int block_id = idx / block_dim;
                int comp = idx % block_dim;
                int mapped = block_map[block_id];
                output[idx] = input[mapped * block_dim + comp];
            };
            cub::DeviceFor::Bulk(output.size(), op, rt.stream.get());
        }

    } // namespace

    class MASSolver::MASSolverImpl
    {
    public:
        int block_dim_ = 1; ///< BSR block dim.
        int max_iter_ = 5000;
        int true_residual_period_ = 4;
        double abs_tol_ = 1e-8;
        double rel_tol_ = 1e-5;
        bool lazy_partitioning_ = false;
        bool use_preconditioned_residual_norm_ = false;

        int dim_ = 0;          ///< Input matrix A dim.
        int permuted_dim_ = 0; ///< Dim with block padding.
        int iterations_ = 0;
        double residual_norm_ = 0.0;
        MASSolverStatus status_ = MASSolverStatus::Running;

        // == IMPORTANT ==
        // You must declare cu::stream and memory_pool before any device storage!
        // Else stream and mem pool will be destroyed before cuda::buffer, causing segfault.
        ctd::optional<cu::device_ref> default_device_;
        ctd::optional<cu::stream> default_stream_;
        ctd::optional<cu::device_memory_pool> default_mem_pool_;
        CuSparseHandle cusparse_handle_;

        BSRMatrix A_;
        MASPreconditioner mas_precond_;
        std::vector<int> permutation_;     ///< Permutation from graph partition.
        std::vector<int> inv_permutation_; ///< Permutation from graph partition.
        std::vector<int> part_offsets_;    ///< Partition offsets for sorted blocks.
        CuSparseBSR sparse_A_;             ///< CuSparse handle of A.
        Buf<int> d_permutation_;           ///< Permutation from graph partition.
        Buf<int> d_inv_permutation_;       ///< Permutation from graph partition.
        Buf<char> spmv_workspace_;         ///< CuSparse temp.

        // PCG variables.

        Buf<double> x_;
        Buf<double> b_;
        Buf<double> r_;
        Buf<double> p_;
        Buf<double> z_;
        Buf<double> Ap_;
        Buf<char> reduction_storage_;
        Buf<double> scalar_rz_;
        Buf<double> scalar_pAp_;
        Buf<double> scalar_alpha_;
        Buf<double> scalar_beta_;
        Buf<double> scalar_rz_old_;
        Buf<double> scalar_rr_;

    public:
        MASSolverImpl()
        {
            if (cu::devices.size() == 0)
            {
                throw std::runtime_error("No Nvidia GPU!!");
            }

            default_device_.emplace(cu::devices[0]);
            default_stream_.emplace(*default_device_);
            default_mem_pool_.emplace(*default_device_);
        }

        void set_parameters(const json &params)
        {
            if (params.contains("max_iter"))
                max_iter_ = params["max_iter"];
            if (params.contains("relative_tolerance"))
                rel_tol_ = params["relative_tolerance"];
            if (params.contains("absolute_tolerance"))
                abs_tol_ = params["absolute_tolerance"];
            if (params.contains("lazy_partitioning"))
                lazy_partitioning_ = params["lazy_partitioning"];
            if (params.contains("use_preconditioned_residual_norm"))
                use_preconditioned_residual_norm_ = params["use_preconditioned_residual_norm"];
        }

        void set_block_size(int block_size)
        {
            block_dim_ = block_size;
        }

        void get_info(json &params) const
        {
            params["solver_iter"] = iterations_;
            params["solver_error"] = residual_norm_;
            params["solver_status"] = mas_status_to_string(status_);
        }

        void analyze_pattern(const StiffnessMatrix &, const int) {}

        void build_partition_and_perm(BSRAdjacency &adj)
        {
            int part_num = 0;
            std::vector<int> part_id;
            graph_partition(
                adj.row_ptr,
                adj.cols,
                adj.weights,
                32,
                part_num,
                part_id);

            part_offsets_ = build_part_offsets(part_id, part_num);
            permutation_ = build_permutation(part_id, part_offsets_);
            inv_permutation_.resize(permutation_.size());
            for (int old_id = 0; old_id < permutation_.size(); ++old_id)
            {
                inv_permutation_[permutation_[old_id]] = old_id;
            }
        }

        // Allocate cusparse workspace buffer.
        void setup_cusparse(CudaRuntime rt)
        {
            sparse_A_ = CuSparseBSR(A_.view());

            double alpha = 1.0;
            double beta = 0.0;
            CuSparseConstVec x_desc(*x_);
            CuSparseVec y_desc(*Ap_);
            size_t workspace_size = 0;

            check_cusparse(cusparseSetStream(cusparse_handle_.raw, rt.stream.get()));
            check_cusparse(cusparseSpMV_bufferSize(
                cusparse_handle_.raw,
                CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha,
                sparse_A_.raw,
                x_desc.raw,
                &beta,
                y_desc.raw,
                CUDA_R_64F,
                CUSPARSE_SPMV_ALG_DEFAULT,
                &workspace_size));

            spmv_workspace_ = safe_alloc<char>(workspace_size, rt, "cusparse_workspace");
        }

        void spmv(ctd::span<const double> x, ctd::span<double> y, CudaRuntime rt)
        {
            double alpha = 1.0;
            double beta = 0.0;
            CuSparseConstVec x_desc(x);
            CuSparseVec y_desc(y);

            check_cusparse(cusparseSetStream(cusparse_handle_.raw, rt.stream.get()));
            check_cusparse(cusparseSpMV(
                cusparse_handle_.raw,
                CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha,
                sparse_A_.raw,
                x_desc.raw,
                &beta,
                y_desc.raw,
                CUDA_R_64F,
                CUSPARSE_SPMV_ALG_DEFAULT,
                spmv_workspace_->data()));
        }

        void factorize(const StiffnessMatrix &A)
        {
            // A failed factorization must not leave the previous one (or a mix of both) usable.
            dim_ = 0;

            // Checked here because a reused partition skips the checks of BSRAdjacency.
            if (block_dim_ < 1 || block_dim_ > 3)
            {
                throw std::runtime_error("[MAS] MAS only supports block size 1, 2, or 3.");
            }
            if (A.rows() <= 0 || A.rows() != A.cols() || A.nonZeros() == 0)
            {
                throw std::runtime_error("[MAS] Factorization failed due to invalid A");
            }

            CudaRuntime rt{*default_stream_, default_mem_pool_->as_ref()};
            auto total_begin = clock::now();
            int block_n = div_round_up(A.rows(), block_dim_);

            // We do:
            // 1. K-way graph parition.
            // 2. Build permutation based on partition.
            // 3. Initialize MAS preconditioner.
            // 4. Allocates buffer for PCG loop.

            bool rebuild_partition =
                !lazy_partitioning_ || permutation_.size() != block_n || part_offsets_.empty();
            if (rebuild_partition)
            {
                // Build adjacency for graph partition.
                auto phase_begin = clock::now();
                BSRAdjacency adj{A, block_dim_, rt};
                SPDLOG_TRACE("[MAS] [factorize_topology_adj] [{:.6f}]", elapsed_seconds(phase_begin));

                // Sort nodes based on parition.
                phase_begin = clock::now();
                build_partition_and_perm(adj);
                SPDLOG_TRACE("[MAS] [factorize_graph_partition] [{:.6f}]", elapsed_seconds(phase_begin));
            }
            else
            {
                SPDLOG_TRACE("[MAS] [factorize_reuse_partition] [0.000000]");
            }

            // Build new sorted BSR matrix for MAS initialization.
            auto phase_begin = clock::now();
            A_ = BSRMatrix{
                A,
                block_dim_,
                ctd::span<const int>(permutation_.data(), permutation_.size()),
                rt};
            SPDLOG_TRACE("[MAS] [factorize_permuted_bsr] [{:.6f}]", elapsed_seconds(phase_begin));

            BSRView view = A_.view();
            permuted_dim_ = view.block_dim * view.dim;

            // Initialize MAS.
            phase_begin = clock::now();
            mas_precond_.factorize(
                A_,
                ctd::span<const int>(part_offsets_.data(), part_offsets_.size()),
                rt);
            rt.stream.sync();
            SPDLOG_TRACE("[MAS] [factorize_mas] [{:.6f}]", elapsed_seconds(phase_begin));

            // Copy permutation to device.
            phase_begin = clock::now();
            d_permutation_ = safe_alloc<int>(permutation_.size(), rt, "device_buffers permutation");
            d_inv_permutation_ = safe_alloc<int>(inv_permutation_.size(), rt, "device_buffers inv_permutation");
            cu::copy_bytes(rt.stream, permutation_, *d_permutation_);
            cu::copy_bytes(rt.stream, inv_permutation_, *d_inv_permutation_);

            x_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers x");
            b_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers b");
            r_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers r");
            p_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers p");
            z_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers z");
            Ap_ = safe_alloc<double>(permuted_dim_, rt, "device_buffers Ap");

            scalar_rz_ = safe_alloc<double>(1, rt, "device_buffers scalar_rz");
            scalar_pAp_ = safe_alloc<double>(1, rt, "device_buffers scalar_pAp");
            scalar_alpha_ = safe_alloc<double>(1, rt, "device_buffers scalar_alpha");
            scalar_beta_ = safe_alloc<double>(1, rt, "device_buffers scalar_beta");
            scalar_rz_old_ = safe_alloc<double>(1, rt, "device_buffers scalar_rz_old");
            scalar_rr_ = safe_alloc<double>(1, rt, "device_buffers scalar_rr");
            rt.stream.sync();
            SPDLOG_TRACE("[MAS] [factorize_device_buffers] [{:.6f}]", elapsed_seconds(phase_begin));

            // Allocates buffers for CuSparse.
            phase_begin = clock::now();
            setup_cusparse(rt);
            rt.stream.sync();
            SPDLOG_TRACE("[MAS] [factorize_cusparse] [{:.6f}]", elapsed_seconds(phase_begin));
            SPDLOG_TRACE("[MAS] [factorize_total] [{:.6f}]", elapsed_seconds(total_begin));

            dim_ = A.rows();
        }

        void solve(const Eigen::Ref<const Eigen::VectorXd> b, Eigen::Ref<Eigen::VectorXd> x)
        {
            status_ = MASSolverStatus::Running;
            iterations_ = 0;
            residual_norm_ = 0;

            if (b.size() != x.size() || !check_buffer_size(b.size()))
            {
                throw std::runtime_error("[MAS] Size mismatch. Did you forget to call factorize?");
            }

            CudaRuntime rt{*default_stream_, default_mem_pool_->as_ref()};

            cu::copy_bytes(
                rt.stream,
                ctd::span<const double>(b.data(), dim_),
                ctd::span<double>(r_->data(), dim_));
            cu::fill_bytes(
                rt.stream, ctd::span<double>(r_->data() + dim_, permuted_dim_ - dim_), 0);
            permute_vector(*r_, *b_, *d_inv_permutation_, A_.view().block_dim, rt);

            // Apply the same original-to-partitioned permutation as the RHS,
            // with zero values for any padded components of the trailing block.
            cu::copy_bytes(
                rt.stream,
                ctd::span<const double>(x.data(), dim_),
                ctd::span<double>(r_->data(), dim_));
            cu::fill_bytes(
                rt.stream, ctd::span<double>(r_->data() + dim_, permuted_dim_ - dim_), 0);
            permute_vector(*r_, *x_, *d_inv_permutation_, A_.view().block_dim, rt);

            // For b = 0 the relative tolerance is 0, but the zero guess is the solution.
            pcg_solve(rt, x.allFinite() && (b.array() != 0).any());

            permute_vector(*x_, *r_, *d_permutation_, A_.view().block_dim, rt);

            cu::copy_bytes(
                rt.stream,
                ctd::span<const double>(r_->data(), dim_),
                ctd::span<double>(x.data(), dim_));
            rt.stream.sync();
        }

        bool check_buffer_size(int n) const
        {
            if (n <= 0 || mas_precond_.empty() || !x_ || !b_ || !r_ || !p_ || !z_ || !Ap_
                || !scalar_rz_ || !scalar_pAp_ || !scalar_alpha_ || !scalar_beta_
                || !scalar_rz_old_ || !scalar_rr_)
            {
                return false;
            }

            BSRView view = A_.view();
            int block_n = (n + view.block_dim - 1) / view.block_dim;
            int block_size = view.block_dim * view.block_dim;

            if (n != dim_ || block_n != view.dim)
            {
                return false;
            }

            if (view.rows.size() != (view.dim + 1)
                || view.cols.size() != view.non_zeros
                || view.vals.size() != size_t(block_size) * view.non_zeros)
            {
                return false;
            }

            if (!d_permutation_ || !d_inv_permutation_ || sparse_A_.raw == nullptr || !spmv_workspace_
                || x_->size() != permuted_dim_
                || b_->size() != permuted_dim_
                || r_->size() != permuted_dim_
                || p_->size() != permuted_dim_
                || z_->size() != permuted_dim_
                || Ap_->size() != permuted_dim_)
            {
                return false;
            }

            if (scalar_rz_->size() < 1
                || scalar_pAp_->size() < 1
                || scalar_alpha_->size() < 1
                || scalar_beta_->size() < 1
                || scalar_rz_old_->size() < 1
                || scalar_rr_->size() < 1)
            {
                return false;
            }

            return true;
        }

        void apply_preconditioner(
            ctd::span<const double> r,
            ctd::span<double> z,
            CudaRuntime rt)
        {
            mas_precond_.apply(r, z, rt);
        }

        /// https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf
        void pcg_solve(CudaRuntime rt, bool use_initial_guess)
        {
            if (!use_initial_guess)
                cu::fill_bytes(rt.stream, *x_, 0);

            // The relative tolerance is with respect to the right-hand side, not to the residual
            // of the initial guess, which can be arbitrarily larger (or smaller).
            if (use_preconditioned_residual_norm_)
            {
                apply_preconditioner(*b_, *z_, rt);
                inner_product(*b_, *z_, *scalar_rr_, rt);
            }
            else
                inner_product(*b_, *b_, *scalar_rr_, rt);
            const double reference_squared_norm = device2host(scalar_rr_->data(), rt);

            // Compute initial residual r = b-Ax.
            spmv(*x_, *r_, rt);
            axpby(1.0, nullptr, -1.0, nullptr, *b_, *r_, rt);

            // Compute z = M^-1 r.
            apply_preconditioner(*r_, *z_, rt);
            // Initial search direction p = z;
            cu::copy_bytes(rt.stream, *z_, *p_);

            // Compute rz = r^T M^-1 r.
            inner_product(*r_, *z_, *scalar_rz_, rt);
            const double rz0 = device2host(scalar_rz_->data(), rt);
            if (!ctd::isfinite(rz0) || rz0 < 0)
            {
                throw std::runtime_error("[MAS] Invalid initial residual.");
            }

            // Compute rr = r^T r.
            double rr0 = 0.0;
            if (!use_preconditioned_residual_norm_)
            {
                inner_product(*r_, *r_, *scalar_rr_, rt);
                rr0 = device2host(scalar_rr_->data(), rt);
            }

            const double initial_squared_norm = use_preconditioned_residual_norm_ ? rz0 : rr0;
            const auto check_convergence = [&](double squared_norm)
            {
                if (!ctd::isfinite(squared_norm) || squared_norm < 0)
                {
                    residual_norm_ = ctd::numeric_limits<double>::quiet_NaN();
                    throw std::runtime_error("[MAS] Invalid residual during PCG.");
                }
                residual_norm_ = ctd::sqrt(squared_norm);
                if (squared_norm <= abs_tol_ * abs_tol_)
                {
                    status_ = MASSolverStatus::ReachAbsoluteTolerance;
                    return true;
                }
                if (squared_norm <= rel_tol_ * rel_tol_ * reference_squared_norm)
                {
                    status_ = MASSolverStatus::ReachRelativeTolerance;
                    return true;
                }
                return false;
            };

            // This also initializes diagnostics for a zero iteration budget.
            if (check_convergence(initial_squared_norm))
                return;

            // debug logging
            auto iter_window_begin = clock::now();
            for (int k = 1; k <= max_iter_; ++k)
            {
                // Compute Ap = A p.
                spmv(*p_, *Ap_, rt);
                // Compute pAp = p^T * A * p.
                inner_product(*p_, *Ap_, *scalar_pAp_, rt);
                // Compute alpha = (r M^-1 r) / (p^T A p).
                scalar_division(*scalar_rz_, *scalar_pAp_, *scalar_alpha_, rt);
                // Compute x = x + alpha p.
                axpby(1.0, scalar_alpha_->data(), 1.0, nullptr, *p_, *x_, rt);

                const bool check_this_iteration = k % 10 == 0 || k == max_iter_;
                // Compute residual b-Ax directly.
                // Always use the true residual when making a stopping decision.
                if (k % true_residual_period_ == 0 || check_this_iteration)
                {
                    spmv(*x_, *r_, rt);
                    axpby(1.0, nullptr, -1.0, nullptr, *b_, *r_, rt);
                }
                // Compute residual update using r' = r - alpha A p.
                // This saves one spmv but accumulates floating point error overtime.
                else
                {
                    axpby(-1.0, scalar_alpha_->data(), 1.0, nullptr, *Ap_, *r_, rt);
                }

                // Compute z = M^-1 r.
                apply_preconditioner(*r_, *z_, rt);

                // Compute rz = r M^-1 r.
                cu::copy_bytes(rt.stream, *scalar_rz_, *scalar_rz_old_);
                inner_product(*r_, *z_, *scalar_rz_, rt);

                iterations_ = k;
                bool converged = false;

                // Retain the normal check cadence, but also check the final
                // iterate for budgets which are not multiples of ten.
                if (check_this_iteration)
                {
                    if (use_preconditioned_residual_norm_)
                        converged = check_convergence(device2host(scalar_rz_->data(), rt));
                    else
                    {
                        inner_product(*r_, *r_, *scalar_rr_, rt);
                        converged = check_convergence(device2host(scalar_rr_->data(), rt));
                    }
                }

                // debug logging
                if (k % 100 == 0)
                {
                    rt.stream.sync();
                    SPDLOG_TRACE(
                        "[MAS] [pcg_loop] [{:.6f}] [iter={}] [residual={:.6e}]",
                        elapsed_seconds(iter_window_begin),
                        k,
                        residual_norm_);
                    iter_window_begin = clock::now();
                }

                if (converged)
                {
                    break;
                }

                // Compute beta = rz / rz_old.
                scalar_division(*scalar_rz_, *scalar_rz_old_, *scalar_beta_, rt);
                // Compute direction update p' = M^-1 r + beta p.
                axpby(1.0, nullptr, 1.0, scalar_beta_->data(), *z_, *p_, rt);
            }

            if (status_ == MASSolverStatus::Running)
            {
                status_ = MASSolverStatus::ReachMaxIterations;
            }

            SPDLOG_TRACE(
                "[MAS] [pcg_loop] [{:.6f}] [iter={}] [residual={:.6e}]",
                elapsed_seconds(iter_window_begin),
                iterations_,
                residual_norm_);
        }
    };

    MASSolver::MASSolver()
        : impl_(std::make_unique<MASSolverImpl>())
    {
    }

    MASSolver::~MASSolver() = default;

    void MASSolver::set_parameters(const json &params)
    {
        const std::string solver_name = name();
        if (!params.contains(solver_name))
        {
            return;
        }

        impl_->set_parameters(params[solver_name]);
    }

    void MASSolver::set_block_size(int block_size)
    {
        impl_->set_block_size(block_size);
    }

    void MASSolver::get_info(json &params) const
    {
        impl_->get_info(params);
    }

    void MASSolver::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        impl_->analyze_pattern(A, precond_num);
    }

    void MASSolver::factorize(const StiffnessMatrix &A)
    {
        impl_->factorize(A);
    }

    void MASSolver::solve(const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        impl_->solve(b, x);
    }

    std::string MASSolver::name() const
    {
        return "MAS";
    }

} // namespace polysolve::linear
