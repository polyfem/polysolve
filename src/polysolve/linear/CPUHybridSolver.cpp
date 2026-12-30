
////////////////////////////////////////////////////////////////////////////////
#include "CPUHybridSolver.hpp"
////////////////////////////////////////////////////////////////////////////////

#include "hybrid_utils/DisjointSet.hpp"

#include <iostream>

#include <HYPRE_utilities.h>
#include <Eigen/SparseCholesky>

#if POLYSOLVE_WITH_ACCELERATE
#include <Eigen/AccelerateSupport>
#endif

#if POLYSOLVE_WITH_MKL
#include <Eigen/PardisoSupport>
#include <mkl.h>
#endif

#include <chrono>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <thread>

#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"

namespace polysolve::linear
{

    ////////////////////////////////////////////////////////////////////////////////
    namespace
    {
        using clock = std::chrono::steady_clock;

        double elapsed_seconds(const std::chrono::time_point<clock> &begin)
        {
            return std::chrono::duration<double>(clock::now() - begin).count();
        }
    } // namespace

    CPUHybridSolver::CPUHybridSolver()
    {
        const bool on_worker = mpi_utils::RankTeam::is_worker();

        // Ranks are threads of this process. The first solver constructed
        // starts them; the calling thread becomes rank 0 and drives.
        if (!on_worker && !mpi_utils::RankTeam::acquire())
        {
            throw std::runtime_error("CPUHybrid: the nano-mpi ranks are already driven by another thread; "
                                     "create and use hybrid solvers from that thread");
        }

        // hypre's state is per thread, so every rank sets up its own.
        if (!HYPRE_Initialized())
        {
            HYPRE_Initialize();
        }
        HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
        HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);

        // get MPI rank information
        MPI_Comm_rank(MPI_COMM_WORLD, &myid);
        MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

        // A worker's instance is made by run_worker_command, which sets its id.
        if (on_worker)
        {
            return;
        }

        Eigen::setNbThreads(1);
        spdlog::flush_on(spdlog::level::info);

        solver_id = next_id++;
        send_command(CMD_CREATE);
    }

    // Set solver parameters
    void CPUHybridSolver::set_parameters(const json &params)
    {
        if (myid == 0)
        {
            // An error past this point is on every rank, and ends the process: check the types here.
            if (params.contains("CPUHybrid"))
            {
                for (const auto &[key, value] : params["CPUHybrid"].items())
                {
                    const bool valid = key == "subdomain_factorization" ? value.is_string() : (value.is_number() || value.is_boolean());
                    if (!valid)
                        throw std::invalid_argument("[CPUHybrid] invalid value for " + key + ": " + value.dump());
                }
            }
            send_command(CMD_SET_PARAMETERS);
        }

        json shared_params;
        std::string json_str;
        int str_size = 0;

        if (myid == 0)
        {
            shared_params = params; // Use the incoming params on root
            json_str = shared_params.dump();
            str_size = static_cast<int>(json_str.size());
        }

        MPI_Bcast(&str_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (myid != 0)
        {
            json_str.resize(str_size);
        }

        MPI_Bcast(json_str.data(), str_size, MPI_CHAR, 0, MPI_COMM_WORLD);
        shared_params = json::parse(json_str);

        if (shared_params.contains("CPUHybrid"))
        {
            if (shared_params["CPUHybrid"].contains("max_iter"))
            {
                max_iter_ = shared_params["CPUHybrid"]["max_iter"];
            }
            if (shared_params["CPUHybrid"].contains("relative_tolerance"))
            {
                rel_conv_tol_ = shared_params["CPUHybrid"]["relative_tolerance"];
            }
            if (shared_params["CPUHybrid"].contains("absolute_tolerance"))
            {
                abs_conv_tol_ = shared_params["CPUHybrid"]["absolute_tolerance"];
            }
            if (shared_params["CPUHybrid"].contains("theta"))
            {
                theta = shared_params["CPUHybrid"]["theta"];
            }
            if (shared_params["CPUHybrid"].contains("decompose_subdomains"))
            {
                decompose_subdomains = shared_params["CPUHybrid"]["decompose_subdomains"];
            }
            if (shared_params["CPUHybrid"].contains("min_subdomain_size"))
            {
                min_subdomain_size = shared_params["CPUHybrid"]["min_subdomain_size"];
            }
            if (shared_params["CPUHybrid"].contains("max_subdomain_size"))
            {
                max_subdomain_size = shared_params["CPUHybrid"]["max_subdomain_size"];
            }
            if (shared_params["CPUHybrid"].contains("expand_subdomains"))
            {
                expand_subdomains = shared_params["CPUHybrid"]["expand_subdomains"];
            }
            if (shared_params["CPUHybrid"].contains("gmm_jump_threshold"))
            {
                gmm_jump_threshold = shared_params["CPUHybrid"]["gmm_jump_threshold"];
            }
            if (shared_params["CPUHybrid"].contains("gmm_tol"))
            {
                gmm_tol = shared_params["CPUHybrid"]["gmm_tol"];
            }
            if (shared_params["CPUHybrid"].contains("max_gmm_iterations"))
            {
                max_gmm_iterations = shared_params["CPUHybrid"]["max_gmm_iterations"];
            }
            if (shared_params["CPUHybrid"].contains("conditioning_threshold"))
            {
                conditioning_threshold = shared_params["CPUHybrid"]["conditioning_threshold"];
            }
            if (shared_params["CPUHybrid"].contains("additive_mode"))
            {
                additive_mode = shared_params["CPUHybrid"]["additive_mode"];
            }
            if (shared_params["CPUHybrid"].contains("reuse_factorization"))
            {
                reuse_factorization = shared_params["CPUHybrid"]["reuse_factorization"];
            }
            if (shared_params["CPUHybrid"].contains("reuse_max_iterations"))
            {
                reuse_max_iterations = shared_params["CPUHybrid"]["reuse_max_iterations"];
            }
            if (shared_params["CPUHybrid"].contains("parallel_subdomains"))
            {
                parallel_subdomains = shared_params["CPUHybrid"]["parallel_subdomains"];
            }
            if (shared_params["CPUHybrid"].contains("subdomain_factorization"))
            {
                subdomain_factorization = shared_params["CPUHybrid"]["subdomain_factorization"];
            }
        }
    }

    // Set block size for multigrid solvers
    void CPUHybridSolver::set_block_size(int block_size)
    {
        if (myid == 0)
        {
            send_command(CMD_SET_BLOCK_SIZE);
        }

        // Broadcast the block size itself, so worker ranks (which pass in a
        // dummy value from run_worker_command) end up with the root's value.
        MPI_Bcast(&block_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        dimension_ = block_size;
    }

    // Set the function (block) assigned to each row for multigrid solvers
    void CPUHybridSolver::set_block_mapping(const Eigen::VectorXi &block_mapping)
    {
        if (myid == 0)
        {
            send_command(CMD_SET_BLOCK_MAPPING);

            block_mapping_ = block_mapping;
        }

        // Broadcast the full (global) mapping to every rank; each rank keeps the
        // whole thing since the local row range ([starts[myid], ends[myid]]) is
        // only known once factorize() has partitioned the rows.
        int size = myid == 0 ? (int)block_mapping_.size() : 0;
        MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (myid != 0)
            block_mapping_.resize(size);

        if (size > 0)
            MPI_Bcast(block_mapping_.data(), size, MPI_INT, 0, MPI_COMM_WORLD);
    }

    void CPUHybridSolver::check_settings() const
    {
        if (myid != 0)
        {
            return;
        }
    }

    void CPUHybridSolver::get_info(json &params) const
    {
        params["num_iterations"] = num_iterations;
        params["final_res_norm"] = final_res_norm;
        params["num_subdomains"] = bad_indices_sets.size();
        size_t subdomain_dofs = 0;
        for (const auto &subdomain : bad_indices_sets)
            subdomain_dofs += subdomain.size();
        params["num_subdomain_dofs"] = subdomain_dofs;
        params["factorization_reused"] = solve_reused_;
        params["factorization_reuse_fallback"] = solve_refactorized_;
    }

    ////////////////////////////////////////////////////////////////////////////////

    void CPUHybridSolver::factorize(const StiffnessMatrix &Ain)
    {
        // The arrays are shared with the workers as they are, so they must be contiguous.
        if (myid == 0 && !Ain.isCompressed())
        {
            StiffnessMatrix compressed = Ain;
            compressed.makeCompressed();
            factorize(compressed);
            return;
        }
        if (myid == 0 && Ain.rows() == 0)
        {
            return; // nothing to factorize; solve() returns as well
        }

        if (myid == 0)
        {
            send_command(CMD_FACTORIZE);
        }

        check_settings();

        int rows, cols, nnz;
        if (myid == 0)
        {
            SPDLOG_TRACE("[{}] [start_solve] [0.000000] [num_procs={}] [problem_size={}]", name(), num_procs, Ain.rows());
            rows = Ain.rows();
            cols = Ain.cols();
            nnz = Ain.nonZeros();
        }

        MPI_Bcast(&rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&cols, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&nnz, 1, MPI_INT, 0, MPI_COMM_WORLD);

        partition_ranks(rows);

        MPI_Win A_win;
        double *values;
        int *inner_indices;
        int *outer_pointers;

        {
            auto phase_begin = clock::now();

            uint64_t val_bytes = nnz * sizeof(double);
            uint64_t inner_bytes = nnz * sizeof(int);
            uint64_t outer_bytes = (cols + 1) * sizeof(int);
            uint64_t total_bytes = myid == 0 ? val_bytes + inner_bytes + outer_bytes : 0;

            void *A_ptr;
            MPI_Win_allocate_shared(total_bytes, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &A_ptr, &A_win);

            if (myid != 0)
            {
                int disp_unit;
                MPI_Aint sz;
                MPI_Win_shared_query(A_win, 0, &sz, &disp_unit, &A_ptr);
            }

            values = (double *)A_ptr;
            inner_indices = (int *)((char *)A_ptr + val_bytes);
            outer_pointers = (int *)((char *)A_ptr + inner_bytes + val_bytes);

            MPI_Win_fence(0, A_win);

            if (myid == 0)
            {
                std::memcpy(values, Ain.valuePtr(), val_bytes);
                std::memcpy(inner_indices, Ain.innerIndexPtr(), inner_bytes);
                std::memcpy(outer_pointers, Ain.outerIndexPtr(), outer_bytes);
            }

            MPI_Win_fence(0, A_win);

            SPDLOG_TRACE("[{}] [create_shared_matrix_window] [{:.6f}]", name(), elapsed_seconds(phase_begin));
        }

        SharedSparseMatrix shared_A(rows, cols, nnz, outer_pointers, inner_indices, values);

        auto phase_begin = clock::now();

        // Keep the subdomains and their factorization from the previous matrix if allowed.
        // Rank 0 decides so that every rank takes the same branch.
        int reuse = 0;
        if (myid == 0)
            reuse = reuse_factorization > 0 && !bad_indices_sets.empty() && !reuse_stale_ && reuse_count_ < reuse_factorization && factorized_rows_ == rows;
        MPI_Bcast(&reuse, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (reuse)
        {
            ++reuse_count_;
            reusing_ = true;
            // The preconditioner applies the factorization to the residual of the current
            // matrix, so the rows of the subdomain dofs are refreshed.
            for (int i : bad_subdomain_assignments[myid])
                copy_bad_rows(i, shared_A);
            subdomain_barrier();
            SPDLOG_TRACE("[{}] [reuse_factorization] [{:.6f}] [reuse_count={}]", name(), elapsed_seconds(phase_begin), reuse_count_);
        }
        else
        {
            reuse_count_ = 0;
            reusing_ = false;
            reuse_stale_ = false;
            factorized_rows_ = rows;

            bad_indices_sets.clear();
            bad_indices_arrays.clear();
            select_bad_dofs(shared_A);

            if (myid == 0)
            {
                if (decompose_subdomains)
                {
                    filter_subdomains(shared_A);
                }

                if (expand_subdomains)
                {
                    expand_subdomains_to_strongly_connected(shared_A);
                }

                if (decompose_subdomains)
                {
                    decompose_subdomains_to_disjoint_subsets(shared_A);
                }
                else
                {
                    bad_indices_sets.emplace_back(all_bad_dofs.begin(), all_bad_dofs.end());
                }

                load_balance_subdomains();
            }

            share_bad_subdomains();
            factorize_submatrix(shared_A);

            SPDLOG_TRACE("[{}] [setup_problematic_dof_precond] [{:.6f}]", name(), elapsed_seconds(phase_begin));
        }

        if (has_matrix_)
        {
            HYPRE_IJMatrixDestroy(A);
            has_matrix_ = false;
            A = nullptr;
        }

        {
            auto phase_begin = clock::now();
            copy_matrix_to_hypre(shared_A);
            has_matrix_ = true;
            SPDLOG_TRACE("[{}] [copy_matrix_to_hypre] [{:.6f}]", name(), elapsed_seconds(phase_begin));
        }

        MPI_Win_free(&A_win);
    }

    ////////////////////////////////////////////////////////////////////////////////

    namespace
    {

        void eigen_to_hypre_par_vec(HYPRE_ParVector &par_x, HYPRE_IJVector &ij_x, const Eigen::VectorXd &x, int start_i, int end_i)
        {
            HYPRE_IJVectorSetValues(ij_x, end_i - start_i + 1, nullptr, x.data() + start_i);
            HYPRE_IJVectorAssemble(ij_x);
            HYPRE_IJVectorGetObject(ij_x, (void **)&par_x);
        }

        void hypre_vec_to_eigen(const HYPRE_IJVector &ij_x, Eigen::Ref<Eigen::VectorXd> x, int start_i, int end_i, int num_procs)
        {
            x.setZero();
            HYPRE_IJVectorGetValues(ij_x, end_i - start_i + 1, nullptr, x.data() + start_i);

            std::vector<int> recv_counts(num_procs);
            std::vector<int> displs(num_procs);

            int local_size = end_i - start_i + 1;
            MPI_Allgather(&local_size, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

            displs[0] = 0;
            for (int i = 1; i < num_procs; ++i)
            {
                displs[i] = displs[i - 1] + recv_counts[i - 1];
            }

            MPI_Allgatherv(x.data() + start_i, local_size, MPI_DOUBLE,
                           x.data(), recv_counts.data(), displs.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
        }

        void HypreBoomerAMG_SetDefaultOptions(HYPRE_Solver &amg_precond)
        {
            // AMG coarsening options:
            int coarsen_type = 10; // 10 = HMIS, 8 = PMIS, 6 = Falgout, 0 = CLJP
            int agg_levels = 1;    // number of aggressive coarsening levels
            double theta = 0.25;   // strength threshold: 0.25, 0.5, 0.8

            // AMG interpolation options:
            int interp_type = 6; // 6 = extended+i, 0 = classical
            int Pmax = 4;        // max number of elements per row in P

            // AMG relaxation options:
            int relax_type = 8;   // 8 = l1-GS, 6 = symm. GS, 3 = GS, 18 = l1-Jacobi
            int relax_sweeps = 1; // relaxation sweeps on each level

            // Additional options:
            int print_level = 0; // print AMG iterations? 1 = no, 2 = yes
            int max_levels = 25; // max number of levels in AMG hierarchy

            int min_coarse_size = 5;

            HYPRE_BoomerAMGSetCoarsenType(amg_precond, coarsen_type);
            HYPRE_BoomerAMGSetAggNumLevels(amg_precond, agg_levels);
            HYPRE_BoomerAMGSetRelaxType(amg_precond, relax_type);

            // relax_type = 88;
            HYPRE_BoomerAMGSetMinCoarseSize(amg_precond, min_coarse_size);
            // HYPRE_BoomerAMGSetCycleRelaxType(amg_precond, relax_type, 1);
            // HYPRE_BoomerAMGSetCycleRelaxType(amg_precond, relax_type, 2);
            HYPRE_BoomerAMGSetCycleRelaxType(amg_precond, relax_type, 3);
            // HYPRE_BoomerAMGSetDebugFlag(amg_precond, 1);
            // HYPRE_BoomerAMGSetNodal(amg_precond, 0);
            // HYPRE_BoomerAMGSetNodalDiag(amg_precond, 0);
            HYPRE_BoomerAMGSetNumSweeps(amg_precond, relax_sweeps);
            HYPRE_BoomerAMGSetStrongThreshold(amg_precond, theta);
            HYPRE_BoomerAMGSetInterpType(amg_precond, interp_type);
            HYPRE_BoomerAMGSetPMaxElmts(amg_precond, Pmax);
            // print_level = 3;
            HYPRE_BoomerAMGSetPrintLevel(amg_precond, print_level);
            HYPRE_BoomerAMGSetMaxLevels(amg_precond, max_levels);

            // Use as a preconditioner (one V-cycle, zero tolerance)
            HYPRE_BoomerAMGSetMaxIter(amg_precond, 1);
            HYPRE_BoomerAMGSetTol(amg_precond, 0.0);
        }

        void HypreBoomerAMG_SetElasticityOptions(HYPRE_Solver &amg_precond, int dim, double theta)
        {
            // Make sure the systems AMG options are set
            HYPRE_BoomerAMGSetNumFunctions(amg_precond, dim);

            // More robust options with respect to convergence
            HYPRE_BoomerAMGSetAggNumLevels(amg_precond, 0);
            HYPRE_BoomerAMGSetStrongThreshold(amg_precond, theta);
        }

    } // anonymous namespace

    ////////////////////////////////////////////////////////////////////////////////

    void CPUHybridSolver::solve(const Eigen::Ref<const VectorXd> rhs, Eigen::Ref<VectorXd> result)
    {
        if (myid == 0 && rhs.size() == 0)
        {
            return;
        }

        if (myid == 0)
        {
            check_block_mapping(block_mapping_, dimension_, rhs.size()); // before the workers wait for this rank
            send_command(CMD_SOLVE);
        }

        int problem_size = rhs.size();
        MPI_Bcast(&problem_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

        MPI_Win vec_win;
        void *vec_ptr;
        create_shared_vec(vec_win, vec_ptr, 3 * problem_size);
        SharedVector shared_vec((double *)vec_ptr, 3 * problem_size);

        shared_rhs.resize(my_size());
        shared_result.resize(my_size());
        z1.resize(my_size());
        z2.resize(my_size());
        z3.resize(my_size());
        r.resize(my_size());
        p.resize(my_size());
        buffer.resize(my_size());

        std::vector<int> displs(num_procs);
        std::vector<int> recv_counts(num_procs);

        for (int i = 0; i < num_procs; ++i)
        {
            int local_size = ends[i] - starts[i] + 1;
            recv_counts[i] = local_size;
            displs[i] = starts[i];
        }

        int local_size = my_size();
        MPI_Scatterv(
            rhs.data(),
            recv_counts.data(),
            displs.data(),
            MPI_DOUBLE,
            shared_rhs.data(),
            local_size,
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD);

        MPI_Scatterv(
            result.data(),
            recv_counts.data(),
            displs.data(),
            MPI_DOUBLE,
            shared_result.data(),
            local_size,
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD);

        HYPRE_ParVector par_b;
        HYPRE_ParVector par_x;
        init_hypre_vectors();

        /* AMG preconditioner */
        HYPRE_Solver precond;

        /* Now set up the AMG preconditioner and specify any parameters */
        {
            auto phase_begin = clock::now();
            HYPRE_BoomerAMGCreate(&precond);

            HypreBoomerAMG_SetDefaultOptions(precond);
            HYPRE_BoomerAMGSetStrongThreshold(precond, theta);
            if (dimension_ > 1)
            {
                HypreBoomerAMG_SetElasticityOptions(
                    precond,
                    dimension_,
                    theta);

                if (block_mapping_.size() > 0)
                {
                    // HYPRE_IJMatrixCreate for this rank used the global row range
                    // [starts[myid], ends[myid]], so dof_func must be the matching
                    // *local* slice of the (globally-indexed) mapping -- each rank
                    // only reports the function numbers for the rows it owns.
                    const int n_local = my_size();
                    HYPRE_Int *dof_func = hypre_CTAlloc(HYPRE_Int, n_local, HYPRE_MEMORY_HOST);
                    for (int i = 0; i < n_local; ++i)
                        dof_func[i] = block_mapping_[starts[myid] + i];
                    HYPRE_BoomerAMGSetDofFunc(precond, dof_func);
                }
            }

            MPI_Barrier(MPI_COMM_WORLD);

            HYPRE_IJVectorSetData(ij_b, shared_rhs.data());
            HYPRE_IJVectorAssemble(ij_b);
            HYPRE_IJVectorGetObject(ij_b, (void **)&par_b);

            HYPRE_IJVectorSetData(ij_x, shared_result.data());
            HYPRE_IJVectorAssemble(ij_x);
            HYPRE_IJVectorGetObject(ij_x, (void **)&par_x);

            HYPRE_BoomerAMGSetup(precond, parcsr_A, par_b, par_x);
            SPDLOG_TRACE("[{}] [amg_setup] [{:.6f}]", name(), elapsed_seconds(phase_begin));
        }

        /* Now setup and solve! */
        {
            auto phase_begin = clock::now();

            solve_reused_ = reusing_;
            solve_refactorized_ = false;
            const int cap = reusing_ && reuse_max_iterations > 0 ? std::min(reuse_max_iterations, max_iter_) : max_iter_;
            bool converged = pcg_solve(shared_rhs, shared_result, par_b, par_x, precond, shared_vec, vec_win, cap);
            int total_iterations = num_iterations;
            if (reusing_ && !converged)
            {
                // The reused factorization is too far from the current matrix: factorize the
                // same subdomains from the current rows and continue from the current iterate.
                auto fallback_begin = clock::now();
                refactorize_from_rows();
                solve_refactorized_ = true;
                SPDLOG_TRACE("[{}] [reuse_fallback] [{:.6f}] [pcg_iters={}]", name(), elapsed_seconds(fallback_begin), total_iterations);
                converged = pcg_solve(shared_rhs, shared_result, par_b, par_x, precond, shared_vec, vec_win, max_iter_);
                total_iterations += num_iterations;
                // The subdomains themselves may be out of date: select them again next time.
                reuse_stale_ = true;
            }
            else if (reusing_ && 2 * num_iterations > cap)
            {
                // Converged, but the factorization is losing its grip: refresh it next time.
                reuse_stale_ = true;
            }
            num_iterations = total_iterations;

            MPI_Gatherv(
                shared_result.data(),
                local_size,
                MPI_DOUBLE,
                result.data(),
                recv_counts.data(),
                displs.data(),
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD);

            Eigen::VectorXd A_times_result;
            matmul(shared_result, buffer);
            buffer = shared_rhs - buffer;
            // Relative to the right-hand side, as the other solvers report it
            const double rhs_norm = sqrt(dot(shared_rhs, shared_rhs));
            final_res_norm = sqrt(dot(buffer, buffer)) / (rhs_norm > 0 ? rhs_norm : 1.);
            SPDLOG_TRACE("[{}] [pcg_solve] [{:.6f}] [pcg_iters={}] [residual={}]", name(), elapsed_seconds(phase_begin), num_iterations, final_res_norm);
        }

        /* Destroy preconditioner */
        {
            HYPRE_BoomerAMGDestroy(precond);
            HYPRE_IJVectorDestroy(ij_x);
            HYPRE_IJVectorDestroy(ij_b);
            MPI_Win_free(&vec_win);
        }
    }

    bool CPUHybridSolver::pcg_solve(Eigen::VectorXd &rhs, Eigen::VectorXd &result, HYPRE_ParVector &par_b, HYPRE_ParVector &par_x, HYPRE_Solver &precond, SharedVector &vec, MPI_Win &vec_win, int max_iterations)
    {
        bool converged = false;
        num_iterations = 0;
        MPI_Barrier(MPI_COMM_WORLD);

        double pre_loop_time;
        double bi_prod, rel_eps, abs_eps, gamma, old_gamma;

        r.setZero();
        {
            auto phase_begin = clock::now();

            bi_prod = dot(rhs, rhs);
            if (bi_prod > 0.0)
            {
                rel_eps = rel_conv_tol_ * rel_conv_tol_;
                abs_eps = abs_conv_tol_ * abs_conv_tol_;
            }
            else
            {
                result.setZero();
                MPI_Barrier(MPI_COMM_WORLD);
                return true;
            }

            matmul(result, buffer);
            r += rhs - buffer;

            p.setZero();
            z1.setZero();

            {
                custom_mixed_precond_iter(precond, r, z1, vec, vec_win);
            }

            p = z1;

            gamma = dot(r, z1);
            old_gamma = gamma;
            SPDLOG_TRACE("[{}] [pre_loop] [{:.6f}] [rhs_norm={}]", name(), elapsed_seconds(phase_begin), sqrt(bi_prod));
        }

        for (int k = 0; k < max_iterations; ++k)
        {
            auto phase_begin = clock::now();
            num_iterations = k + 1;

            matmul(p, buffer);
            double sdotp = dot(p, buffer);

            if (sdotp == 0.0)
            {
                SPDLOG_TRACE("[{}] [err_zero_sdotp] [0.000000]", name());
                break;
            }

            double alpha = gamma / sdotp;

            if (!(alpha > 0.0)) // also stops on NaN
            {
                SPDLOG_TRACE("[{}] [err_negative_alpha] [0.000000]", name());
                break;
            }
            else if (alpha < __DBL_MIN__)
            {
                SPDLOG_TRACE("[{}] [err_subnormal_alpha] [0.000000]", name());
                break;
            }

            result += alpha * p;
            r -= alpha * buffer;

            double i_prod = dot(r, r);
            if (rel_eps > 0 && (i_prod / bi_prod) < rel_eps)
            {
                SPDLOG_TRACE("[{}] [converged_rel] [0.000000]", name());
                converged = true;
                break;
            }

            if (abs_eps > 0 && i_prod < abs_eps)
            {
                SPDLOG_TRACE("[{}] [converged_abs] [0.000000]", name());
                converged = true;
                break;
            }

            z1.setZero();

            custom_mixed_precond_iter(precond, r, z1, vec, vec_win);

            gamma = dot(r, z1);
            double beta = gamma / old_gamma;
            old_gamma = gamma;

            p = z1 + beta * p;
            SPDLOG_TRACE("[{}] [pcg_iter] [{:.6f}] [iter={}] [residual={}]", name(), elapsed_seconds(phase_begin), k, sqrt(i_prod));
        }
        MPI_Barrier(MPI_COMM_WORLD);
        return converged;
    }

    void CPUHybridSolver::custom_mixed_precond_iter(const HYPRE_Solver &precond, Eigen::VectorXd &r, Eigen::VectorXd &z, SharedVector &vec, MPI_Win &vec_win)
    {
        z1.setZero();
        z2.setZero();
        z3.setZero();

        if (bad_indices_arrays.size() == 0 || bad_indices_arrays[0].size() == 0)
        {
            amg_precond_iter(precond, r, z1);
            z = z1;
            return;
        }

        if (additive_mode)
        {
            amg_precond_iter(precond, r, z1);
            dss_precond_iter(z3, r, z2, vec, vec_win);
            z = z1 + z2;
        }
        else
        {
            amg_precond_iter(precond, r, z1);
            dss_precond_iter(z1, r, z2, vec, vec_win);
            matmul(z2, buffer);
            Eigen::VectorXd curr_r = r - buffer;
            amg_precond_iter(precond, curr_r, z3);
            z = z2 + z3;
        }
    }

    void CPUHybridSolver::amg_precond_iter(const HYPRE_Solver &precond, Eigen::VectorXd &eigen_b, Eigen::VectorXd &eigen_x)
    {
        auto phase_begin = clock::now();
        HYPRE_ParVector par_x;
        HYPRE_ParVector par_b;

        MPI_Barrier(MPI_COMM_WORLD);

        HYPRE_IJVectorSetData(ij_x, eigen_x.data());
        HYPRE_IJVectorSetData(ij_b, eigen_b.data());
        HYPRE_IJVectorAssemble(ij_x);
        HYPRE_IJVectorGetObject(ij_x, (void **)&par_x);
        HYPRE_IJVectorAssemble(ij_b);
        HYPRE_IJVectorGetObject(ij_b, (void **)&par_b);

        HYPRE_BoomerAMGSolve(precond, parcsr_A, par_b, par_x);
        MPI_Barrier(MPI_COMM_WORLD);
        SPDLOG_TRACE("[{}] [amg_v_cycle] [{:.6f}]", name(), elapsed_seconds(phase_begin));
    }

    namespace
    {
        /// Thread count of the calling thread's direct solver for the lifetime of the object
        /// (MKL only: Accelerate and the Eigen solvers manage their own threads).
        class SubdomainThreads
        {
        public:
            explicit SubdomainThreads(const int threads)
            {
#if POLYSOLVE_WITH_MKL
                if (threads > 1)
                {
                    previous_ = mkl_set_num_threads_local(threads);
                    active_ = true;
                }
#endif
            }
            ~SubdomainThreads()
            {
#if POLYSOLVE_WITH_MKL
                if (active_)
                    mkl_set_num_threads_local(previous_);
#endif
            }

        private:
            int previous_ = 0;
            bool active_ = false;
        };

        constexpr int TAG_SUBDOMAIN_ARRIVE = 31001;
        constexpr int TAG_SUBDOMAIN_RELEASE = 31002;
    } // namespace

    int CPUHybridSolver::subdomain_threads() const
    {
        if (!parallel_subdomains)
            return 1;
        int owners = 0;
        for (const auto &assigned : bad_subdomain_assignments)
            owners += !assigned.empty();
        return std::max(1, num_procs / std::max(1, owners));
    }

    void CPUHybridSolver::subdomain_barrier()
    {
        if (!parallel_subdomains || num_procs == 1)
        {
            MPI_Barrier(MPI_COMM_WORLD);
            return;
        }
        // A blocking receive sleeps, while MPI_Barrier keeps the waiting ranks spinning on the
        // cores the owners' direct solver could use.
        int token = 0;
        if (myid == 0)
        {
            for (int i = 1; i < num_procs; ++i)
                MPI_Recv(&token, 1, MPI_INT, i, TAG_SUBDOMAIN_ARRIVE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int i = 1; i < num_procs; ++i)
                MPI_Send(&token, 1, MPI_INT, i, TAG_SUBDOMAIN_RELEASE, MPI_COMM_WORLD);
        }
        else
        {
            MPI_Send(&token, 1, MPI_INT, 0, TAG_SUBDOMAIN_ARRIVE, MPI_COMM_WORLD);
            MPI_Recv(&token, 1, MPI_INT, 0, TAG_SUBDOMAIN_RELEASE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    void CPUHybridSolver::dss_precond_iter(Eigen::VectorXd &z, Eigen::VectorXd &r, Eigen::VectorXd &next_z, SharedVector &vec, MPI_Win &vec_win)
    {
        auto phase_begin = clock::now();
        const int problem_size = vec.size() / 3;

        MPI_Win_fence(0, vec_win);
        for (int i = 0; i < my_size(); ++i)
        {
            vec(starts[myid] + i) = z(i);
            vec(problem_size + starts[myid] + i) = r(i);
            vec(2 * problem_size + starts[myid] + i) = 0.0;
        }
        MPI_Win_fence(0, vec_win);

        int index_counter = 0;
        for (int index : bad_subdomain_assignments[myid])
        {
            auto &subdomain = bad_indices_arrays[index];
            Eigen::VectorXd sub_rhs(subdomain.size());
            Eigen::VectorXd sub_result(subdomain.size());

            for (int i = 0; i < subdomain.size(); ++i)
            {
                sub_rhs(index_mappings[index_counter][subdomain[i]]) = vec(problem_size + subdomain[i]) - global_to_row[subdomain[i]].dot(vec.segment(0, problem_size));
            }

            {
                SubdomainThreads threads(subdomain_threads());
                sub_result = D_solvers[index_counter]->solve(sub_rhs);
            }

            for (int i = 0; i < subdomain.size(); ++i)
            {
                vec(2 * problem_size + subdomain[i]) = sub_result(index_mappings[index_counter][subdomain[i]]);
            }
            ++index_counter;
        }
        subdomain_barrier();

        MPI_Win_fence(0, vec_win);
        for (int i = 0; i < my_size(); ++i)
        {
            next_z(i) = vec(starts[myid] + i) + vec(2 * problem_size + starts[myid] + i);
        }
        MPI_Win_fence(0, vec_win);

        SPDLOG_TRACE("[{}] [subdomain_solve] [{:.6f}]", name(), elapsed_seconds(phase_begin));
    }

    void CPUHybridSolver::select_bad_dofs(SharedSparseMatrix &sparse_A)
    {
        auto phase_begin = clock::now();

        MPI_Win row_norm_win;
        const MPI_Aint local_alloc_size = (myid == 0) ? MPI_Aint(sparse_A.rows()) * MPI_Aint(sizeof(double)) : 0;
        void *row_norm_ptr;

        MPI_Win_allocate_shared(local_alloc_size, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &row_norm_ptr, &row_norm_win);
        if (myid != 0)
        {
            int disp_unit;
            MPI_Aint sz;
            MPI_Win_shared_query(row_norm_win, 0, &sz, &disp_unit, &row_norm_ptr);
        }

        SharedVector row_norms((double *)row_norm_ptr, sparse_A.rows());

        MPI_Win_fence(0, row_norm_win);
        for (int i = starts[myid]; i <= ends[myid]; ++i)
        {
            double row_sum = 0;
            for (SharedSparseMatrix::InnerIterator it(sparse_A, i); it; ++it)
            {
                row_sum += std::abs(it.value());
            }
            row_norms(i) = row_sum;
        }
        MPI_Win_fence(0, row_norm_win);

        double global_mean = row_norms.segment(starts[myid], my_size()).sum() / row_norms.size();
        MPI_Allreduce(MPI_IN_PLACE, &global_mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        double global_var = (row_norms.segment(starts[myid], my_size()).array() - global_mean).square().sum() / row_norms.size();
        MPI_Allreduce(MPI_IN_PLACE, &global_var, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        all_bad_dofs.clear();

        double mean_0 = 0.0, mean_1 = 0.0;
        double var_0 = 0.0, var_1 = 0.0;
        int gmm_iter = 0;

        double max_dist = -1.0;
        double max_jump = -1.0;
        double min_cost = -1.0;
        int split_idx = 0;

        MPI_Win gamma_win;
        void *gamma_ptr;
        MPI_Win_allocate_shared(2 * local_alloc_size, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &gamma_ptr, &gamma_win);
        if (myid != 0)
        {
            int disp_unit;
            MPI_Aint sz;
            MPI_Win_shared_query(gamma_win, 0, &sz, &disp_unit, &gamma_ptr);
        }

        SharedVector gamma((double *)gamma_ptr, 2 * sparse_A.rows());

        mean_0 = row_norms.minCoeff();
        var_0 = global_var;
        mean_1 = row_norms.maxCoeff();
        var_1 = global_var;
        double w0 = 0.5;
        double w1 = 0.5;
        double var_reg = 1e-6;

        for (gmm_iter = 0; gmm_iter < max_gmm_iterations; ++gmm_iter)
        {
            double log_w0 = std::log(w0);
            double log_w1 = std::log(w1);
            double log_norm_const_0 = -0.5 * std::log(2.0 * M_PI * var_0);
            double log_norm_const_1 = -0.5 * std::log(2.0 * M_PI * var_1);

            auto x = row_norms.segment(starts[myid], my_size()).array();

            Eigen::ArrayXd log_g0 = log_w0 + log_norm_const_0 - 0.5 * (x - mean_0).square() / var_0;
            Eigen::ArrayXd log_g1 = log_w1 + log_norm_const_1 - 0.5 * (x - mean_1).square() / var_1;
            Eigen::ArrayXd max_log_g = log_g0.cwiseMax(log_g1);
            Eigen::ArrayXd log_total = max_log_g + ((log_g0 - max_log_g).exp() + (log_g1 - max_log_g).exp()).log();

            MPI_Win_fence(0, gamma_win);
            gamma.segment(starts[myid], my_size()).array() = (log_g0 - log_total).exp();
            gamma.segment(starts[myid] + row_norms.size(), my_size()).array() = (log_g1 - log_total).exp();
            MPI_Win_fence(0, gamma_win);

            w0 = 1.0 / row_norms.size() * gamma.segment(starts[myid], my_size()).sum();
            w1 = 1.0 / row_norms.size() * gamma.segment(starts[myid] + row_norms.size(), my_size()).sum();

            MPI_Allreduce(MPI_IN_PLACE, &w0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &w1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            double old_mean_0 = mean_0;
            double old_mean_1 = mean_1;
            double old_var_0 = var_0;
            double old_var_1 = var_1;

            mean_0 = (row_norms.segment(starts[myid], my_size()).array() * gamma.segment(starts[myid], my_size()).array()).sum() / (w0 * row_norms.size());
            mean_1 = (row_norms.segment(starts[myid], my_size()).array() * gamma.segment(starts[myid] + row_norms.size(), my_size()).array()).sum() / (w1 * row_norms.size());

            MPI_Allreduce(MPI_IN_PLACE, &mean_0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &mean_1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            var_0 = (gamma.segment(starts[myid], my_size()).array() * (row_norms.segment(starts[myid], my_size()).array() - mean_0).square()).sum() / (w0 * row_norms.size());
            var_1 = (gamma.segment(starts[myid] + row_norms.size(), my_size()).array() * (row_norms.segment(starts[myid], my_size()).array() - mean_1).square()).sum() / (w1 * row_norms.size());

            MPI_Allreduce(MPI_IN_PLACE, &var_0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &var_1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            var_0 += var_reg;
            var_1 += var_reg;

            if (std::abs(mean_0 - old_mean_0) / std::abs(old_mean_0) < gmm_tol && std::abs(mean_1 - old_mean_1) / std::abs(old_mean_1) < gmm_tol && std::abs(var_0 - old_var_0) / std::abs(old_var_0) < gmm_tol && std::abs(var_1 - old_var_1) / std::abs(old_var_1) < gmm_tol)
            {
                break;
            }
        }

        if (myid == 0)
        {
            if (std::abs(mean_1) / std::abs(mean_0) > gmm_jump_threshold)
            {
                for (int i = 0; i < row_norms.size(); ++i)
                {
                    if (gamma(i) < gamma(i + row_norms.size()))
                    {
                        all_bad_dofs.insert(i);
                    }
                }
            }
        }

        MPI_Win_free(&gamma_win);
        MPI_Win_free(&row_norm_win);

        SPDLOG_TRACE("[{}] [bad_dof_selection] [{}] [strategy=GMM] [global_mean={}] [global_var={}] [mean_0={}] [mean_1={}] [var_0={}] [var_1={}] [gmm_iters={}] [num_bad_dofs={}]",
                     name(), elapsed_seconds(phase_begin), global_mean, global_var, mean_0, mean_1, var_0, var_1, gmm_iter, all_bad_dofs.size());
    }

    void CPUHybridSolver::factorize_submatrix(SharedSparseMatrix &sparse_A)
    {
        auto phase_begin = clock::now();
        D_solvers.clear();

        const bool llt = subdomain_factorization == "llt";
        for (int i : bad_subdomain_assignments[myid])
            D_solvers.push_back(make_subdomain_solver(bad_indices_sets[i].size(), llt));

        build_index_mappings();

        global_to_row.clear();
        int i_counter = 0;
        for (int i : bad_subdomain_assignments[myid])
        {
            copy_bad_rows(i, sparse_A);
            Eigen::SparseMatrix<double> D;
            assemble_D(i_counter, i, D);
            SubdomainThreads threads(subdomain_threads());
            compute_subdomain(i_counter, D);
            ++i_counter;
        }

        subdomain_barrier();
        SPDLOG_TRACE("[{}] [factorize_submatrix] [{}] [threads={}]", name(), elapsed_seconds(phase_begin), subdomain_threads());
    }

    void CPUHybridSolver::matmul(Eigen::VectorXd &x, Eigen::VectorXd &result)
    {
        auto phase_begin = clock::now();
        result.resize(x.size());
        result.setZero();
        HYPRE_ParVector par_x;
        HYPRE_ParVector par_result;
        HYPRE_IJVectorSetData(ij_x, x.data());
        HYPRE_IJVectorAssemble(ij_x);
        HYPRE_IJVectorGetObject(ij_x, (void **)&par_x);
        HYPRE_IJVectorSetData(ij_b, result.data());
        HYPRE_IJVectorAssemble(ij_b);
        HYPRE_IJVectorGetObject(ij_b, (void **)&par_result);
        HYPRE_ParCSRMatrixMatvec(1.0, parcsr_A, par_x, 0.0, par_result);
        SPDLOG_TRACE("[{}] [matmul] [{:.6f}]", name(), elapsed_seconds(phase_begin));
    }

    double CPUHybridSolver::dot(Eigen::VectorXd &a, Eigen::VectorXd &b)
    {
        HYPRE_ParVector par_a;
        HYPRE_ParVector par_b;
        HYPRE_IJVectorSetData(ij_x, a.data());
        HYPRE_IJVectorAssemble(ij_x);
        HYPRE_IJVectorGetObject(ij_x, (void **)&par_a);
        HYPRE_IJVectorSetData(ij_b, b.data());
        HYPRE_IJVectorAssemble(ij_b);
        HYPRE_IJVectorGetObject(ij_b, (void **)&par_b);
        double result;
        HYPRE_ParVectorInnerProd(par_a, par_b, &result);
        return result;
    }

    void CPUHybridSolver::partition_ranks(const int rows)
    {
        starts.clear();
        ends.clear();
        for (int i = 0; i < num_procs; ++i)
        {
            starts.push_back(static_cast<int>(static_cast<long long>(rows) * i / num_procs));
            ends.push_back(static_cast<int>(static_cast<long long>(rows) * (i + 1) / num_procs) - 1);
        }
    }

    void CPUHybridSolver::copy_matrix_to_hypre(SharedSparseMatrix &sparse_A)
    {
        HYPRE_IJMatrixCreate(MPI_COMM_WORLD, starts[myid], ends[myid], starts[myid], ends[myid], &A);
        HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
        HYPRE_IJMatrixInitialize(A);

        for (HYPRE_Int k = starts[myid]; k <= ends[myid]; ++k)
        {
            HYPRE_Int row[1];
            row[0] = k;
            int counter = 0;
            std::vector<HYPRE_Int> cols;
            std::vector<double> vals;
            for (SharedSparseMatrix::InnerIterator it(sparse_A, k); it; ++it)
            {
                ++counter;
                row[0] = it.col();
                cols.push_back((HYPRE_Int)it.row());
                vals.push_back(it.value());
            }
            HYPRE_Int n_cols[1] = {counter};
            if (counter > 0)
            {
                HYPRE_IJMatrixSetValues(A, 1, n_cols, row, cols.data(), vals.data());
            }
        }
        HYPRE_IJMatrixAssemble(A);
        HYPRE_IJMatrixGetObject(A, (void **)&parcsr_A);
    }

    void CPUHybridSolver::copy_matrix_to_hypre(Eigen::SparseMatrix<double> &sparse_A)
    {
        HYPRE_IJMatrixCreate(MPI_COMM_WORLD, starts[myid], ends[myid], starts[myid], ends[myid], &A);
        HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
        HYPRE_IJMatrixInitialize(A);

        for (HYPRE_Int k = starts[myid]; k <= ends[myid]; ++k)
        {
            HYPRE_Int row[1];
            row[0] = k;
            int counter = 0;
            std::vector<HYPRE_Int> cols;
            std::vector<double> vals;
            for (Eigen::SparseMatrix<double>::InnerIterator it(sparse_A, k); it; ++it)
            {
                ++counter;
                row[0] = it.col();
                cols.push_back((HYPRE_Int)it.row());
                vals.push_back(it.value());
            }
            HYPRE_Int n_cols[1] = {counter};
            HYPRE_IJMatrixSetValues(A, 1, n_cols, row, cols.data(), vals.data());
        }
        HYPRE_IJMatrixAssemble(A);
        HYPRE_IJMatrixGetObject(A, (void **)&parcsr_A);
    }

    void CPUHybridSolver::init_hypre_vectors()
    {
        HYPRE_IJVectorCreate(MPI_COMM_WORLD, starts[myid], ends[myid], &ij_x);
        HYPRE_IJVectorSetObjectType(ij_x, HYPRE_PARCSR);
        HYPRE_IJVectorInitializeShell(ij_x);

        hypre_ParVector *par_x = (hypre_ParVector *)hypre_IJVectorObject((hypre_IJVector *)ij_x);
        if (par_x && hypre_ParVectorLocalVector(par_x))
        {
            hypre_Vector *vec_x = hypre_ParVectorLocalVector(par_x);

            hypre_VectorNumVectors(vec_x) = 1;
            hypre_VectorMultiVecStorageMethod(vec_x) = 0;

            hypre_VectorVectorStride(vec_x) = hypre_VectorSize(vec_x);
            hypre_VectorIndexStride(vec_x) = 1;
        }

        HYPRE_IJVectorCreate(MPI_COMM_WORLD, starts[myid], ends[myid], &ij_b);
        HYPRE_IJVectorSetObjectType(ij_b, HYPRE_PARCSR);
        HYPRE_IJVectorInitializeShell(ij_b);

        hypre_ParVector *par_b = (hypre_ParVector *)hypre_IJVectorObject((hypre_IJVector *)ij_b);
        if (par_b && hypre_ParVectorLocalVector(par_b))
        {
            hypre_Vector *vec_b = hypre_ParVectorLocalVector(par_b);

            hypre_VectorNumVectors(vec_b) = 1;
            hypre_VectorMultiVecStorageMethod(vec_b) = 0;

            hypre_VectorVectorStride(vec_b) = hypre_VectorSize(vec_b);
            hypre_VectorIndexStride(vec_b) = 1;
        }
    }

    void CPUHybridSolver::create_shared_vec(MPI_Win &win, void *&base_ptr, int size)
    {
        const MPI_Aint local_alloc_size = myid == 0 ? MPI_Aint(size) * MPI_Aint(sizeof(double)) : 0;
        MPI_Win_allocate_shared(local_alloc_size, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &base_ptr, &win);
        if (myid != 0)
        {
            int disp_unit;
            MPI_Aint sz;
            MPI_Win_shared_query(win, 0, &sz, &disp_unit, &base_ptr);
        }
    }

    void CPUHybridSolver::copy_bad_rows(int i, SharedSparseMatrix &sparse_A)
    {
        // A is symmetric: column k is row k
        for (int k : bad_indices_sets[i])
            global_to_row[k] = sparse_A.col(k);
    }

    void CPUHybridSolver::assemble_D(int bad_i, int i, Eigen::SparseMatrix<double> &D)
    {
        const auto &mapping = index_mappings[bad_i];
        D.resize(bad_indices_sets[i].size(), bad_indices_sets[i].size());
        std::vector<Eigen::Triplet<double>> triplets;
        for (int k : bad_indices_sets[i])
        {
            const int col = mapping.at(k);
            for (Eigen::SparseVector<double>::InnerIterator it(global_to_row.at(k)); it; ++it)
            {
                auto ind_it = mapping.find(it.index());
                if (ind_it != mapping.end())
                {
                    triplets.push_back(Eigen::Triplet<double>(ind_it->second, col, it.value()));
                }
            }
        }

        D.setFromTriplets(triplets.begin(), triplets.end());
    }

    std::unique_ptr<AbstractSolver> CPUHybridSolver::make_subdomain_solver(const size_t size, const bool llt) const
    {
        using Matrix = Eigen::SparseMatrix<double>;
        if (size > 1000)
        {
#if POLYSOLVE_WITH_MKL
            if (llt)
                return std::make_unique<EigenWrapper<Eigen::PardisoLLT<Matrix>>>();
            return std::make_unique<EigenWrapper<Eigen::PardisoLDLT<Matrix>>>();
#elif POLYSOLVE_WITH_ACCELERATE
            // Uses Apple's Accelerate framework wrapper in Eigen
            if (llt)
                return std::make_unique<EigenWrapper<Eigen::AccelerateLLT<Matrix>>>();
            return std::make_unique<EigenWrapper<Eigen::AccelerateLDLT<Matrix>>>();
#endif
        }
        // The lightweight solvers for smaller subdomains, and the fallback without MKL or Accelerate
        if (llt)
            return std::make_unique<EigenWrapper<Eigen::SimplicialLLT<Matrix>>>();
        return std::make_unique<EigenWrapper<Eigen::SimplicialLDLT<Matrix>>>();
    }

    void CPUHybridSolver::compute_subdomain(const int index, const Eigen::SparseMatrix<double> &D)
    {
        if (D_solvers[index]->compute(D) || subdomain_factorization != "llt")
            return;
        // not positive definite: the pivoted factorization handles it
        SPDLOG_TRACE("[{}] [llt_fallback] [0.000000] [size={}]", name(), D.rows());
        D_solvers[index] = make_subdomain_solver(D.rows(), false);
        D_solvers[index]->compute(D);
    }

    void CPUHybridSolver::refactorize_from_rows()
    {
        int i_counter = 0;
        for (int i : bad_subdomain_assignments[myid])
        {
            Eigen::SparseMatrix<double> D;
            assemble_D(i_counter, i, D);
            SubdomainThreads threads(subdomain_threads());
            compute_subdomain(i_counter, D);
            ++i_counter;
        }
        subdomain_barrier();
        reusing_ = false;
        reuse_count_ = 0;
    }

    void CPUHybridSolver::build_index_mappings()
    {
        index_mappings.clear();
        index_mappings.resize(bad_subdomain_assignments[myid].size());

        int i_counter = 0;
        for (int i : bad_subdomain_assignments[myid])
        {
            int j_counter = 0;
            for (auto j : bad_indices_sets[i])
            {
                index_mappings[i_counter][j] = j_counter;
                ++j_counter;
            }
            ++i_counter;
        }
    }

    void CPUHybridSolver::filter_subdomains(SharedSparseMatrix &sparse_A)
    {
        auto phase_begin = clock::now();

        int num_too_small = 0;
        int num_too_large = 0;
        int num_not_poorly_conditioned = 0;
        int original_num_bad_dofs = all_bad_dofs.size();

        int counter = 0;
        std::vector<int> global_to_local(sparse_A.rows(), -1);
        for (auto index : all_bad_dofs)
        {
            global_to_local[index] = counter;
            ++counter;
        }

        hybrid::DisjointSet decomposed_subdomains(all_bad_dofs.size());

        for (int k : all_bad_dofs)
        {
            for (SharedSparseMatrix::InnerIterator it(sparse_A, k); it; ++it)
            {
                if (global_to_local[it.row()] != -1)
                {
                    decomposed_subdomains.union_set(global_to_local[it.row()], global_to_local[it.col()]);
                }
            }
        }

        std::unordered_map<int, std::vector<int>> chosen_sets;
        for (auto index : all_bad_dofs)
        {
            chosen_sets[decomposed_subdomains.find_set(global_to_local[index])].push_back(index);
        }

        all_bad_dofs.clear();

        for (auto &kv : chosen_sets)
        {
            if (kv.second.size() < min_subdomain_size)
            {
                ++num_too_small;
                continue;
            }
            if (kv.second.size() > max_subdomain_size)
            {
                ++num_too_large;
                continue;
            }

            double lambda_min = std::numeric_limits<double>::max();
            double lambda_max = 0.0;
            for (int k : kv.second)
            {
                double diag_value = 0.0;
                double abs_off_diag_sum = 0.0;
                for (SharedSparseMatrix::InnerIterator it(sparse_A, k); it; ++it)
                {
                    if (global_to_local[it.row()] != -1)
                    {
                        if (it.row() == it.col())
                        {
                            diag_value = it.value();
                        }
                        else
                        {
                            abs_off_diag_sum += abs(it.value());
                        }
                    }
                }
                lambda_min = std::min(lambda_min, diag_value - abs_off_diag_sum);
                lambda_max = std::max(lambda_max, diag_value + abs_off_diag_sum);
            }

            if (lambda_min * lambda_max < 0.0 || lambda_max / lambda_min > conditioning_threshold)
            {
                all_bad_dofs.insert(kv.second.begin(), kv.second.end());
                continue;
            }
            ++num_not_poorly_conditioned;
        }

        SPDLOG_TRACE("[{}] [subdomain_filtering] [{}] [total_dofs_before={}] [total_dofs_after={}] [num_too_small={}] [num_too_large={}] [num_not_poorly_conditioned={}]",
                     name(), elapsed_seconds(phase_begin), original_num_bad_dofs, all_bad_dofs.size(), num_too_small, num_too_large, num_not_poorly_conditioned);
    }

    void CPUHybridSolver::expand_subdomains_to_strongly_connected(SharedSparseMatrix &sparse_A)
    {
        auto phase_begin = clock::now();
        int num_bad_dofs_before = all_bad_dofs.size();

        std::set<int> new_bad_dofs;
        ;

        for (int k : all_bad_dofs)
        {
            for (SharedSparseMatrix::InnerIterator it(sparse_A, k); it; ++it)
            {
                new_bad_dofs.insert(it.row());
            }
        }
        all_bad_dofs = std::move(new_bad_dofs);

        SPDLOG_TRACE("[{}] [subdomain_expansion] [{}] [num_dofs_before={}] [num_dofs_after={}]",
                     name(), elapsed_seconds(phase_begin), num_bad_dofs_before, all_bad_dofs.size());
    }

    void CPUHybridSolver::decompose_subdomains_to_disjoint_subsets(SharedSparseMatrix &sparse_A)
    {
        auto phase_begin = clock::now();
        int counter = 0;
        std::vector<int> global_to_local(sparse_A.rows(), -1);
        for (auto index : all_bad_dofs)
        {
            global_to_local[index] = counter;
            ++counter;
        }

        hybrid::DisjointSet decomposed_subdomains(all_bad_dofs.size());

        for (int k : all_bad_dofs)
        {
            for (SharedSparseMatrix::InnerIterator it(sparse_A, k); it; ++it)
            {
                if (global_to_local[it.row()] != -1)
                {
                    decomposed_subdomains.union_set(global_to_local[it.row()], global_to_local[it.col()]);
                }
            }
        }

        std::unordered_map<int, std::vector<int>> chosen_sets;
        for (auto index : all_bad_dofs)
        {
            chosen_sets[decomposed_subdomains.find_set(global_to_local[index])].push_back(index);
        }

        bad_indices_sets.clear();

        for (auto &kv : chosen_sets)
        {
            if (kv.second.size() > max_subdomain_size)
            {
                continue;
            }
            bad_indices_sets.emplace_back(kv.second.begin(), kv.second.end());
        }
        SPDLOG_TRACE("[{}] [subdomain_decomposition] [{}] [num_subdomains={}] ",
                     name(), elapsed_seconds(phase_begin), bad_indices_sets.size());
    }

    void CPUHybridSolver::share_bad_subdomains()
    {
        auto phase_begin = clock::now();
        int num_subdomains;
        if (myid == 0)
        {
            num_subdomains = bad_indices_sets.size();
            MPI_Bcast(&num_subdomains, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (bad_indices_sets.size() > 0)
            {
                for (int i = 0; i < num_subdomains; ++i)
                {
                    int num_indices = bad_indices_sets[i].size();
                    MPI_Bcast(&num_indices, 1, MPI_INT, 0, MPI_COMM_WORLD);
                    std::vector<int> subdomain_vec;
                    for (auto index : bad_indices_sets[i])
                    {
                        subdomain_vec.push_back(index);
                    }
                    MPI_Bcast(subdomain_vec.data(), num_indices, MPI_INT, 0, MPI_COMM_WORLD);
                    MPI_Barrier(MPI_COMM_WORLD);
                }
            }
            for (int i = 0; i < num_procs; ++i)
            {
                int local_size = bad_subdomain_assignments[i].size();
                MPI_Bcast(&local_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
                MPI_Bcast(bad_subdomain_assignments[i].data(), local_size, MPI_INT, 0, MPI_COMM_WORLD);
            }
        }
        else
        {
            MPI_Bcast(&num_subdomains, 1, MPI_INT, 0, MPI_COMM_WORLD);
            bad_indices_sets.clear();
            bad_indices_sets.resize(num_subdomains);
            for (int i = 0; i < num_subdomains; ++i)
            {
                int num_indices;
                MPI_Bcast(&num_indices, 1, MPI_INT, 0, MPI_COMM_WORLD);
                std::vector<int> subdomain_vec;
                subdomain_vec.resize(num_indices);
                MPI_Bcast(subdomain_vec.data(), num_indices, MPI_INT, 0, MPI_COMM_WORLD);
                for (auto index : subdomain_vec)
                {
                    bad_indices_sets[i].insert(index);
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }
            bad_subdomain_assignments.resize(num_procs);
            for (int i = 0; i < num_procs; ++i)
            {
                int local_size;
                MPI_Bcast(&local_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
                bad_subdomain_assignments[i].resize(local_size);
                MPI_Bcast(bad_subdomain_assignments[i].data(), local_size, MPI_INT, 0, MPI_COMM_WORLD);
            }
        }

        bad_indices_arrays.clear();
        bad_indices_arrays.resize(bad_indices_sets.size());
        for (int i = 0; i < bad_indices_sets.size(); ++i)
        {
            bad_indices_arrays[i].reserve(bad_indices_sets[i].size());
            for (auto index : bad_indices_sets[i])
            {
                bad_indices_arrays[i].push_back(index);
            }
        }
        SPDLOG_TRACE("[{}] [share_bad_subdomains] [{}] ",
                     name(), elapsed_seconds(phase_begin));
    }

    void CPUHybridSolver::load_balance_subdomains()
    {
        auto phase_begin = clock::now();
        bad_subdomain_assignments.clear();
        bad_subdomain_assignments.resize(num_procs);

        std::vector<std::pair<int, int>> subdomain_sizes;
        subdomain_sizes.reserve(bad_indices_sets.size());

        for (auto &subdomain : bad_indices_sets)
        {
            subdomain_sizes.push_back(std::make_pair(subdomain_sizes.size(), subdomain.size()));
        }

        std::sort(subdomain_sizes.begin(), subdomain_sizes.end(), [](const std::pair<int, int> &l, const std::pair<int, int> &r) { return l.second > r.second; });
        std::vector<int> assigned_sizes(num_procs, 0);

        int total_bad_dofs = 0;
        for (auto [i, size] : subdomain_sizes)
        {
            int min_size = assigned_sizes[0];
            total_bad_dofs += size;
            int chosen_proc = 0;
            for (int pi = 1; pi < num_procs; ++pi)
            {
                if (assigned_sizes[pi] < min_size)
                {
                    min_size = assigned_sizes[pi];
                    chosen_proc = pi;
                }
            }
            bad_subdomain_assignments[chosen_proc].push_back(i);
            assigned_sizes[chosen_proc] += size;
        }

        const int max_size = subdomain_sizes.size() > 0 ? subdomain_sizes.front().second : 0;
        const int min_size = subdomain_sizes.size() > 0 ? subdomain_sizes.back().second : 0;

        SPDLOG_TRACE("[{}] [subdomain_load_balance] [{}] [max_size={}] [min_size={}] [total_dofs={}]",
                     name(), elapsed_seconds(phase_begin), max_size, min_size, total_bad_dofs);
    }

    ////////////////////////////////////////////////////////////////////////////////

    void CPUHybridSolver::send_command(SolverCmd cmd) const
    {
        const int id = solver_id;
        mpi_utils::RankTeam::dispatch([cmd, id] { run_worker_command(cmd, id); });
    }

    // Runs on a worker rank: repeat rank 0's call on this rank's instance. The
    // arguments are placeholders; each method broadcasts the real values itself.
    void CPUHybridSolver::run_worker_command(SolverCmd cmd, int id)
    {
        switch (cmd)
        {
        case CMD_CREATE:
        {
            worker_registry[id] = std::make_unique<CPUHybridSolver>();
            worker_registry[id]->solver_id = id;
            break;
        }
        case CMD_SET_PARAMETERS:
        {
            json dummy_params;
            worker_registry[id]->set_parameters(dummy_params);
            break;
        }
        case CMD_SET_BLOCK_SIZE:
        {
            int dummy_block_size = 0;
            worker_registry[id]->set_block_size(dummy_block_size);
            break;
        }
        case CMD_SET_BLOCK_MAPPING:
        {
            Eigen::VectorXi dummy_block_mapping;
            worker_registry[id]->set_block_mapping(dummy_block_mapping);
            break;
        }
        case CMD_FACTORIZE:
        {
            StiffnessMatrix dummy_A;
            worker_registry[id]->factorize(dummy_A);
            break;
        }
        case CMD_SOLVE:
        {
            Eigen::VectorXd dummy_b, dummy_x;
            worker_registry[id]->solve(dummy_b, dummy_x);
            break;
        }
        case CMD_DESTROY:
        {
            worker_registry.erase(id);
            break;
        }
        }
    }

    CPUHybridSolver::~CPUHybridSolver()
    {
        if (myid == 0)
        {
            send_command(CMD_DESTROY);
        }

        if (has_matrix_)
        {
            HYPRE_IJMatrixDestroy(A);
            has_matrix_ = false;
            A = nullptr;
        }

        // The last solver using the ranks stops them, so that later code on
        // this thread sees a one-rank world again.
        if (myid == 0)
        {
            mpi_utils::RankTeam::release();
        }
    }

} // namespace polysolve::linear