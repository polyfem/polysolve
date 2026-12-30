#pragma once

////////////////////////////////////////////////////////////////////////////////
#include "Solver.hpp"

#include <vector>
#include <string>
#include <set>
#include <deque>
#include <unordered_map>
#include <iostream>

#include <Eigen/Core>
#include <Eigen/Sparse>

#include <HYPRE.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>

// MPI here is nano-mpi: every rank is a thread of this process, so the solver
// gets hypre's domain-decomposed algorithms without the caller having to
// relaunch itself under mpirun. Everything below is ordinary MPI -- collectives,
// MPI_IN_PLACE, shared-memory windows. The ranks themselves come from RankTeam,
// which every solver in the process shares.
#include <mpi.h>
#include "mpi_utils/RankTeam.hpp"

namespace polysolve::linear
{
    class AbstractSolver
    {

    public:
        /// @return false if the factorization failed
        virtual bool compute(const Eigen::SparseMatrix<double> &A) = 0;
        virtual Eigen::VectorXd solve(const Eigen::VectorXd &b) = 0;
        virtual ~AbstractSolver() = default;
    };

    template <typename EigenSolverT>
    class EigenWrapper : public AbstractSolver
    {
        EigenSolverT solver;

    public:
        bool compute(const Eigen::SparseMatrix<double> &A) override
        {
            solver.compute(A);
            return solver.info() == Eigen::Success;
        }

        Eigen::VectorXd solve(const Eigen::VectorXd &b) override
        {
            return solver.solve(b);
        }
    };

    class CPUHybridSolver : public Solver
    {

    public:
        CPUHybridSolver();
        ~CPUHybridSolver();

        typedef Eigen::Map<StiffnessMatrix> SharedSparseMatrix;
        typedef Eigen::Map<Eigen::VectorXd> SharedVector;

        enum SolverCmd
        {
            CMD_CREATE,
            CMD_SET_PARAMETERS,
            CMD_SET_BLOCK_SIZE,
            CMD_SET_BLOCK_MAPPING,
            CMD_FACTORIZE,
            CMD_SOLVE,
            CMD_DESTROY
        };

    private:
        POLYSOLVE_DELETE_MOVE_COPY(CPUHybridSolver)

        // Rank 0 is the thread that created the solver and drives it. Every
        // other rank holds its own instance, made on its own thread, in
        // worker_registry; rank 0 sends each public call to it via send_command.
        int solver_id;
        static inline int next_id = 0;
        static inline thread_local std::unordered_map<int, std::unique_ptr<CPUHybridSolver>> worker_registry;

        // Rank 0 only: have every worker rank run cmd on its instance of this solver.
        void send_command(SolverCmd cmd) const;
        static void run_worker_command(SolverCmd cmd, int id);

    public:
        //////////////////////
        // Public interface //
        //////////////////////

        // Set solver parameters
        virtual void set_parameters(const json &params) override;

        // Through set_parameters, so that every rank gets the same tolerance
        virtual void set_tolerance(const double tol) override { set_parameters({{"CPUHybrid", {{"relative_tolerance", tol}}}}); }

        // Set block size for multigrid solvers
        virtual void set_block_size(int block_size) override;

        // Set the function (block) assigned to each row for multigrid solvers
        virtual void set_block_mapping(const Eigen::VectorXi &block_mapping) override;

        // Retrieve solve information
        virtual void get_info(json &params) const override;

        void check_settings() const;

        // Factorize system matrix
        virtual void factorize(const StiffnessMatrix &A) override;

        // Solve the linear system Ax = b
        virtual void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override;

        // Name of the solver type (for debugging purposes)
        virtual std::string name() const override
        {
            return "CPUHybrid";
        }

    protected:
        // AMG settings
        double theta = 0.5;

        // Hybrid preconditioner settings
        bool decompose_subdomains = true;
        int min_subdomain_size = 3;
        int max_subdomain_size = 1e9;
        double gmm_jump_threshold = 10.0;
        double gmm_tol = 1e-3;
        int max_gmm_iterations = 20;
        bool expand_subdomains = true;
        bool additive_mode = false;

        // General solver settings
        int dimension_ = 1; // 1 = scalar (Laplace), 2 or 3 = vector (Elasticity)

        // Optional per-row function (block) assignment for HYPRE_BoomerAMGSetDofFunc,
        // indexed globally (i.e. by the row indices factorize() is given). Empty means
        // the default interleaved mapping (row i belongs to function i % dimension_).
        // Kept identically on every rank; each rank slices out its own local rows
        // ([starts[myid], ends[myid]]) when handing HYPRE its local dof_func array.
        Eigen::VectorXi block_mapping_;

        int max_iter_ = 10000;
        double rel_conv_tol_ = 1e-10;
        double abs_conv_tol_ = 0.0;
        double conditioning_threshold = 100.0;

        // Reuse of the subdomain factorization across factorize() calls (off when 0). A reused
        // factorization only changes the preconditioner: PCG still solves the system it is given.
        int reuse_factorization = 0;   ///< consecutive factorize() calls that may keep the previous subdomain factorization
        int reuse_max_iterations = 20; ///< PCG iteration cap with a reused factorization, past which the subdomains are refactorized and PCG continues

        /// While the subdomains are factorized or solved, ranks without a subdomain sleep instead of
        /// spinning, and the ranks that own subdomains share all the threads in their direct solver.
        bool parallel_subdomains = true;
        /// Factorization of the subdomain blocks: "llt" (Cholesky; PCG needs an SPD matrix, so its
        /// diagonal blocks are SPD too, and a block that fails falls back to LDLT) or "ldlt" (pivoted)
        std::string subdomain_factorization = "llt";

        // solve information
        HYPRE_Int num_iterations = 0;
        HYPRE_Complex final_res_norm = 0;

    private:
        bool has_matrix_ = false;

        int reuse_count_ = 0;      ///< consecutive factorize() calls that reused the subdomain factorization
        bool reusing_ = false;     ///< the subdomain factorization is from an earlier matrix
        bool reuse_stale_ = true;  ///< the next factorize() selects and factorizes the subdomains again
        int factorized_rows_ = -1; ///< size of the matrix the subdomains were selected for
        bool solve_reused_ = false;       ///< the last solve started from a reused factorization
        bool solve_refactorized_ = false; ///< ... and had to factorize the subdomains again

        // MPI rank distribution
        int myid = 0;
        int num_procs = 1;
        std::vector<int> starts;
        std::vector<int> ends;

        // problem-specific data
        std::unordered_map<int, Eigen::SparseVector<double>> global_to_row;

        // Hypre variables
        HYPRE_IJMatrix A;
        HYPRE_ParCSRMatrix parcsr_A;
        HYPRE_IJVector ij_x;
        HYPRE_IJVector ij_b;

        // hybrid preconditioner data
        std::deque<std::unique_ptr<AbstractSolver>> D_solvers;
        std::set<int> all_bad_dofs;
        std::vector<std::set<int>> bad_indices_sets;
        std::vector<std::vector<int>> bad_indices_arrays;
        std::vector<std::vector<int>> bad_subdomain_assignments;
        std::vector<std::unordered_map<int, int>> index_mappings;

        Eigen::VectorXd shared_rhs, shared_result;
        Eigen::VectorXd z1, z2, z3;
        Eigen::VectorXd r, p, buffer;

        // factorization helpers
        void partition_ranks(const int rows);
        void copy_matrix_to_hypre(SharedSparseMatrix &sparse_A);
        void copy_matrix_to_hypre(Eigen::SparseMatrix<double> &sparse_A);

        // solve helpers
        void init_hypre_vectors();

        // hybrid preconditioner helpers
        void copy_bad_rows(int i, SharedSparseMatrix &sparse_A);
        void assemble_D(int bad_i, int i, Eigen::SparseMatrix<double> &D);
        void refactorize_from_rows();
        /// Direct solver for a subdomain of the given size
        std::unique_ptr<AbstractSolver> make_subdomain_solver(size_t size, bool llt) const;
        /// Factorize D with the subdomain solver at @p index, falling back from LLT to LDLT
        void compute_subdomain(int index, const Eigen::SparseMatrix<double> &D);
        /// Barrier after a phase where only the subdomain owners work (see parallel_subdomains)
        void subdomain_barrier();
        /// Threads each subdomain owner gives its direct solver
        int subdomain_threads() const;
        void build_index_mappings();
        void decompose_subdomains_to_disjoint_subsets(SharedSparseMatrix &sparse_A);
        void filter_subdomains(SharedSparseMatrix &sparse_A);
        void expand_subdomains_to_strongly_connected(SharedSparseMatrix &sparse_A);
        void share_bad_subdomains();
        void load_balance_subdomains();
        void select_bad_dofs(SharedSparseMatrix &sparse_A);
        void factorize_submatrix(SharedSparseMatrix &sparse_A);

        // matrix multiplication
        void matmul(Eigen::VectorXd &x, Eigen::VectorXd &result);
        double dot(Eigen::VectorXd &x, Eigen::VectorXd &y);

        // preconditioning functions
        void custom_mixed_precond_iter(const HYPRE_Solver &precond, Eigen::VectorXd &r, Eigen::VectorXd &z, SharedVector &vec, MPI_Win &vec_win);
        void amg_precond_iter(const HYPRE_Solver &precond, Eigen::VectorXd &b, Eigen::VectorXd &x);
        void dss_precond_iter(Eigen::VectorXd &z, Eigen::VectorXd &r, Eigen::VectorXd &next_z, SharedVector &vec, MPI_Win &vec_win);

        // MPI helpers
        void create_shared_vec(MPI_Win &win, void *&base_ptr, int size);
        int my_size() { return ends[myid] - starts[myid] + 1; };

        // Krylov solve methods
        /// @return true if the tolerance was reached within max_iterations
        bool pcg_solve(Eigen::VectorXd &rhs, Eigen::VectorXd &result, HYPRE_ParVector &par_b, HYPRE_ParVector &par_x, HYPRE_Solver &precond, SharedVector &vec, MPI_Win &vec_win, int max_iterations);
    };

} // namespace polysolve::linear