#ifdef POLYSOLVE_WITH_PARDISO

////////////////////////////////////////////////////////////////////////////////
#include "Pardiso.hpp"
#include <thread>
#ifdef POLYSOLVE_WITH_MKL
#include <mkl_pardiso.h>
#endif
////////////////////////////////////////////////////////////////////////////////
#ifndef POLYSOLVE_WITH_MKL
extern "C"
{
    // PARDISO prototype.
    void pardisoinit(void *, int *, int *, int *, double *, int *);
    void pardiso(void *, int *, int *, int *, int *, int *,
                 double *, int *, int *, int *, int *, int *,
                 int *, double *, double *, int *, double *);
    void pardiso_chkmatrix(int *, int *, double *, int *, int *, int *);
    void pardiso_chkvec(int *, int *, double *, int *);
    void pardiso_printstats(int *, int *, double *, int *, int *, int *,
                            double *, int *);
}
#endif
////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{
    // #define PLOTS_PARDISO

    ////////////////////////////////////////////////////////////////////////////////

    Pardiso::Pardiso()
        : mtype(-1)
    {
        setType(11);
    }

    void Pardiso::setType(int _mtype)
    {
        if (_mtype != 1 && _mtype != 2 && _mtype != -2 && _mtype != 11)
            throw std::runtime_error("[Pardiso] mtype must be that of a real matrix: 1, 2, -2, or 11.");
        release(); // with the old mtype: init() resets pt, the only handle to that memory
        mtype = _mtype;
        init();
    }

    // Set solver parameters
    void Pardiso::set_parameters(const json &params)
    {
        if (params.contains("Pardiso"))
        {
            if (params["Pardiso"].contains("mtype"))
            {
                setType(params["Pardiso"]["mtype"].get<int>());
            }
        }
    }

    void Pardiso::get_info(json &params) const
    {
        params["mem_symbolic_peak"] = iparm[14];
        params["mem_symbolic_perm"] = iparm[15];
        params["mem_numerical_fact"] = iparm[16];
        params["mem_total_peak"] = std::max(iparm[14], iparm[15] + iparm[16]);
        params["num_nonzero_factors"] = iparm[17];
    }

    ////////////////////////////////////////////////////////////////////////////////

    void Pardiso::init()
    {
        if (mtype == -1)
        {
            throw std::runtime_error("[Pardiso] mtype not set.");
        }

        // --------------------------------------------------------------------
        // ..  Setup Pardiso control parameters.
        // --------------------------------------------------------------------

        error = 0;
        solver = 0; // Use sparse direct solver
#ifdef POLYSOLVE_WITH_MKL
        pardisoinit(pt, &mtype, iparm);
#else
        pardisoinit(pt, &mtype, &solver, iparm, dparm, &error);
#endif

        if (error != 0)
        {
            if (error == -10)
            {
                throw std::runtime_error("[Pardiso] No license file found");
            }
            else if (error == -11)
            {
                throw std::runtime_error("[Pardiso] License is expired");
            }
            else if (error == -12)
            {
                throw std::runtime_error("[Pardiso] Wrong username or hostname");
            }
            throw std::runtime_error("[Pardiso] Unknown error in pardisoinit");
        }
        else
        {
            // printf("[Pardiso] License check was successful ... \n");
        }

        // Numbers of processors, value of OMP_NUM_THREADS
        char *var = getenv("OMP_NUM_THREADS");
        int num_procs = 1;
        if (var != NULL)
        {
            sscanf(var, "%d", &num_procs);
        }
        else
        {
            throw std::runtime_error("[Pardiso] Set environment OMP_NUM_THREADS to 1");
        }
        iparm[2] = num_procs;

        maxfct = 1; // Maximum number of numerical factorizations
        mnum = 1;   // Which factorization to use

        msglvl = 0; // Print statistical information
        error = 0;  // Initialize error flag

        //  --------------------------------------------------------------------
        //  .. Initialize the internal solver memory pointer. This is only
        //  necessary for the FIRST call of the PARDISO solver.
        //  --------------------------------------------------------------------
        //  for ( i = 0; i < 64; i++ )
        //  {
        //    pt[i] = 0;
        //  }
    }

    ////////////////////////////////////////////////////////////////////////////////

    // - For symmetric matrices the solver needs only the upper triangular part of the system
    // - Make sure diagonal terms are included, even as zeros (Pardiso claims this is
    //   necessary for best performance).

    namespace
    {

        // Call f(row, column, value) on the entries of K to give to Pardiso, in order. The diagonal
        // entry of every row is one of them even if K does not store it: Pardiso requires it for
        // the symmetric types, and may not terminate without it.
        template <typename Function>
        void forEachEntry(const StiffnessMatrix &K, bool upperOnly, const Function &f)
        {
            for (int r = 0; r < K.rows(); ++r)
            {
                bool has_diagonal = false;
                for (StiffnessMatrix::InnerIterator it(K, r); it; ++it)
                {
                    const int c = it.index();
                    if (upperOnly && c < r)
                        continue;
                    if (c > r && !has_diagonal)
                        f(r, r, 0.);
                    has_diagonal = has_diagonal || c >= r;
                    f(r, c, it.value());
                }
                if (!has_diagonal)
                    f(r, r, 0.);
            }
        }

        // Count number of non-zeros
        int countNonZeros(const StiffnessMatrix &K, bool upperOnly)
        {
            int count = 0;
            forEachEntry(K, upperOnly, [&](int, int, double) { ++count; });
            return count;
        }

        // Compute indices of matrix coeffs in CRS format
        void computeIndices(const StiffnessMatrix &K, Eigen::VectorXi &ia, Eigen::VectorXi &ja, bool upperOnly)
        {
            int count = 0;
            ia.setZero();
            forEachEntry(K, upperOnly, [&](int r, int c, double) {
                ja(count++) = c;
                ia(r + 1) = count;
            });
        }

        // Compute non-zero coefficients and put them in 'a'
        void computeCoeffs(const StiffnessMatrix &K, Eigen::VectorXd &a, bool upperOnly)
        {
            int count = 0;
            forEachEntry(K, upperOnly, [&](int, int, double v) { a(count++) = v; });
        }

    } // anonymous namespace

    ////////////////////////////////////////////////////////////////////////////////

    void Pardiso::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        if (mtype == -1)
        {
            throw std::runtime_error("[Pardiso] mtype not set.");
        }

        numRows = (int)A.rows();
        int nnz = countNonZeros(A, isSymmetric());
        ia.resize(numRows + 1);
        ja.resize(nnz);
        a.resize(nnz);
        computeIndices(A, ia, ja, isSymmetric());
        computeCoeffs(A, a, isSymmetric());

        // Convert matrix from 0-based C-notation to Fortran 1-based notation.
        ia = ia.array() + 1;
        ja = ja.array() + 1;

#ifdef PLOTS_PARDISO
        // --------------------------------------------------------------------
        //  .. pardiso_chk_matrix(...)
        //     Checks the consistency of the given matrix.
        //     Use this functionality only for debugging purposes
        // --------------------------------------------------------------------

        pardiso_chkmatrix(&mtype, &numRows, a.data(), ia.data(), ja.data(), &error);
        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR in consistency of matrix: " + std::to_string(error));
        }
#endif

        // --------------------------------------------------------------------
        // ..  Reordering and Symbolic Factorization.  This step also allocates
        //     all memory that is necessary for the factorization.
        // --------------------------------------------------------------------
        phase = 11;
#ifdef POLYSOLVE_WITH_MKL
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error);
#else
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error, dparm);
#endif
        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR during symbolic factorization: " + std::to_string(error));
        }

#ifdef PLOTS_PARDISO
        printf("\nReordering completed ... ");
        printf("\nNumber of nonzeros in factors  = %d", iparm[17]);
        printf("\nNumber of factorization MFLOPS = %d", iparm[18]);
#endif
    }

    // -----------------------------------------------------------------------------

    void Pardiso::factorize(const StiffnessMatrix &A)
    {
        if (mtype == -1)
        {
            throw std::runtime_error("[Pardiso] mtype not set.");
        }
        assert(ia.size() == A.rows() + 1);

        // Update cached coefficients
        computeCoeffs(A, a, isSymmetric());

        // --------------------------------------------------------------------
        // ..  Numerical factorization.
        // --------------------------------------------------------------------
        phase = 22;
        // iparm[32] = 1; // Compute determinant
#ifdef POLYSOLVE_WITH_MKL
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error);
#else
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error, dparm);
#endif
        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR during numerical factorization: " + std::to_string(error));
        }
#ifdef PLOTS_PARDISO
        printf("\nFactorization completed ... ");
#endif
    }

    ////////////////////////////////////////////////////////////////////////////////

    void Pardiso::solve(const Eigen::Ref<const VectorXd> rhs, Eigen::Ref<VectorXd> result)
    {
        if (mtype == -1)
        {
            throw std::runtime_error("[Pardiso] mtype not set.");
        }
        assert(numRows == rhs.size());
        assert(result.size() == rhs.size());

        double *rhs_ptr = const_cast<double *>(rhs.data());
        result = VectorXd(rhs.size());

#ifdef PLOTS_PARDISO
        // --------------------------------------------------------------------
        // ..  pardiso_chkvec(...)
        //     Checks the given vectors for infinite and NaN values
        //     Input parameters (see PARDISO user manual for a description):
        //     Use this functionality only for debugging purposes
        // --------------------------------------------------------------------

        pardiso_chkvec(&numRows, &nrhs, rhs_ptr, &error);
        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR in right hand side: " + std::to_string(error));
        }

        // --------------------------------------------------------------------
        // .. pardiso_printstats(...)
        //    prints information on the matrix to STDOUT.
        //    Use this functionality only for debugging purposes
        // --------------------------------------------------------------------

        pardiso_printstats(&mtype, &numRows, a.data(), ia.data(), ja.data(), &nrhs, rhs_ptr, &error);
        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR in right hand side: " + std::to_string(error));
        }

#endif
        result.resize(numRows, 1);
        // --------------------------------------------------------------------
        // ..  Back substitution and iterative refinement.
        // --------------------------------------------------------------------
        phase = 33;

        iparm[7] = 1; // Max numbers of iterative refinement steps

#ifdef POLYSOLVE_WITH_MKL
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(), ja.data(),
                &idum, &nrhs, iparm, &msglvl, rhs_ptr, result.data(), &error);
#else
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(), ja.data(),
                &idum, &nrhs, iparm, &msglvl, rhs_ptr, result.data(), &error, dparm);
#endif

        if (error != 0)
        {
            throw std::runtime_error("[Pardiso] ERROR during solution: " + std::to_string(error));
        }
#ifdef PLOTS_PARDISO
        printf("\nSolve completed ... ");
        printf("\nThe solution of the system is: ");
        for (int i = 0; i < numRows; i++)
        {
            printf("\n x [%d] = % f", i, result.data()[i]);
        }
        printf("\n\n");
#endif

        // --------------------------------------------------------------------
        // ..  Back substitution with transposed matrix A^t x=b
        // --------------------------------------------------------------------
        if (!isSymmetric())
        {
            phase = 33;

            iparm[7] = 1;  // Max numbers of iterative refinement steps.
            iparm[11] = 1; // Solving with transpose matrix.

#ifdef POLYSOLVE_WITH_MKL
            pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                    ja.data(), &idum, &nrhs, iparm, &msglvl, rhs_ptr, result.data(), &error);
#else
            pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, a.data(), ia.data(),
                    ja.data(), &idum, &nrhs, iparm, &msglvl, rhs_ptr, result.data(), &error, dparm);
#endif
            if (error != 0)
            {
                throw std::runtime_error("[Pardiso] ERROR during solution: " + std::to_string(error));
            }

#ifdef PLOTS_PARDISO
            printf("\nSolve completed ... ");
            printf("\nThe solution of the system is: ");
            for (int i = 0; i < numRows; i++)
            {
                printf("\n x [%d] = % f", i, result.data()[i]);
            }
            printf("\n");
#endif
        }
    }

    ////////////////////////////////////////////////////////////////////////////////

    void Pardiso::freeNumericalFactorizationMemory()
    {
        phase = 0; // Release internal memory
#ifdef POLYSOLVE_WITH_MKL
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, &ddum, ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error);
#else
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, &ddum, ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error, dparm);
#endif
    }

    ////////////////////////////////////////////////////////////////////////////////

    void Pardiso::release()
    {
        if (ia.size() == 0) // nothing analyzed yet
        {
            return;
        }

        // --------------------------------------------------------------------
        // ..  Termination and release of memory.
        // --------------------------------------------------------------------
        phase = -1; // Release internal memory
#ifdef POLYSOLVE_WITH_MKL
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, &ddum, ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error);
#else
        pardiso(pt, &maxfct, &mnum, &mtype, &phase, &numRows, &ddum, ia.data(),
                ja.data(), &idum, &nrhs, iparm, &msglvl, &ddum, &ddum, &error, dparm);
#endif
        ia.resize(0);
        ja.resize(0);
        a.resize(0);
    }

    Pardiso::~Pardiso()
    {
        release();
    }

} // namespace polysolve::linear

#endif
