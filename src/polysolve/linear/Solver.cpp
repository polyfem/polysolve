////////////////////////////////////////////////////////////////////////////////
#include <polysolve/Utils.hpp>

#include "Solver.hpp"
#include "EigenSolver.hpp"
#include "SaddlePointSolver.hpp"
#include "linear-solver-spec.hpp"

#include <jse/jse.h>
#include <spdlog/spdlog.h>

#include <fstream>

#include <Eigen/Sparse>
#ifdef POLYSOLVE_WITH_ACCELERATE
#include <Eigen/AccelerateSupport>
namespace polysolve::linear
{
    namespace
    {
        // Eigen's Accelerate wrapper hands the matrix's raw column arrays to Accelerate. A matrix assembled with
        // insert() or coeffRef() keeps unused slots between its columns, and Accelerate reads those slots as entries:
        // it reports success and returns a wrong solution. Eigen's own solvers skip the slots, so only Accelerate needs
        // this check.
        //
        // We throw instead of compressing a copy ourselves because the copy would cost as much memory as the matrix,
        // while the caller, who owns the matrix, can call makeCompressed() in place for free.
        void require_compressed(const StiffnessMatrix &A)
        {
            if (!A.isCompressed())
            {
                throw std::runtime_error("[EigenDirect] Apple Accelerate solvers need a compressed matrix; call makeCompressed() on it first.");
            }
        }
    } // namespace

    template <>
    void EigenDirect<Eigen::AccelerateLLT<StiffnessMatrix>>::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        require_compressed(A);
        m_Solver.analyzePattern(A);
    }

    template <>
    void EigenDirect<Eigen::AccelerateLLT<StiffnessMatrix>>::factorize(const StiffnessMatrix &A)
    {
        require_compressed(A);
        m_Solver.factorize(A);
        if (m_Solver.info() == Eigen::NumericalIssue)
        {
            throw std::runtime_error("[EigenDirect] NumericalIssue encountered.");
        }
    }

    template <>
    void EigenDirect<Eigen::AccelerateLDLT<StiffnessMatrix>>::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        require_compressed(A);
        m_Solver.analyzePattern(A);
    }

    template <>
    void EigenDirect<Eigen::AccelerateLDLT<StiffnessMatrix>>::factorize(const StiffnessMatrix &A)
    {
        require_compressed(A);
        m_Solver.factorize(A);
        if (m_Solver.info() == Eigen::NumericalIssue)
        {
            throw std::runtime_error("[EigenDirect] NumericalIssue encountered.");
        }
    }
} // namespace polysolve::linear
#endif
#ifdef POLYSOLVE_WITH_CHOLMOD
#include <Eigen/CholmodSupport>
#endif
#ifdef POLYSOLVE_WITH_UMFPACK
#include <Eigen/UmfPackSupport>
#endif
#ifdef POLYSOLVE_WITH_SPQR
#include <Eigen/SPQRSupport>
namespace polysolve::linear
{
    template <>
    void EigenDirect<Eigen::SPQR<StiffnessMatrix>>::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        m_Solver.compute(A);
    }
    template <>
    void EigenDirect<Eigen::SPQR<StiffnessMatrix>>::factorize(const StiffnessMatrix &A)
    {
        m_Solver.compute(A);
        if (m_Solver.info() == Eigen::NumericalIssue)
        {
            throw std::runtime_error("[EigenDirect] NumericalIssue encountered.");
        }
    }
} // namespace polysolve::linear
#endif
#ifdef POLYSOLVE_WITH_SUPERLU
#include <Eigen/SuperLUSupport>
#endif
#ifdef POLYSOLVE_WITH_MKL
#ifndef POLYSOLVE_LARGE_INDEX
// Eigen's PardisoSupport only specializes for int/long long indices, not the
// std::ptrdiff_t (long) StiffnessMatrix used with POLYSOLVE_LARGE_INDEX.
#include <Eigen/PardisoSupport>
#endif
#endif
#ifdef POLYSOLVE_WITH_PARDISO
#include "Pardiso.hpp"
#endif
#ifdef POLYSOLVE_WITH_HYPRE
#include "HypreSolver.hpp"
#endif
#ifdef POLYSOLVE_WITH_AMGCL
#include "AMGCL.hpp"
#endif
#ifdef POLYSOLVE_WITH_CUSOLVER
#include "CuSolverDN.cuh"
#endif
#ifdef POLYSOLVE_WITH_MAS
#include "MASSolver.hpp"
#endif
#ifdef POLYSOLVE_WITH_CPU_HYBRID
#include "CPUHybridSolver.hpp"
#endif
#ifdef POLYSOLVE_WITH_GPU_HYBRID
#include "GPUHybridSolver.hpp"
#endif
#ifdef POLYSOLVE_WITH_CUDSS
#include "cuDSS.hpp"
#endif

#include <unsupported/Eigen/IterativeSolvers>

////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{
    using polysolve::StiffnessMatrix;

    void Solver::apply_default_solver(json &rules, const std::string &prefix)
    {
        // set default wrt availability
        for (int i = 0; i < rules.size(); i++)
        {
            if (rules[i]["pointer"] == prefix + "/solver")
            {
                rules[i]["default"] = default_solver();
                rules[i]["options"] = available_solvers();
            }
            else if (rules[i]["pointer"] == prefix + "/precond")
            {
                rules[i]["default"] = default_precond();
                rules[i]["options"] = available_preconds();
            }
        }
    }

    void Solver::select_valid_solver(json &params, spdlog::logger &logger)
    {
        // if solver is an array, pick the first available
        const auto lin_solver_ptr = "/solver"_json_pointer;
        if (params.contains(lin_solver_ptr) && params[lin_solver_ptr].is_array())
        {
            const std::vector<std::string> solvers = params[lin_solver_ptr];
            const std::vector<std::string> available_solvers = Solver::available_solvers();
            std::string accepted_solver = "";
            for (const std::string &solver : solvers)
            {
                if (std::find(available_solvers.begin(), available_solvers.end(), solver) != available_solvers.end())
                {
                    accepted_solver = solver;
                    break;
                }
            }
            if (!accepted_solver.empty())
                logger.info("Solver {} is the highest priority available solver; using it.", accepted_solver);
            else
                logger.warn("No valid solver found in the list of specified solvers!");
            params[lin_solver_ptr] = accepted_solver;
        }

        // Fallback to default linear solver if the specified solver is invalid
        // NOTE: I do not know why .value() causes a segfault only on Windows
        // const bool fallback_solver = params.value("/enable_overwrite_solver"_json_pointer, false);
        const bool fallback_solver =
            params.contains("/enable_overwrite_solver"_json_pointer)
                ? params.at("/enable_overwrite_solver"_json_pointer).get<bool>()
                : false;
        if (fallback_solver)
        {
            const std::vector<std::string> ss = Solver::available_solvers();
            std::string s_json = "null";
            if (!params.contains(lin_solver_ptr) || !params[lin_solver_ptr].is_string()
                || std::find(ss.begin(), ss.end(), s_json = params[lin_solver_ptr].get<std::string>()) == ss.end())
            {
                logger.warn("Solver {} is invalid, falling back to {}", s_json, Solver::default_solver());
                params[lin_solver_ptr] = Solver::default_solver();
            }
        }
    }

    std::unique_ptr<Solver> Solver::create(const json &params_in, spdlog::logger &logger, const bool strict_validation, const int dimension)
    {
        json params = params_in; // mutable copy

        // Picks the solver of an array, or falls back to the default one (with its messages),
        // before validation.
        select_valid_solver(params, logger);

        params = validate_and_inject_defaults(
            params, "linear solver", strict_validation,
            [] {
                json rules = jse::embed::linear_spec::solver_spec::spec();
                apply_default_solver(rules);
                return rules;
            },
            logger);

        auto res = create(params["solver"], params["precond"]);
        res->set_block_size(dimension);
        res->set_parameters(params);

        return res;
    }

    ////////////////////////////////////////////////////////////////////////////////

#if EIGEN_VERSION_AT_LEAST(3, 3, 0)

// Magic macro because C++ has no introspection
#define ENUMERATE_PRECOND(HelperFunctor, SolverType, default_precond, precond, name)                                \
    do                                                                                                              \
    {                                                                                                               \
        using namespace Eigen;                                                                                      \
        if (precond == "Eigen::IdentityPreconditioner")                                                             \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           IdentityPreconditioner>::type>(name);                    \
        }                                                                                                           \
        else if (precond == "Eigen::DiagonalPreconditioner")                                                        \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           DiagonalPreconditioner<double>>::type>(name);            \
        }                                                                                                           \
        else if (precond == "Eigen::IncompleteCholesky")                                                            \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           IncompleteCholesky<double>>::type>(name);                \
        }                                                                                                           \
        else if (precond == "Eigen::LeastSquareDiagonalPreconditioner")                                             \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           LeastSquareDiagonalPreconditioner<double>>::type>(name); \
        }                                                                                                           \
        else if (precond == "Eigen::IncompleteLUT")                                                                 \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           IncompleteLUT<double>>::type>(name);                     \
        }                                                                                                           \
        else                                                                                                        \
        {                                                                                                           \
            return std::make_unique<typename HelperFunctor<SolverType,                                              \
                                                           default_precond>::type>(name);                           \
        }                                                                                                           \
    } while (0)

#else

    // Magic macro because C++ has no introspection
#define ENUMERATE_PRECOND(HelperFunctor, SolverType, default_precond, precond)                       \
    do                                                                                               \
    {                                                                                                \
        using namespace Eigen;                                                                       \
        if (precond == "Eigen::IdentityPreconditioner")                                              \
        {                                                                                            \
            return std::make_unique<typename HelperFunctor<SolverType,                               \
                                                           IdentityPreconditioner>::type>();         \
        }                                                                                            \
        else if (precond == "Eigen::DiagonalPreconditioner")                                         \
        {                                                                                            \
            return std::make_unique<typename HelperFunctor<SolverType,                               \
                                                           DiagonalPreconditioner<double>>::type>(); \
        }                                                                                            \
        else if (precond == "Eigen::IncompleteCholesky")                                             \
        {                                                                                            \
            return std::make_unique<typename HelperFunctor<SolverType,                               \
                                                           IncompleteCholesky<double>>::type>();     \
        }                                                                                            \
        else if (precond == "Eigen::IncompleteLUT")                                                  \
        {                                                                                            \
            return std::make_unique<typename HelperFunctor<SolverType,                               \
                                                           IncompleteLUT<double>>::type>();          \
        }                                                                                            \
        else                                                                                         \
        {                                                                                            \
            return std::make_unique<typename HelperFunctor<SolverType,                               \
                                                           default_precond>::type>();                \
        }                                                                                            \
    } while (0)

#endif

    // -----------------------------------------------------------------------------

#define RETURN_DIRECT_SOLVER_PTR(EigenSolver, Name)      \
    do                                                   \
    {                                                    \
        return std::make_unique<EigenDirect<EigenSolver< \
            polysolve::linear::StiffnessMatrix>>>(Name); \
    } while (0)

#define RETURN_DIRECT_DENSE_SOLVER_PTR(EigenSolver, Name)     \
    do                                                        \
    {                                                         \
        return std::make_unique<EigenDenseSolver<EigenSolver< \
            Eigen::MatrixXd>>>(Name);                         \
    } while (0)

    ////////////////////////////////////////////////////////////////////////////////

    namespace
    {

        // Eigen::SparseQR (unlike Eigen::SparseLU) has no default OrderingType, so it cannot
        // be used directly with RETURN_DIRECT_SOLVER_PTR, which only supplies the matrix type.
        // This alias fills in the default ordering explicitly.
        template <typename MatrixType>
        using SparseQRWithDefaultOrdering = Eigen::SparseQR<MatrixType, Eigen::COLAMDOrdering<typename MatrixType::StorageIndex>>;

        template <template <class, class> class SparseSolver, typename Precond>
        struct MakeSolver
        {
            typedef EigenIterative<SparseSolver<StiffnessMatrix, Precond>> type;
        };

        template <template <class, int, class> class SparseSolver, typename Precond>
        struct MakeSolverSym
        {
            typedef EigenIterative<SparseSolver<StiffnessMatrix,
                                                Eigen::Lower | Eigen::Upper, Precond>>
                type;
        };

        // -----------------------------------------------------------------------------

        template <
            template <class, class> class SolverType,
            typename default_precond = Eigen::DiagonalPreconditioner<double>>
        struct PrecondHelper
        {
            static std::unique_ptr<Solver> create(const std::string &arg, const std::string &name)
            {
                ENUMERATE_PRECOND(MakeSolver, SolverType, default_precond, arg, name);
            }
        };

        template <
            template <class, int, class> class SolverType,
            typename default_precond = Eigen::DiagonalPreconditioner<double>>
        struct PrecondHelperSym
        {
            static std::unique_ptr<Solver> create(const std::string &arg, const std::string &name)
            {
                ENUMERATE_PRECOND(MakeSolverSym, SolverType, default_precond, arg, name);
            }
        };

    } // anonymous namespace

    ////////////////////////////////////////////////////////////////////////////////

    // Static constructor
    std::unique_ptr<Solver> Solver::create(const std::string &solver, const std::string &precond)
    {
        using namespace Eigen;

        if (solver.empty() || solver == "Eigen::SimplicialLDLT")
        {
            RETURN_DIRECT_SOLVER_PTR(SimplicialLDLT, "Eigen::SimplicialLDLT");
        }
        else if (solver == "Eigen::SimplicialLLT")
        {
            RETURN_DIRECT_SOLVER_PTR(SimplicialLLT, "Eigen::SimplicialLLT");
        }
        else if (solver == "Eigen::SparseLU")
        {
            RETURN_DIRECT_SOLVER_PTR(SparseLU, "Eigen::SparseLU");
        }
        else if (solver == "Eigen::SparseQR")
        {
            RETURN_DIRECT_SOLVER_PTR(SparseQRWithDefaultOrdering, "Eigen::SparseQR");
#ifdef POLYSOLVE_WITH_ACCELERATE
        }
        else if (solver == "Eigen::AccelerateLLT")
        {
            RETURN_DIRECT_SOLVER_PTR(AccelerateLLT, "Eigen::AccelerateLLT");
        }
        else if (solver == "Eigen::AccelerateLDLT")
        {
            RETURN_DIRECT_SOLVER_PTR(AccelerateLDLT, "Eigen::AccelerateLDLT");
#endif
#ifdef POLYSOLVE_WITH_CHOLMOD
        }
        else if (solver == "Eigen::CholmodSupernodalLLT")
        {
            RETURN_DIRECT_SOLVER_PTR(CholmodSupernodalLLT, "Eigen::CholmodSupernodalLLT");
        }
        else if (solver == "Eigen::CholmodDecomposition")
        {
            RETURN_DIRECT_SOLVER_PTR(CholmodDecomposition, "Eigen::CholmodDecomposition");
        }
        else if (solver == "Eigen::CholmodSimplicialLLT")
        {
            RETURN_DIRECT_SOLVER_PTR(CholmodSimplicialLLT, "Eigen::CholmodSimplicialLLT");
        }
        else if (solver == "Eigen::CholmodSimplicialLDLT")
        {
            RETURN_DIRECT_SOLVER_PTR(CholmodSimplicialLDLT, "Eigen::CholmodSimplicialLDLT");
#endif
#ifdef POLYSOLVE_WITH_UMFPACK
#ifndef POLYSOLVE_LARGE_INDEX
        }
        else if (solver == "Eigen::UmfPackLU")
        {
            RETURN_DIRECT_SOLVER_PTR(UmfPackLU, "Eigen::UmfPackLU");
#endif
#endif
#ifdef POLYSOLVE_WITH_SUPERLU
        }
        else if (solver == "Eigen::SuperLU")
        {
            RETURN_DIRECT_SOLVER_PTR(SuperLU, "Eigen::SuperLU");
#endif
#ifdef POLYSOLVE_WITH_SPQR
        }
        else if (solver == "Eigen::SPQR")
        {
            RETURN_DIRECT_SOLVER_PTR(SPQR, "Eigen::SPQR");
#endif
#ifdef POLYSOLVE_WITH_MKL
#ifndef POLYSOLVE_LARGE_INDEX
        }
        else if (solver == "Eigen::PardisoLLT")
        {
            RETURN_DIRECT_SOLVER_PTR(PardisoLLT, "Eigen::PardisoLLT");
        }
        else if (solver == "Eigen::PardisoLDLT")
        {
            RETURN_DIRECT_SOLVER_PTR(PardisoLDLT, "Eigen::PardisoLDLT");
        }
        else if (solver == "Eigen::PardisoLU")
        {
            RETURN_DIRECT_SOLVER_PTR(PardisoLU, "Eigen::PardisoLU");
#endif
#endif
#ifdef POLYSOLVE_WITH_PARDISO
        }
        else if (solver == "Pardiso")
        {
            return std::make_unique<Pardiso>();
#endif
#ifdef POLYSOLVE_WITH_CUSOLVER
        }
        else if (solver == "cuSolverDN")
        {
            return std::make_unique<CuSolverDN<double>>();
        }
        else if (solver == "cuSolverDN_float")
        {
            return std::make_unique<CuSolverDN<float>>();
#endif
#ifdef POLYSOLVE_WITH_MAS
        }
        else if (solver == "MAS")
        {
            return std::make_unique<MASSolver>();
#endif
#ifdef POLYSOLVE_WITH_GPU_HYBRID
        }
        else if (solver == "GPUHybrid")
        {
            return std::make_unique<GPUHybridSolver>();
#endif
#ifdef POLYSOLVE_WITH_CPU_HYBRID
        }
        else if (solver == "CPUHybrid")
        {
            return std::make_unique<CPUHybridSolver>();
#endif
#ifdef POLYSOLVE_WITH_CUDSS
        }
        else if (solver == "cuDSS")
        {
            return std::make_unique<cuDSSSolver>();
#endif
#ifdef POLYSOLVE_WITH_HYPRE
        }
        else if (solver == "Hypre")
        {
            return std::make_unique<HypreSolver>();
#endif
#ifdef POLYSOLVE_WITH_AMGCL
        }
        else if (solver == "AMGCL")
        {
            return std::make_unique<AMGCL>();
#endif
#if EIGEN_VERSION_AT_LEAST(3, 3, 0)
            // Available only with Eigen 3.3.0 and newer
#ifndef POLYSOLVE_LARGE_INDEX
        }
        else if (solver == "Eigen::LeastSquaresConjugateGradient")
        {
            return PrecondHelper<BiCGSTAB, LeastSquareDiagonalPreconditioner<double>>::create(precond, "Eigen::LeastSquaresConjugateGradient");
        }
        else if (solver == "Eigen::DGMRES")
        {
            return PrecondHelper<DGMRES>::create(precond, "Eigen::DGMRES");
#endif
#endif
#ifndef POLYSOLVE_LARGE_INDEX
        }
        else if (solver == "Eigen::ConjugateGradient")
        {
            return PrecondHelperSym<ConjugateGradient>::create(precond, "Eigen::ConjugateGradient");
        }
        else if (solver == "Eigen::BiCGSTAB")
        {
            return PrecondHelper<BiCGSTAB>::create(precond, "Eigen::BiCGSTAB");
        }
        else if (solver == "Eigen::GMRES")
        {
            return PrecondHelper<GMRES>::create(precond, "Eigen::GMRES");
        }
        else if (solver == "Eigen::MINRES")
        {
            return PrecondHelperSym<MINRES>::create(precond, "Eigen::MINRES");
#endif
        }
        else if (solver == "SaddlePointSolver")
        {
            return std::make_unique<SaddlePointSolver>();
        }
        /////DENSE Eigen
        else if (solver == "Eigen::PartialPivLU")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(PartialPivLU, "Eigen::PartialPivLU");
        }
        else if (solver == "Eigen::FullPivLU")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(FullPivLU, "Eigen::FullPivLU");
        }
        else if (solver == "Eigen::HouseholderQR")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(HouseholderQR, "Eigen::HouseholderQR");
        }
        else if (solver == "Eigen::ColPivHouseholderQR")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(ColPivHouseholderQR, "Eigen::ColPivHouseholderQR");
        }
        else if (solver == "Eigen::FullPivHouseholderQR")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(FullPivHouseholderQR, "Eigen::FullPivHouseholderQR");
        }
        else if (solver == "Eigen::CompleteOrthogonalDecomposition")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(CompleteOrthogonalDecomposition, "Eigen::CompleteOrthogonalDecomposition");
        }
        else if (solver == "Eigen::LLT")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(LLT, "Eigen::LLT");
        }
        else if (solver == "Eigen::LDLT")
        {
            RETURN_DIRECT_DENSE_SOLVER_PTR(LDLT, "Eigen::LDLT");
        }
        // else if (solver == "Eigen::BDCSVD")
        // {
        //     RETURN_DIRECT_DENSE_SOLVER_PTR(BDCSVD, "Eigen::BDCSVD");
        // }
        // else if (solver == "Eigen::JacobiSVD")
        // {
        //     RETURN_DIRECT_DENSE_SOLVER_PTR(JacobiSVD, "Eigen::JacobiSVD");
        // }
        throw std::runtime_error("Unrecognized solver type: " + solver);
    }

    ////////////////////////////////////////////////////////////////////////////////

    // List available solvers
    std::vector<std::string> Solver::available_solvers()
    {
        return {{
            "Eigen::SimplicialLDLT",
            "Eigen::SimplicialLLT",
            "Eigen::SparseLU",
            "Eigen::SparseQR",
#ifdef POLYSOLVE_WITH_ACCELERATE
            "Eigen::AccelerateLLT",
            "Eigen::AccelerateLDLT",
#endif
#ifdef POLYSOLVE_WITH_CHOLMOD
            "Eigen::CholmodSupernodalLLT",
            "Eigen::CholmodDecomposition",
            "Eigen::CholmodSimplicialLLT",
            "Eigen::CholmodSimplicialLDLT",
#endif
#ifdef POLYSOLVE_WITH_UMFPACK
#ifndef POLYSOLVE_LARGE_INDEX
            "Eigen::UmfPackLU",
#endif
#endif
#ifdef POLYSOLVE_WITH_SUPERLU
            "Eigen::SuperLU",
#endif
#ifdef POLYSOLVE_WITH_SPQR
            "Eigen::SPQR",
#endif
#ifdef POLYSOLVE_WITH_MKL
#ifndef POLYSOLVE_LARGE_INDEX
            "Eigen::PardisoLLT",
            "Eigen::PardisoLDLT",
            "Eigen::PardisoLU",
#endif
#endif
#ifdef POLYSOLVE_WITH_PARDISO
            "Pardiso",
#endif
#ifdef POLYSOLVE_WITH_CUSOLVER
            "cuSolverDN",
            "cuSolverDN_float",
#endif
#ifdef POLYSOLVE_WITH_MAS
            "MAS",
#endif
#ifdef POLYSOLVE_WITH_GPU_HYBRID
            "GPUHybrid",
#endif
#ifdef POLYSOLVE_WITH_CPU_HYBRID
            "CPUHybrid",
#endif
#ifdef POLYSOLVE_WITH_CUDSS
            "cuDSS",
#endif
#ifdef POLYSOLVE_WITH_HYPRE
            "Hypre",
#endif
#ifdef POLYSOLVE_WITH_AMGCL
            "AMGCL",
#endif
#if EIGEN_VERSION_AT_LEAST(3, 3, 0)
#ifndef POLYSOLVE_LARGE_INDEX
            "Eigen::LeastSquaresConjugateGradient",
            "Eigen::DGMRES",
#endif
#endif
#ifndef POLYSOLVE_LARGE_INDEX
            "Eigen::ConjugateGradient",
            "Eigen::BiCGSTAB",
            "Eigen::GMRES",
            "Eigen::MINRES",
#endif
            "Eigen::PartialPivLU",
            "Eigen::FullPivLU",
            "Eigen::HouseholderQR",
            "Eigen::ColPivHouseholderQR",
            "Eigen::FullPivHouseholderQR",
            "Eigen::CompleteOrthogonalDecomposition",
            "Eigen::LLT",
            "Eigen::LDLT"
            // "Eigen::BDCSVD",
            // "Eigen::JacobiSVD"
        }};
    }

    std::string Solver::default_solver()
    {
        // return "Eigen::BiCGSTAB";
#ifdef POLYSOLVE_WITH_PARDISO
        return "Pardiso";
#else
#ifdef POLYSOLVE_WITH_ACCELERATE
        return "Eigen::AccelerateLDLT";
#else
#ifdef POLYSOLVE_WITH_HYPRE
        return "Hypre";
#else
        return "Eigen::BiCGSTAB";
#endif
#endif
#endif
    }

    // -----------------------------------------------------------------------------

    // List available preconditioners
    std::vector<std::string> Solver::available_preconds()
    {
        return {{
            "Eigen::IdentityPreconditioner",
            "Eigen::DiagonalPreconditioner",
            "Eigen::IncompleteCholesky",
#if EIGEN_VERSION_AT_LEAST(3, 3, 0)
            "Eigen::LeastSquareDiagonalPreconditioner",
#endif
#ifndef POLYSOLVE_LARGE_INDEX
            "Eigen::IncompleteLUT",
#endif
        }};
    }

    std::string Solver::default_precond()
    {
        return "Eigen::DiagonalPreconditioner";
    }

    ////////////////////////////////////////////////////////////////////////////////

} // namespace polysolve::linear
