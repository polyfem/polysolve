#include "SaddlePointSolver.hpp"

#include <unsupported/Eigen/SparseExtra>

#include <stdexcept>
#include <string>

////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{
    namespace
    {
        void diag(const Eigen::VectorXd &V, StiffnessMatrix &X)
        {
            // clear and resize output
            Eigen::SparseMatrix<double, Eigen::RowMajor> dyn_X(V.size(), V.size());
            dyn_X.reserve(V.size());
            // loop over non-zeros
            for (int i = 0; i < V.size(); i++)
            {
                dyn_X.coeffRef(i, i) += V[i];
            }
            X = StiffnessMatrix(dyn_X);
        }

        void compute_solution(const int i, const Eigen::VectorXd &alphau, const Eigen::VectorXd &alphap,
                              const std::vector<Eigen::VectorXd> &yu, const std::vector<Eigen::VectorXd> &yp,
                              const StiffnessMatrix &Wm, const StiffnessMatrix &Wc,
                              Eigen::Ref<Eigen::VectorXd> result)
        {
            // yu = alphau(1) * iters{1}.yu;
            // yp = alphap(1) * iters{1}.yp;
            Eigen::VectorXd yuf = alphau(0) * yu[0];
            Eigen::VectorXd ypf = alphap(0) * yp[0];

            for (int j = 1; j < i; ++j)
            {
                // yu = yu + alphau(j) * iters{j}.yu;
                // yp = yp + alphap(j) * iters{j}.yp;

                yuf += alphau(j) * yu[j];
                ypf += alphap(j) * yp[j];
            }

            yuf = Wm * yuf;
            ypf = Wc * ypf;

            result.resize(yuf.size() + ypf.size());
            result.topRows(yuf.size()) = yuf;
            result.bottomRows(ypf.size()) = ypf;
        }
    } // namespace

    ////////////////////////////////////////////////////////////////////////////////

    SaddlePointSolver::SaddlePointSolver()
    {
        precond_num_ = 0;
        conv_tol_ = 1e-8;
        max_iter_ = 50;

#ifdef POLYSOLVE_LARGE_INDEX
        asymmetric_solver_name_ = "Eigen::SparseLU";
        symmetric_solver_name_ = "Eigen::SimplicialLDLT";
#else
        asymmetric_solver_name_ = "Eigen::GMRES";
        symmetric_solver_name_ = "Eigen::GMRES";
#endif

        asymmetric_solver_params_ = {{asymmetric_solver_name_, {{"tolerance", 1e-4}}}};
        symmetric_solver_params_ = {{symmetric_solver_name_, {{"tolerance", 1e-4}}}};
    }

    // Set solver parameters
    void SaddlePointSolver::set_parameters(const json &params)
    {
        if (params.contains("SaddlePointSolver")) // from the JSON settings
            set_parameters(params["SaddlePointSolver"]);

        if (params.contains("max_iter"))
        {
            max_iter_ = params["max_iter"];
        }

        if (params.contains("conv_tol"))
        {
            conv_tol_ = params["conv_tol"];
        }
        else if (params.contains("tolerance"))
        {
            conv_tol_ = params["tolerance"];
        }

        if (params.contains("asymmetric_solver_name"))
        {
            asymmetric_solver_name_ = params["asymmetric_solver_name"].get<std::string>();
        }

        if (params.contains("asymmetric_solver_params"))
        {
            asymmetric_solver_params_ = params["asymmetric_solver_params"];
        }

        if (params.contains("symmetric_solver_name"))
        {
            symmetric_solver_name_ = params["symmetric_solver_name"].get<std::string>();
        }

        if (params.contains("symmetric_solver_params"))
        {
            symmetric_solver_params_ = params["symmetric_solver_params"];
        }
    }

    void SaddlePointSolver::get_info(json &params) const
    {
        params["num_iterations"] = num_iterations_;
        params["final_res_norm"] = final_res_norm_; // relative to the right-hand side
    }

    ////////////////////////////////////////////////////////////////////////////////

    void SaddlePointSolver::factorize(const StiffnessMatrix &Ain)
    {
        factorized_ = false;
        if (Ain.rows() != Ain.cols() || !Ain.coeffs().allFinite())
            throw std::invalid_argument("[SaddlePointSolver] expected a finite square matrix");
        if (precond_num_ <= 0 || precond_num_ > Ain.rows())
            throw std::invalid_argument("[SaddlePointSolver] the first block has " + std::to_string(precond_num_)
                                        + " rows, out of " + std::to_string(Ain.rows()));
        Ain_ = Ain;
        // A = M.A(1:ablock-1, 1:ablock-1);
        // B = M.A(1:ablock-1, ablock:end);
        // Bt = M.A(ablock:end, 1:ablock-1);
        // C = M.A(ablock:end, ablock:end);

        const int other_size = Ain.rows() - precond_num_;

        const StiffnessMatrix A = Ain.block(0, 0, precond_num_, precond_num_);
        const StiffnessMatrix B = Ain.block(0, precond_num_, precond_num_, other_size);
        const StiffnessMatrix C = Ain.block(precond_num_, precond_num_, other_size, other_size);

        // Wm = spdiags(sqrt(1./diag(A)), 0, length(A), length(A));
        // Wc = spdiags(sqrt(1./diag(C)), 0, length(C), length(C));
        Eigen::VectorXd Wmd = A.diagonal();
        if ((Wmd.array() <= 0).any())
            throw std::invalid_argument("[SaddlePointSolver] the first block must have a positive diagonal");
        Eigen::VectorXd Wcd = C.diagonal();
        Wmd = (1. / Wmd.array().sqrt()).eval();
        // Wcd = (1. / Wcd.array().sqrt()).eval();

        diag(Wmd, Wm);
        // diag(Wcd, Wc);
        Wc.resize(C.rows(), C.cols());
        Wc.setIdentity();

        As = Wm * A * Wm;
        Bs = Wm * B * Wc;
        BsT = Bs.transpose();
        Cs = Wc * C * Wc;

        Ss = Cs - BsT * Bs;
        if (!As.coeffs().allFinite() || !Bs.coeffs().allFinite() || !Ss.coeffs().allFinite())
            throw std::runtime_error("[SaddlePointSolver] non-finite scaled blocks");
        // A zero column makes this symmetric preconditioner singular. Some
        // iterative inner solvers cannot recover from its zero diagonal.
        for (int j = 0; j < Ss.outerSize(); ++j)
        {
            bool nonzero = false;
            for (StiffnessMatrix::InnerIterator it(Ss, j); it; ++it)
                nonzero = nonzero || it.value() != 0;
            if (!nonzero)
                throw std::runtime_error("[SaddlePointSolver] singular approximate Schur block");
        }
        factorized_ = true;
    }

    ////////////////////////////////////////////////////////////////////////////////

    void SaddlePointSolver::solve(const Eigen::Ref<const VectorXd> rhs, Eigen::Ref<VectorXd> result)
    {
        assert(rhs.cols() == 1);
        result.setZero();
        num_iterations_ = 0;
        final_res_norm_ = std::numeric_limits<double>::infinity();
        if (!factorized_ || rhs.size() != Ain_.rows() || result.size() != Ain_.cols() || !rhs.allFinite())
            throw std::invalid_argument("[SaddlePointSolver] invalid factorization, RHS or solution dimensions");
        const double rhs_norm = rhs.stableNorm();
        if (rhs_norm == 0)
        {
            final_res_norm_ = 0;
            return;
        }
        const Eigen::VectorXd Rm = rhs.block(0, 0, precond_num_, 1);
        const Eigen::VectorXd Rc = rhs.block(precond_num_, 0, rhs.size() - precond_num_, 1);

        const Eigen::VectorXd Rms = Wm * Rm;
        const Eigen::VectorXd Rcs = Wc * Rc;

        Eigen::VectorXd currentRms = Rms;
        Eigen::VectorXd currentRcs = Rcs;

        Eigen::VectorXd Rcst, Rmst;

        std::vector<Eigen::VectorXd> yu, yp, Rmu, Rmp, Rcu, Rcp;
        Eigen::VectorXd alphau;
        Eigen::VectorXd alphap;

        auto asymmetric_solver = Solver::create(asymmetric_solver_name_, "");
        auto symmetric_solver = Solver::create(symmetric_solver_name_, "");
        asymmetric_solver->set_parameters(asymmetric_solver_params_);
        symmetric_solver->set_parameters(symmetric_solver_params_);

        const auto checked_solve = [](Solver &solver, const json &params,
                                      const Eigen::VectorXd &b, Eigen::VectorXd &x) {
            if (!b.allFinite())
                throw std::runtime_error("[SaddlePointSolver] non-finite inner RHS");
            solver.solve(b, x);
            json info;
            solver.get_info(info);
            const json &settings = params.contains(solver.name()) ? params.at(solver.name()) : params;
            const double tolerance = settings.value("tolerance", 1e-4);
            if (!x.allFinite() || (info.contains("solver_error")
                && (!info["solver_error"].is_number()
                    || !std::isfinite(info["solver_error"].get<double>())
                    || info["solver_error"].get<double>() > tolerance)))
                throw std::runtime_error("[SaddlePointSolver] inner solve failed: " + solver.name());
        };

        if (Ss.rows() > 0) // otherwise there is only the first block
        {
            symmetric_solver->analyze_pattern(Ss, Ss.rows());
            symmetric_solver->factorize(Ss);
        }

        int i;
        for (i = 0; i < max_iter_; ++i)
        {
            yu.emplace_back(Rm.size());
            yp.emplace_back(Rc.size());

            yu[i].setZero();
            yp[i].setZero();

            // 1
            //  iters{i}.yu = gmres(As, iters{i}.Rms, iter_gmrs, eps_gm, outer_iter_gmrs);
            asymmetric_solver->analyze_pattern(As, As.rows());
            asymmetric_solver->factorize(As);
            assert(currentRms.size() == yu[i].size());
            checked_solve(*asymmetric_solver, asymmetric_solver_params_, currentRms, yu[i]);

            // 2
            // Rcst = iters{i}.Rcs - Bs' * iters{i}.yu;
            Rcst = currentRcs - BsT * yu[i];

            // 3
            // iters{i}.yp = bicgstab(Ss, Rcst, eps_cg, 10000);
            assert(Rcst.size() == yp[i].size());
            if (Ss.rows() > 0)
                checked_solve(*symmetric_solver, symmetric_solver_params_, Rcst, yp[i]);

            // 4
            // Rmst = iters{i}.Rms - Bs*iters{i}.yp;
            Rmst = currentRms - Bs * yp[i];

            // 5
            //  iters{i}.yu = gmres(As, Rmst, iter_gmrs, eps_gm, outer_iter_gmrs);
            assert(Rmst.size() == yu[i].size());
            yu[i].setZero();
            checked_solve(*asymmetric_solver, asymmetric_solver_params_, Rmst, yu[i]);

            // update
            Rmu.emplace_back(As * yu[i]);
            Rmp.emplace_back(Bs * yp[i]);
            Rcu.emplace_back(BsT * yu[i]);
            Rcp.emplace_back(Cs * yp[i]);

            Eigen::MatrixXd Auu = Eigen::MatrixXd::Zero(i + 1, i + 1);
            Eigen::MatrixXd Aup = Eigen::MatrixXd::Zero(i + 1, i + 1);
            Eigen::MatrixXd Apu = Eigen::MatrixXd::Zero(i + 1, i + 1);
            Eigen::MatrixXd App = Eigen::MatrixXd::Zero(i + 1, i + 1);

            Eigen::VectorXd bu = Eigen::VectorXd::Zero(i + 1);
            Eigen::VectorXd bp = Eigen::VectorXd::Zero(i + 1);

            for (int k = 0; k <= i; ++k)
            {
                for (int j = 0; j <= i; ++j)
                {
                    Auu(k, j) = Rmu[k].dot(Rmu[j]) + Rcu[k].dot(Rcu[j]);
                    Aup(k, j) = Rmu[k].dot(Rmp[j]) + Rcu[k].dot(Rcp[j]);
                    Apu(k, j) = Rmp[k].dot(Rmu[j]) + Rcp[k].dot(Rcu[j]);
                    App(k, j) = Rmp[k].dot(Rmp[j]) + Rcp[k].dot(Rcp[j]);
                }

                bu(k) = Rms.dot(Rmu[k]) + Rcs.dot(Rcu[k]);
                bp(k) = Rms.dot(Rmp[k]) + Rcs.dot(Rcp[k]);
            }

            // Ao = [Auu Aup; Apu App];
            // bo = [bu; bp];
            Eigen::MatrixXd A(2 * (i + 1), 2 * (i + 1));
            Eigen::VectorXd b(2 * (i + 1));

            A.topLeftCorner(i + 1, i + 1) = Auu;
            A.topRightCorner(i + 1, i + 1) = Aup;
            A.bottomLeftCorner(i + 1, i + 1) = Apu;
            A.bottomRightCorner(i + 1, i + 1) = App;

            b.topRows(i + 1) = bu;
            b.bottomRows(i + 1) = bp;

            // alpha = A\b;
            if (!A.allFinite() || !b.allFinite())
                throw std::runtime_error("[SaddlePointSolver] non-finite reduced system");
            const auto decomposition = A.ldlt();
            Eigen::VectorXd alpha = decomposition.solve(b);
            if (decomposition.info() != Eigen::Success || !alpha.allFinite())
                throw std::runtime_error("[SaddlePointSolver] reduced solve failed");
            // small_solver->analyze_pattern(A, A.rows());
            // small_solver->solve(b, alpha);

            // alphau = alpha(1:i);
            // alphap = alpha(i+1:end);
            alphau = alpha.topRows(i + 1);
            alphap = alpha.bottomRows(i + 1);

            // TODO stopping condition!
            compute_solution(i + 1, alphau, alphap, yu, yp, Wm, Wc, result);
            const double residual_norm = (Ain_ * result - rhs).stableNorm();
            if (!result.allFinite() || !std::isfinite(residual_norm))
                throw std::runtime_error("[SaddlePointSolver] non-finite outer solution or residual");
            final_res_norm_ = residual_norm / rhs_norm;
            num_iterations_ = i + 1;

            if (residual_norm < conv_tol_)
            {
                break;
            }

            // iters{i+1}.Rms = Rms;
            // iters{i+1}.Rcs = Rcs;
            currentRms = Rms;
            currentRcs = Rcs;

            for (int j = 0; j <= i; ++j)
            {
                // iters{i+1}.Rms = iters{i+1}.Rms - alphau(j)*iters{j}.Rmu - alphap(j)*iters{j}.Rmp;
                // iters{i+1}.Rcs = iters{i+1}.Rcs - alphau(j)*iters{j}.Rcu - alphap(j)*iters{j}.Rcp;
                currentRms -= alphau(j) * Rmu[j] + alphap(j) * Rmp[j];
                currentRcs -= alphau(j) * Rcu[j] + alphap(j) * Rcp[j];
            }
        }

        // compute_solution(i, alphau, alphap, yu, yp, Wm, Wc, result);
    }

    ////////////////////////////////////////////////////////////////////////////////

    SaddlePointSolver::~SaddlePointSolver()
    {
    }

} // namespace polysolve::linear
