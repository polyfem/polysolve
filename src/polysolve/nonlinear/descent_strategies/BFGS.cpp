// L-BFGS solver (Using the LBFGSpp under MIT License).

#include "BFGS.hpp"

namespace polysolve::nonlinear
{

    BFGS::BFGS(const json &solver_params,
               const json &linear_solver_params,
               const double characteristic_length,
               spdlog::logger &logger,
               const int dimension,
               const bool strict_validation)
        : Superclass(solver_params, characteristic_length, logger)
    {
        linear_solver = polysolve::linear::Solver::create(linear_solver_params, logger, strict_validation, dimension);
        if (!linear_solver->is_dense())
            log_and_throw_error(logger, "BFGS linear solver must be dense, instead got {}", linear_solver->name());
    }

    void BFGS::reset(const int ndof)
    {
        Superclass::reset(ndof);
        reset_history(ndof);
    }

    void BFGS::reset_history(const int ndof)
    {
        m_prev_x.resize(0);
        m_prev_grad.resize(ndof);

        hess.setIdentity(ndof, ndof);
    }

    bool BFGS::compute_update_direction(
        Problem &objFunc,
        const TVector &x,
        const TVector &grad,
        TVector &direction)
    {
        if (m_prev_x.size() == 0)
        {
            direction = -grad;
        }
        else
        {
            const TVector y = grad - m_prev_grad;
            const TVector s = x - m_prev_x;
            const double ys = y.dot(s);
            const TVector Bs = hess * s;
            const double sBs = s.dot(Bs);
            // Skip degenerate or nonpositive curvature pairs. Keeping a positive
            // definite approximation also handles repeated iterates safely.
            if (std::isfinite(ys) && std::isfinite(sBs)
                && ys > 1e-10 * s.norm() * y.norm() && sBs > 0)
                hess += (y * y.transpose()) / ys - (Bs * Bs.transpose()) / sBs;

            const Eigen::VectorXi block_mapping = objFunc.block_mapping();
            if (block_mapping.size() > 0)
                linear_solver->set_block_mapping(block_mapping);

            try
            {
                linear_solver->analyze_pattern_dense(hess, hess.rows());
                linear_solver->factorize_dense(hess);
                linear_solver->solve(-grad, direction);
            }
            catch (const std::runtime_error &err)
            {
                m_logger.debug("Unable to factorize Hessian: \"{}\";", err.what());
                return false;
            }

        }

        m_prev_x = x;
        m_prev_grad = grad;

        return true;
    }
} // namespace polysolve::nonlinear
