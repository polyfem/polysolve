#include "Solver.hpp"

#include "FixedSystem.hpp"
#include "mixed-integer-solver-spec.hpp"

#include <polysolve/Utils.hpp>
#include <polysolve/linear/Solver.hpp>

#include <jse/jse.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>

namespace polysolve::mixed_integer
{
    std::int64_t NearestRounding::propose(int, const double value)
    {
        if (!(std::abs(value) < 9223372036854775808.)) // 2^63; also rejects NaN
            throw std::range_error("[mixed_integer] cannot round " + std::to_string(value) + " to a 64-bit integer");
        return std::llround(value);
    }

    namespace
    {
        RoundingMode rounding_mode_from_name(const std::string &name)
        {
            if (name == "multiple")
                return RoundingMode::Multiple;
            if (name == "iterative")
                return RoundingMode::Iterative;
            if (name == "direct")
                return RoundingMode::Direct;
            if (name == "none")
                return RoundingMode::None;
            throw std::invalid_argument("[mixed_integer] unknown rounding " + name);
        }

        std::string rounding_mode_name(const RoundingMode mode)
        {
            switch (mode)
            {
            case RoundingMode::Multiple:
                return "multiple";
            case RoundingMode::Iterative:
                return "iterative";
            case RoundingMode::Direct:
                return "direct";
            case RoundingMode::None:
                return "none";
            default:
                return "";
            }
        }

        /// A free integer variable and its rounding error
        struct Candidate
        {
            double error;
            int var;
        };

        /// Heap order that puts the smallest error first; ties go to the smallest index, so the
        /// rounding order does not depend on the order of integer_vars.
        bool comes_after(const Candidate &a, const Candidate &b)
        {
            return a.error > b.error || (a.error == b.error && a.var > b.var);
        }

        double max_abs(const Eigen::VectorXd &v)
        {
            return v.size() > 0 ? v.lpNorm<Eigen::Infinity>() : 0.;
        }
    } // namespace

    std::unique_ptr<Solver> Solver::create(
        const json &params_in,
        const json &linear_solver_params,
        spdlog::logger &logger,
        const bool strict_validation)
    {
        const json params = validate_and_inject_defaults(
            params_in.is_null() ? json::object() : params_in, "mixed-integer solver", strict_validation,
            [] { return jse::embed::mixed_integer_spec::solver_spec::spec(); }, logger);

        return std::unique_ptr<Solver>(new Solver(params, linear_solver_params, logger, strict_validation));
    }

    Solver::Solver(
        const json &params,
        const json &linear_solver_params,
        spdlog::logger &logger,
        const bool strict_validation)
        : m_logger(logger)
    {
        m_rounding = rounding_mode_from_name(params["rounding"]);
        m_threshold = params["multiple_rounding_threshold"];
        m_initial_full_solve = params["initial_full_solve"];
        m_final_full_solve = params["final_full_solve"];
        m_full_solve_fallback = params["full_solve_fallback"];
        m_residual_tolerance = params["full_solve_residual_tolerance"];
        m_local_max_iterations = params["local_gauss_seidel"]["max_iterations"];
        m_local_tolerance = params["local_gauss_seidel"]["tolerance"];
        m_cg_max_iterations = params["conjugate_gradient"]["max_iterations"];
        m_cg_tolerance = params["conjugate_gradient"]["tolerance"];

        // The linear solver of the full solves: the caller's choice, else SimplicialLDLT (and
        // not polysolve's default linear solver, which depends on the build and can be
        // iterative).
        json linear_params = linear_solver_params.is_null() ? json::object() : linear_solver_params;
        if (!linear_params.is_object())
            log_and_throw_error(logger, "[mixed_integer] the linear solver parameters must be an object, not {}", linear_params.dump());
        if (!linear_params.contains("solver") || linear_params["solver"].is_null()
            || (linear_params["solver"].is_string() && linear_params["solver"].get<std::string>().empty()))
            linear_params["solver"] = default_linear_solver();
        m_linear_solver = linear::Solver::create(linear_params, logger, strict_validation);
    }

    Solver::~Solver() = default;

    std::string Solver::linear_solver_name() const
    {
        return m_linear_solver->name();
    }

    void Solver::solve(
        const StiffnessMatrix &A,
        const Eigen::VectorXd &b,
        const std::vector<int> &integer_vars,
        Eigen::VectorXd &x,
        RoundingPolicy *policy)
    {
        double time_total = 0;
        StopWatch total_watch("", time_total, m_logger);

        m_rounding_steps = 0;
        m_local_updates = m_cg_updates = m_full_updates = m_unconverged_updates = 0;
        m_local_iterations = m_cg_iterations = m_full_solves = 0;
        m_time_rounding = m_time_local = m_time_cg = m_time_full = m_time_analyze = 0;
        m_pattern_analyzed = false;
        m_solution_is_exact = false;

        FixedSystem system(A, b);
        const int n = system.size();

        std::vector<int> free_integers = integer_vars;
        std::sort(free_integers.begin(), free_integers.end());
        free_integers.erase(std::unique(free_integers.begin(), free_integers.end()), free_integers.end());
        if (!free_integers.empty() && (free_integers.front() < 0 || free_integers.back() >= n))
            throw std::invalid_argument(
                "[mixed_integer] integer variable index out of range [0, " + std::to_string(n) + ")");
        const size_t num_integers = free_integers.size();

        // The tolerances of the iterative levels are relative to the largest entry of the right-hand
        // side or, for a zero one, to the largest change that moving a variable by 1 makes to its equation.
        m_residual_scale = max_abs(b);
        if (m_residual_scale == 0)
            for (int i = 0; i < n; ++i)
                m_residual_scale = std::max(m_residual_scale, std::abs(system.diagonal(i)));

        NearestRounding nearest;
        RoundingPolicy &rounding_policy = policy ? *policy : nearest;

        if (x.size() != n || !x.allFinite())
            x.setZero(n);
        m_in_queue.assign(size_t(n), 0);

        // Relaxed solution
        if (n > 0)
        {
            if (m_initial_full_solve)
            {
                full_solve(system, x);
            }
            else
            {
                std::vector<int> all(n);
                std::iota(all.begin(), all.end(), 0);
                update(system, all, x);
            }
        }
        const double relaxed_energy = system.energy(x);

        // Rounding
        if (m_rounding != RoundingMode::None)
        {
            std::vector<Candidate> candidates;
            candidates.reserve(free_integers.size());
            std::vector<int> chosen, neighbors;
            while (!free_integers.empty())
            {
                {
                    StopWatch watch("", m_time_rounding, m_logger);

                    // Rounding error of every free integer variable, measured from the policy's
                    // proposal: the greedy order is by increasing error.
                    candidates.clear();
                    for (const int var : free_integers)
                    {
                        const double proposal = double(rounding_policy.propose(var, x[var]));
                        candidates.push_back({std::abs(proposal - x[var]), var});
                    }

                    chosen.clear();
                    if (m_rounding == RoundingMode::Direct)
                    {
                        std::sort(candidates.begin(), candidates.end(),
                                  [](const Candidate &a, const Candidate &b) { return comes_after(b, a); });
                        for (const Candidate &c : candidates)
                            chosen.push_back(c.var);
                    }
                    else
                    {
                        // The variable of smallest error, then, with multiple rounding, the next
                        // ones while the sum of their errors stays below the threshold. Rounding
                        // a variable moves it by its error e; if that moves every other variable
                        // by at most e (the a priori estimate of the paper), rounding a set of
                        // total error below 1/2 cannot change the nearest integer of any
                        // variable of the set, so they can be rounded together.
                        std::make_heap(candidates.begin(), candidates.end(), comes_after);
                        double total_error = 0;
                        do
                        {
                            std::pop_heap(candidates.begin(), candidates.end(), comes_after);
                            total_error += candidates.back().error;
                            chosen.push_back(candidates.back().var);
                            candidates.pop_back();
                        } while (m_rounding == RoundingMode::Multiple && !candidates.empty()
                                 && total_error + candidates.front().error < m_threshold);
                    }
                }

                neighbors.clear();
                commit(system, chosen, rounding_policy, x, neighbors);
                free_integers.erase(
                    std::remove_if(free_integers.begin(), free_integers.end(),
                                   [&](const int var) { return system.is_fixed(var); }),
                    free_integers.end());

                // The final full solve would redo the update of the last step
                if (!(free_integers.empty() && m_final_full_solve))
                    update(system, neighbors, x);
            }
        }

        if (m_final_full_solve && !m_solution_is_exact && n > 0)
            full_solve(system, x);

        // The iterative levels never change a fixed variable and the full solve restores them:
        // the integer variables hold exactly the committed integers.
        for (const int var : system.fixed_variables())
            x[var] = system.rhs()[var];

        const double energy = system.energy(x);
        total_watch.stop();

        m_info = json::object();
        m_info["rounding"] = rounding_mode_name(m_rounding);
        m_info["integer_variables"] = num_integers;
        m_info["rounding_steps"] = m_rounding_steps;
        m_info["local_updates"] = m_local_updates;
        m_info["cg_updates"] = m_cg_updates;
        m_info["full_updates"] = m_full_updates;
        m_info["unconverged_updates"] = m_unconverged_updates;
        m_info["local_iterations"] = m_local_iterations;
        m_info["cg_iterations"] = m_cg_iterations;
        m_info["full_solves"] = m_full_solves;
        m_info["relaxed_energy"] = relaxed_energy;
        m_info["energy"] = energy;
        m_info["linear_solver"] = linear_solver_name();
        m_info["time_total"] = time_total;
        m_info["time_rounding"] = m_time_rounding;
        m_info["time_local"] = m_time_local;
        m_info["time_cg"] = m_time_cg;
        m_info["time_full"] = m_time_full;
        m_info["time_analyze"] = m_time_analyze;

        m_logger.debug(
            "[mixed_integer] {} variables, {} integer: {} rounding steps; updates: {} local, {} cg, {} full, {} unconverged; "
            "{} full solves ({}); energy {} (relaxed {}); {:.3g}s",
            n, num_integers, m_rounding_steps, m_local_updates, m_cg_updates, m_full_updates, m_unconverged_updates,
            m_full_solves, linear_solver_name(), energy, relaxed_energy, time_total);
    }

    void Solver::commit(
        FixedSystem &system,
        const std::vector<int> &chosen,
        RoundingPolicy &policy,
        Eigen::VectorXd &x,
        std::vector<int> &neighbors)
    {
        StopWatch watch("", m_time_rounding, m_logger);
        for (const int var : chosen)
        {
            const std::int64_t value = policy.commit(var, x[var]);
            system.fix(var, double(value), x, neighbors);
        }
        ++m_rounding_steps;
        m_solution_is_exact = false;
    }

    void Solver::update(FixedSystem &system, const std::vector<int> &seeds, Eigen::VectorXd &x)
    {
        // No equation changed: x still solves the system
        if (seeds.empty())
            return;

        if (m_local_max_iterations > 0)
        {
            StopWatch watch("", m_time_local, m_logger);
            if (local_gauss_seidel(system, seeds, x))
            {
                ++m_local_updates;
                return;
            }
            // It can overflow on a matrix that is not positive definite: do not warm start the
            // next levels from there. The fixed variables are finite.
            if (!x.allFinite())
                x = x.unaryExpr([](const double v) { return std::isfinite(v) ? v : 0.; }).eval();
        }

        if (m_cg_max_iterations > 0)
        {
            StopWatch watch("", m_time_cg, m_logger);
            if (conjugate_gradient(system, x))
            {
                ++m_cg_updates;
                return;
            }
        }

        if (m_full_solve_fallback)
        {
            full_solve(system, x);
            ++m_full_updates;
            return;
        }

        ++m_unconverged_updates;
    }

    bool Solver::local_gauss_seidel(const FixedSystem &system, const std::vector<int> &seeds, Eigen::VectorXd &x)
    {
        // Paper, algorithm "Local Gauss-Seidel". A variable enters the queue at most once at a
        // time: a second entry would see the same equation as the first.
        std::deque<int> queue;
        const auto push = [&](const int k) {
            if (!system.is_fixed(k) && !m_in_queue[k])
            {
                m_in_queue[k] = 1;
                queue.push_back(k);
            }
        };
        for (const int k : seeds)
            push(k);

        long iterations = 0;
        bool positive_diagonal = true, diverged = false;
        while (!queue.empty() && iterations < m_local_max_iterations)
        {
            ++iterations;
            const int k = queue.front();
            queue.pop_front();
            m_in_queue[k] = 0;

            const double e = system.residual(k, x);
            if (!std::isfinite(e))
            {
                diverged = true;
                break;
            }
            if (std::abs(e) > m_local_tolerance * m_residual_scale)
            {
                const double diagonal = system.diagonal(k);
                if (!(diagonal > 0))
                {
                    // Not positive definite: leave it to the other levels
                    positive_diagonal = false;
                    break;
                }
                x[k] += e / diagonal;
                system.for_each_in_row(k, [&](const int j, const double a) {
                    if (j != k && a != 0)
                        push(j);
                });
            }
        }
        m_local_iterations += iterations;

        const bool converged = positive_diagonal && !diverged && queue.empty();
        for (const int k : queue)
            m_in_queue[k] = 0;
        return converged;
    }

    bool Solver::conjugate_gradient(const FixedSystem &system, Eigen::VectorXd &x)
    {
        // Jacobi preconditioned conjugate gradient, warm started from x, converged when every
        // residual is within the tolerance (the criterion of the local Gauss-Seidel). The
        // equations of the fixed variables, x_k = b_k, have zero residual: x_k does not move.
        const StiffnessMatrix &A = system.matrix();
        const Eigen::VectorXd &b = system.rhs();
        const int n = system.size();

        Eigen::VectorXd r = b - A * x;
        if (max_abs(r) <= m_cg_tolerance * m_residual_scale)
            return true;

        Eigen::VectorXd inverse_diagonal(n);
        for (int i = 0; i < n; ++i)
        {
            const double diagonal = system.diagonal(i);
            if (!(diagonal > 0))
                return false;
            inverse_diagonal[i] = 1. / diagonal;
        }

        Eigen::VectorXd z = inverse_diagonal.cwiseProduct(r);
        Eigen::VectorXd p = z;
        Eigen::VectorXd Ap(n);
        double rz = r.dot(z);
        for (long iteration = 0; iteration < m_cg_max_iterations; ++iteration)
        {
            Ap.noalias() = A * p;
            const double pAp = p.dot(Ap);
            if (!(pAp > 0))
                return false; // not positive definite
            const double alpha = rz / pAp;
            x += alpha * p;
            r -= alpha * Ap;
            ++m_cg_iterations;

            if (max_abs(r) <= m_cg_tolerance * m_residual_scale)
            {
                // The recurrence drifts from the true residual: check it, and restart from it
                // if it is not converged after all.
                r = b - A * x;
                if (max_abs(r) <= m_cg_tolerance * m_residual_scale)
                    return true;
                z = inverse_diagonal.cwiseProduct(r);
                p = z;
                rz = r.dot(z);
                continue;
            }

            z = inverse_diagonal.cwiseProduct(r);
            const double rz_next = r.dot(z);
            p = z + (rz_next / rz) * p;
            rz = rz_next;
        }
        return false;
    }

    void Solver::full_solve(const FixedSystem &system, Eigen::VectorXd &x)
    {
        StopWatch watch("", m_time_full, m_logger);
        const StiffnessMatrix &A = system.matrix();
        const Eigen::VectorXd &b = system.rhs();

        // Fixing variables changes values, never the pattern: one symbolic factorization serves
        // every full solve.
        if (!m_pattern_analyzed)
        {
            StopWatch analyze_watch("", m_time_analyze, m_logger);
            m_linear_solver->analyze_pattern(A, int(A.rows()));
            m_pattern_analyzed = true;
        }

        try
        {
            m_linear_solver->factorize(A);
        }
        catch (const std::exception &e)
        {
            log_and_throw_error(
                m_logger, "[mixed_integer] {} could not factorize the system ({}): it is singular or not positive definite",
                m_linear_solver->name(), e.what());
        }
        json linear_info;
        m_linear_solver->get_info(linear_info);
        // "NotAvailable": a solver without a status (some dense ones, before Eigen 3.4.1)
        if (linear_info.contains("solver_info") && linear_info["solver_info"] != "Success" && linear_info["solver_info"] != "NotAvailable")
            log_and_throw_error(
                m_logger, "[mixed_integer] {} could not factorize the system ({}): it is singular or not positive definite",
                m_linear_solver->name(), linear_info["solver_info"].dump());

        m_linear_solver->solve(b, x);
        ++m_full_solves;

        // Up to the linear solver's rounding, the identity rows give x_k = b_k: make it exact.
        for (const int var : system.fixed_variables())
            x[var] = b[var];

        if (!x.allFinite())
            log_and_throw_error(
                m_logger, "[mixed_integer] {} gave a non-finite solution: the system is singular", m_linear_solver->name());
        const double residual = max_abs(b - A * x);
        const double scale = max_abs(b);
        if (residual > m_residual_tolerance * scale)
            log_and_throw_error(
                m_logger, "[mixed_integer] {} gave a solution of relative residual {:g} (tolerance {:g}): the system is singular or badly conditioned",
                m_linear_solver->name(), scale > 0 ? residual / scale : residual, m_residual_tolerance);

        m_solution_is_exact = true;
    }

} // namespace polysolve::mixed_integer
