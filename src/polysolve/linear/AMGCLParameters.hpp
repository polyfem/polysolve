#pragma once

#include <polysolve/Types.hpp>

namespace polysolve::linear::detail
{
    inline void merge_amgcl_parameters(const json &params, json &out)
    {
        if (params.contains("AMGCL"))
        {
            // Patch the stored params with input ones
            if (params["AMGCL"].contains("precond"))
                out["precond"].merge_patch(params["AMGCL"]["precond"]);
            if (params["AMGCL"].contains("solver"))
                out["solver"].merge_patch(params["AMGCL"]["solver"]);

            if (out["precond"]["class"] == "schur_pressure_correction")
            {
                // Initialize the u and p solvers with a tolerance that is comparable to the main solver's
                if (!out["precond"].contains("usolver"))
                {
                    out["precond"]["usolver"] = R"({"solver": {"maxiter": 100}})"_json;
                    out["precond"]["usolver"]["solver"]["tol"] = 10 * out["solver"]["tol"].get<double>();
                }
                if (!out["precond"].contains("psolver"))
                {
                    out["precond"]["psolver"] = R"({"solver": {"maxiter": 100}})"_json;
                    out["precond"]["psolver"]["solver"]["tol"] = 10 * out["solver"]["tol"].get<double>();
                }
            }
        }
    }
}
