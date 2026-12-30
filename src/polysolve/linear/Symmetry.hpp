#pragma once

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>

namespace polysolve::linear::detail
{
    /// Compare coefficient pairs locally. A distant stiff diagonal must not
    /// hide nonsymmetry. Normalization avoids overflow in the subtraction.
    template <typename SparseMatrix>
    bool is_symmetric(const SparseMatrix &A, const double relative_tolerance)
    {
        if (A.rows() != A.cols())
            return false;
        for (Eigen::Index j = 0; j < A.outerSize(); ++j)
            for (typename SparseMatrix::InnerIterator it(A, j); it; ++it)
            {
                const double a = it.value(), b = A.coeff(it.col(), it.row());
                if (!std::isfinite(a) || !std::isfinite(b))
                    return false;
                const double scale = std::max(std::abs(a), std::abs(b));
                if (scale > 0 && std::abs(a / scale - b / scale) > relative_tolerance)
                    return false;
            }
        return true;
    }
} // namespace polysolve::linear::detail
