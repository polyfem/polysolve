#pragma once

#include "Types.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace nlohmann
{
    template <typename T, int nrows, int ncols, int options, int maxdim1, int maxdim2>
    struct adl_serializer<Eigen::Matrix<T, nrows, ncols, options, maxdim1, maxdim2>>
    {
        static void to_json(json &j, const Eigen::Matrix<T, nrows, ncols, options, maxdim1, maxdim2> &matrix)
        {
            if (matrix.rows() > 1 && matrix.cols() > 1)
            {
                for (int row = 0; row < matrix.rows(); ++row)
                {
                    json column = json::array();
                    for (int col = 0; col < matrix.cols(); ++col)
                    {
                        column.push_back(matrix(row, col));
                    }
                    j.push_back(column);
                }
            }
            else
            {
                j = json::array();
                for (int i = 0; i < matrix.size(); ++i)
                {
                    j.push_back(matrix(i));
                }
            }
        }

        static void from_json(const json &j, Eigen::Matrix<T, nrows, ncols, options, maxdim1, maxdim2> &matrix)
        {
            using Matrix = Eigen::Matrix<T, nrows, ncols, options, maxdim1, maxdim2>;
            using Scalar = typename Matrix::Scalar;
            const auto index = [](const json::size_type size) {
                if (size > static_cast<json::size_type>(std::numeric_limits<Eigen::Index>::max()))
                    throw std::invalid_argument("JSON matrix dimension exceeds Eigen::Index");
                return static_cast<Eigen::Index>(size);
            };
            const auto require_number = [](const json &value) {
                if (!value.is_number())
                    throw std::invalid_argument("JSON matrix coefficients must be numbers");
            };

            Eigen::Index rows = 1, cols = 1;
            bool nested = false;
            if (j.is_array())
            {
                if (j.empty())
                {
                    // Preserve fixed dimensions when the other dimension can be zero.
                    rows = nrows == Eigen::Dynamic ? 0 : nrows;
                    cols = ncols == Eigen::Dynamic ? 0 : ncols;
                    if (rows != 0 && cols != 0)
                        throw std::invalid_argument("An empty JSON array requires an empty matrix shape");
                }
                else if (j.at(0).is_array())
                {
                    nested = true;
                    rows = index(j.size());
                    cols = index(j.at(0).size());
                }
                else
                {
                    const Eigen::Index count = index(j.size());
                    // Keep flat dynamic matrices as rows, and support fixed row vectors too.
                    const bool row_vector = nrows == 1 || ncols == Eigen::Dynamic;
                    rows = row_vector ? 1 : count;
                    cols = row_vector ? count : 1;
                }
            }
            else
                require_number(j); // a scalar represents exactly a 1x1 matrix

            if ((nrows != Eigen::Dynamic && rows != nrows)
                || (ncols != Eigen::Dynamic && cols != ncols)
                || (maxdim1 != Eigen::Dynamic && rows > maxdim1)
                || (maxdim2 != Eigen::Dynamic && cols > maxdim2))
                throw std::invalid_argument("JSON array shape mismatch");
            if (rows != 0 && cols > std::numeric_limits<Eigen::Index>::max() / rows)
                throw std::invalid_argument("JSON matrix coefficient count exceeds Eigen::Index");

            // Validate every row and coefficient before resizing or writing.
            if (nested)
            {
                for (const auto &row : j)
                {
                    if (!row.is_array() || index(row.size()) != cols)
                        throw std::invalid_argument("The rows of a JSON matrix must be equally sized arrays");
                    for (const auto &value : row)
                        require_number(value);
                }
            }
            else if (j.is_array())
                for (const auto &value : j)
                    require_number(value);

            // Conversion can also throw for a custom Scalar; commit only a complete result.
            Matrix parsed;
            parsed.resize(rows, cols);
            if (j.is_number())
                parsed(0, 0) = j.get<Scalar>();
            else if (nested)
                for (Eigen::Index r = 0; r < rows; ++r)
                    for (Eigen::Index c = 0; c < cols; ++c)
                        parsed(r, c) = j.at(r).at(c).get<Scalar>();
            else
                for (Eigen::Index i = 0; i < index(j.size()); ++i)
                    parsed(i) = j.at(i).get<Scalar>();
            matrix = std::move(parsed);
        }
    };
} // namespace nlohmann
