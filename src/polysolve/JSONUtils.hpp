#pragma once

#include "Types.hpp"

#include <stdexcept>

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
            using Scalar = typename Eigen::Matrix<T, nrows, ncols, options, maxdim1, maxdim2>::Scalar;

            if (j.is_number())
            {
                matrix.resize((nrows == -1) ? 1 : nrows, (ncols == -1) ? 1 : ncols);
                matrix(0, 0) = j.get<Scalar>();
            }
            else if (j.is_array())
            {
                if (j.size() == 0) // empty array
                    matrix.setZero(std::max(0, nrows), std::max(0, ncols));
                else if (j.at(0).is_number()) // 1D array
                {
                    assert(nrows == -1 || ncols == -1); // at least one dimension can be resized

                    const Eigen::Index count = j.size();
                    const auto rows = ncols == Eigen::Dynamic ? 1 : count;
                    const auto cols = ncols == Eigen::Dynamic ? count : 1;

                    if ((nrows != Eigen::Dynamic && rows != nrows)
                        || (ncols != Eigen::Dynamic && cols != ncols)
                        || (maxdim1 != Eigen::Dynamic && rows > maxdim1)
                        || (maxdim2 != Eigen::Dynamic && cols > maxdim2))
                        throw std::invalid_argument("JSON array shape mismatch");

                    matrix.setZero(rows, cols);

                    for (int i = 0; i < j.size(); i++)
                        matrix(i) = j.at(i).get<Scalar>();
                }
                else // 2D array
                {
                    const Eigen::Index row_count = j.size();
                    const Eigen::Index col_count = j.at(0).size();

                    if (nrows != Eigen::Dynamic && row_count != nrows)
                        throw std::invalid_argument("JSON array size does not match the fixed number of rows");
                    if (ncols != Eigen::Dynamic && col_count != ncols)
                        throw std::invalid_argument("JSON array size does not match the fixed number of columns");
                    if (maxdim1 != Eigen::Dynamic && row_count > maxdim1)
                        throw std::invalid_argument("JSON array exceeds the maximum number of rows");
                    if (maxdim2 != Eigen::Dynamic && col_count > maxdim2)
                        throw std::invalid_argument("JSON array exceeds the maximum number of columns");

                    matrix.setZero(row_count, col_count);

                    for (int r = 0; r < matrix.rows(); r++)
                    {
                        const auto &jrow = j.at(r);
                        if (!jrow.is_array() || jrow.size() != matrix.cols())
                            throw std::invalid_argument("The rows of a JSON matrix must have the same length");
                        for (int c = 0; c < matrix.cols(); c++)
                        {
                            matrix(r, c) = jrow.at(c).get<Scalar>();
                        }
                    }
                }
            }
            else
                assert(false);
        }
    };
} // namespace nlohmann
