#pragma once

#include <cuda/std/span>
#include <cstdint>
#include <vector>

#include <polysolve/linear/mas_utils/CudaUtils.cuh>

namespace polysolve::linear::mas
{
    /// @brief K-way graph partition.
    /// @param[in,out] row_ptr CSR graph topology. Will be modified!
    /// @param[in,out] cols CSR graph topology. Will be modified!
    /// @param[in,out] weights CSR graph edge weights. Empty span implies unweighted graph. Will be modified!
    /// @param[in] max_part_size Maximum partition size.
    /// @param[out] part_num Total partition count.
    /// @param[out] part_id Partition id of each graph node.
    void graph_partition(ctd::span<int> row_ptr,
                         ctd::span<int> cols,
                         ctd::span<int64_t> weights,
                         int max_part_size,
                         int &part_num,
                         std::vector<int> &part_id);
} // namespace polysolve::linear::mas
