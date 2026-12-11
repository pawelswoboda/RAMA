#include "lifted_two_partitions.h"

template LpRows<thrust::device_vector>
find_lifted_two_partition_rows<thrust::device_vector>(const Graph<thrust::device_vector>&, const HopPairs<thrust::device_vector>*,
    const int, const int, const float, const float, const int, const bool);
