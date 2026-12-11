#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "lifted_two_partitions.h"

template LpRows<thrust::host_vector>
find_lifted_two_partition_rows<thrust::host_vector>(const Graph<thrust::host_vector>&, const HopPairs<thrust::host_vector>*,
    const int, const int, const float, const float, const int, const bool);
