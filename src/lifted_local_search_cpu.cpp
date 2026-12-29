#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "lifted_local_search.h"

template
thrust::host_vector<int> lifted_local_search<thrust::host_vector>(
    const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    const thrust::host_vector<int>&, const int, const bool, int*, const bool);
