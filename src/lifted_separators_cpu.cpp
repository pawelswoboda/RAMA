#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "lifted_separators.h"

template LiftedCutFactors<thrust::host_vector>
find_primal_ring_factors<thrust::host_vector>(const Graph<thrust::host_vector>&,
    const HopPairs<thrust::host_vector>&, const int, const float, const int, const bool);

template LiftedCutFactors<thrust::host_vector>
find_window_separator_factors<thrust::host_vector>(const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    const Graph<thrust::host_vector>&, const float, const int, const bool, const long long);
