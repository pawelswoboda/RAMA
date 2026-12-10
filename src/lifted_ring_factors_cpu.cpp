#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "lifted_ring_factors.h"

template HopPairs<thrust::host_vector>
compute_hop_pairs<thrust::host_vector>(const Graph<thrust::host_vector>&, const int);

template LiftedCutFactors<thrust::host_vector>
find_ring_cut_factors<thrust::host_vector>(const Graph<thrust::host_vector>&,
    const HopPairs<thrust::host_vector>&, const int, thrust::host_vector<long long>&, const float, const bool);
