#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "lifted_ring_factors.h"

template HopPairs<thrust::host_vector>
compute_hop_pairs<thrust::host_vector>(const Graph<thrust::host_vector>&, const int);
