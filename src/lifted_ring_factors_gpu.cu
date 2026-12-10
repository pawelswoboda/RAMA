#include "lifted_ring_factors.h"

template HopPairs<thrust::device_vector>
compute_hop_pairs<thrust::device_vector>(const Graph<thrust::device_vector>&, const int);
