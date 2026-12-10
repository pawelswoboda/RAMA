#include "lifted_ring_factors.h"

template HopPairs<thrust::device_vector>
compute_hop_pairs<thrust::device_vector>(const Graph<thrust::device_vector>&, const int);

template LiftedCutFactors<thrust::device_vector>
find_ring_cut_factors<thrust::device_vector>(const Graph<thrust::device_vector>&,
    const HopPairs<thrust::device_vector>&, const int, thrust::device_vector<long long>&, const float, const bool);
