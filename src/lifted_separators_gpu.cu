#include "lifted_separators.h"

template LiftedCutFactors<thrust::device_vector>
find_primal_ring_factors<thrust::device_vector>(const Graph<thrust::device_vector>&,
    const HopPairs<thrust::device_vector>&, const int, const float, const int, const bool);

template LiftedCutFactors<thrust::device_vector>
find_window_separator_factors<thrust::device_vector>(const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    const Graph<thrust::device_vector>&, const float, const int, const bool, const long long);
