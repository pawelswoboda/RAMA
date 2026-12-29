#include "lifted_local_search.h"

template
thrust::device_vector<int> lifted_local_search<thrust::device_vector>(
    const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    const thrust::device_vector<int>&, const int, const bool, int*, const bool);
