#include "pdhg_dual_solver.h"

template
double pdhg_dual_solver<thrust::device_vector>(
    Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    bool, int, int, int, float, bool, long long, int, float, int, int, int, int, Graph<thrust::device_vector>*, Graph<thrust::device_vector>*, const pdhg_band_options&);
