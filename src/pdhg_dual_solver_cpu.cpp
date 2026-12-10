#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "pdhg_dual_solver.h"

template
double pdhg_dual_solver<thrust::host_vector>(
    Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    bool, int, int, int, float, bool, const std::string&, float, long long, int, float, int, int, int, int, std::vector<Graph<thrust::host_vector>>*, Graph<thrust::host_vector>*, int, const pdhg_band_options&);
