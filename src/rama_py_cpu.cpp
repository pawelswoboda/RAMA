#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "rama_front_end.h"
#include "rama_py_backend.h"

rama_py_result rama_solve_cpu(const std::vector<int>& i, const std::vector<int>& j,
                              const std::vector<float>& costs, const multicut_solver_options& opts,
                              const rama_py_lifted& lifted)
{
    auto [node_mapping, lb, timeline, ms] = rama_solve_edge_lists<thrust::host_vector>(
        thrust::host_vector<int>(i.begin(), i.end()), thrust::host_vector<int>(j.begin(), j.end()),
        thrust::host_vector<float>(costs.begin(), costs.end()),
        thrust::host_vector<int>(lifted.i.begin(), lifted.i.end()),
        thrust::host_vector<int>(lifted.j.begin(), lifted.j.end()),
        thrust::host_vector<float>(lifted.costs.begin(), lifted.costs.end()), opts);
    return {std::vector<int>(node_mapping.begin(), node_mapping.end()), lb, ms, std::move(timeline)};
}
