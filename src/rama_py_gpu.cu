#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rama_front_end.h"
#include "rama_py_backend.h"

#ifdef WITH_TORCH
#include <torch/extension.h>
#include <torch/torch.h>
#include <thrust/device_vector.h>
#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)
#endif

namespace py=pybind11;

bool rama_gpu_available()
{
    int num_devices = 0;
    if (cudaGetDeviceCount(&num_devices) != cudaSuccess)
    {
        cudaGetLastError(); // clear the sticky error so later CUDA calls are unaffected
        return false;
    }
    return num_devices > 0;
}

rama_py_result rama_solve_gpu(const std::vector<int>& i, const std::vector<int>& j,
                              const std::vector<float>& costs, const multicut_solver_options& opts,
                              const rama_py_lifted& lifted)
{
    initialize_gpu(opts.verbose);
    auto [node_mapping, lb, timeline, ms] = rama_solve_edge_lists<thrust::device_vector>(
        thrust::device_vector<int>(i.begin(), i.end()), thrust::device_vector<int>(j.begin(), j.end()),
        thrust::device_vector<float>(costs.begin(), costs.end()),
        thrust::device_vector<int>(lifted.i.begin(), lifted.i.end()),
        thrust::device_vector<int>(lifted.j.begin(), lifted.j.end()),
        thrust::device_vector<float>(lifted.costs.begin(), lifted.costs.end()), opts);
    std::vector<int> h_node_mapping(node_mapping.size());
    thrust::copy(node_mapping.begin(), node_mapping.end(), h_node_mapping.begin());
    return {std::move(h_node_mapping), lb, ms, std::move(timeline)};
}

#ifdef WITH_TORCH
std::vector<torch::Tensor> rama_torch(
    const torch::Tensor& _i,
    const torch::Tensor& _j,
    const torch::Tensor& _costs,
    const multicut_solver_options& opts)
{
    CHECK_INPUT(_i);
    CHECK_INPUT(_j);
    CHECK_INPUT(_costs);
    if (_i.size(0) != _j.size(0) || _i.size(0) != _costs.size(0))
        throw std::runtime_error("Input shapes must match");
    if (_i.scalar_type() != _j.scalar_type())
        throw std::runtime_error("Node indices i, j should be of same type");

    TORCH_CHECK(_i.dim() == 1, "i should be one-dimensional");
    TORCH_CHECK(_j.dim() == 1, "j should be one-dimensional");
    TORCH_CHECK(_costs.dim() == 1, "costs should be one-dimensional");

    const int device = _costs.device().index();
    if (device < 0)
        throw std::runtime_error("Invalid device ID");
    cudaSetDevice(device);

    thrust::device_vector<int> i(_i.data_ptr<int32_t>(), _i.data_ptr<int32_t>() + _i.size(0));
    thrust::device_vector<int> j(_j.data_ptr<int32_t>(), _j.data_ptr<int32_t>() + _j.size(0));
    thrust::device_vector<float> costs(_costs.data_ptr<float>(), _costs.data_ptr<float>() + _costs.size(0));

    auto [node_mapping, lb, timeline, ms] = rama_solve_edge_lists<thrust::device_vector>(
        std::move(i), std::move(j), std::move(costs), {}, {}, {}, opts);

    torch::Tensor node_mapping_torch = at::empty({long(node_mapping.size())}, _i.options());
    thrust::copy(node_mapping.begin(), node_mapping.end(), node_mapping_torch.data_ptr<int32_t>());

    torch::Tensor lb_torch = at::empty({1}, _i.options());
    lb_torch.toType(torch::kFloat64);
    lb_torch.fill_(lb);
    return {node_mapping_torch, lb_torch};
}
#endif

std::vector<std::vector<int>> rama_cuda_gpu_pointers(const int* const i, const int* const j, const float* const edge_costs,
                        int* const node_labels, const int num_nodes, const int num_edges, const int gpuDeviceID, const multicut_solver_options& opts)
{
    cudaSetDevice(gpuDeviceID);
    thrust::device_vector<int> i_thrust(i, i + num_edges);
    thrust::device_vector<int> j_thrust(j, j + num_edges);
    thrust::device_vector<float> costs_thrust(edge_costs, edge_costs + num_edges);

    auto [node_mapping, lb, timeline, ms] = rama_solve_edge_lists<thrust::device_vector>(
        std::move(i_thrust), std::move(j_thrust), std::move(costs_thrust), {}, {}, {}, opts);
    thrust::copy(node_mapping.begin(), node_mapping.end(), node_labels);
    return timeline;
}

void register_gpu_bindings(py::module_& m)
{
    m.def("rama_cuda_gpu_pointers", [](const long i_ptr, const long j_ptr, const long edge_costs_ptr, const long node_labels_out_ptr,
                                    const int num_nodes, const int num_edges, const int gpuDeviceID, const multicut_solver_options& opts) {
            const int* const i = reinterpret_cast<const int* const>(i_ptr);
            const int* const j = reinterpret_cast<const int* const>(j_ptr);
            const float* const edge_costs = reinterpret_cast<const float* const>(edge_costs_ptr);
            int* const node_labels = reinterpret_cast<int* const>(node_labels_out_ptr);
            return rama_cuda_gpu_pointers(i, j, edge_costs, node_labels, num_nodes, num_edges, gpuDeviceID, opts);
            });

    #ifdef WITH_TORCH
        m.def("rama_torch", &rama_torch, "RAMA CUDA solver with torch interface.");
    #endif
}
