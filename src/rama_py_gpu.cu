#include <vector>
#include <tuple>
#include <chrono>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rama_solver.h"
#include "multicut_solver_options.h"
#include "rama_utils.h"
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

static std::tuple<thrust::device_vector<int>, double, std::vector<std::vector<int>>>
solve_gpu(thrust::device_vector<int>&& i_gpu, thrust::device_vector<int>&& j_gpu,
          thrust::device_vector<float>&& costs_gpu, const multicut_solver_options& opts,
          const rama_py_lifted& lifted = {})
{
    thrust::device_vector<int> li_gpu(lifted.i.begin(), lifted.i.end());
    thrust::device_vector<int> lj_gpu(lifted.j.begin(), lifted.j.end());
    thrust::device_vector<float> lc_gpu(lifted.costs.begin(), lifted.costs.end());
    thrust::device_vector<int> sanitized_node_ids;
    if (!li_gpu.empty())
        sanitize_input_edges<thrust::device_vector>(i_gpu, j_gpu, costs_gpu, li_gpu, lj_gpu, lc_gpu);
    else if (opts.sanitize_graph)
        sanitized_node_ids = compute_sanitized_graph<thrust::device_vector>(i_gpu, j_gpu, costs_gpu);
    else
        sort_edge_nodes<thrust::device_vector>(i_gpu, j_gpu);

    DeviceGraph G(std::move(i_gpu), std::move(j_gpu), std::move(costs_gpu));
    DeviceGraph lifted_G;
    if (!li_gpu.empty())
        lifted_G = DeviceGraph(std::move(li_gpu), std::move(lj_gpu), std::move(lc_gpu));
    auto [node_mapping, lb, timeline] = rama_solver<thrust::device_vector>(G, lifted_G, opts);

    if (opts.sanitize_graph)
        node_mapping = desanitize_node_labels<thrust::device_vector>(node_mapping, sanitized_node_ids);

    return {std::move(node_mapping), lb, std::move(timeline)};
}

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
    thrust::device_vector<int> i_gpu(i.begin(), i.end());
    thrust::device_vector<int> j_gpu(j.begin(), j.end());
    thrust::device_vector<float> costs_gpu(costs.begin(), costs.end());

    auto start = std::chrono::steady_clock::now();
    auto [node_mapping, lb, timeline] = solve_gpu(std::move(i_gpu), std::move(j_gpu),
                                                   std::move(costs_gpu), opts, lifted);
    auto end = std::chrono::steady_clock::now();
    int dur = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    std::vector<int> h_node_mapping(node_mapping.size());
    thrust::copy(node_mapping.begin(), node_mapping.end(), h_node_mapping.begin());
    return {std::move(h_node_mapping), lb, dur, std::move(timeline)};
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

    auto [node_mapping, lb, timeline] = solve_gpu(std::move(i), std::move(j), std::move(costs), opts);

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

    auto [node_mapping, lb, timeline] = solve_gpu(std::move(i_thrust), std::move(j_thrust),
                                                   std::move(costs_thrust), opts);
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
