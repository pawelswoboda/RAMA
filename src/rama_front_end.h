#pragma once

// Front end shared by the command line tools and the Python module. Each translation unit instantiates it for its
// own backend (CPU and GPU Thrust types cannot meet in one translation unit, see rama_py_backend.h).

#include <chrono>
#include <fstream>
#include <iostream>
#include <tuple>
#include <vector>
#include "multicut_text_parser.h"
#include "rama_solver.h"
#include "rama_utils.h"

// Solves the (lifted) multicut instance given by edge lists (no lifted edges: multicut). Duplicate edges are merged
// and lifted edges parallel to base edges are added to them. With opts.sanitize_graph (multicut only) the node ids
// are compressed first, and nodes without edges get the label -1.
// Returns (node labels, lower bound, timeline, milliseconds spent in the solver).
template<template<typename> class VectorType>
std::tuple<VectorType<int>, double, std::vector<std::vector<int>>, int>
rama_solve_edge_lists(VectorType<int> i, VectorType<int> j, VectorType<float> costs,
                      VectorType<int> lifted_i, VectorType<int> lifted_j, VectorType<float> lifted_costs,
                      const multicut_solver_options& opts)
{
    const bool compress_node_ids = opts.sanitize_graph && lifted_i.empty();
    VectorType<int> sanitized_node_ids;
    if (compress_node_ids)
        sanitized_node_ids = compute_sanitized_graph<VectorType>(i, j, costs);
    else
        sanitize_input_edges<VectorType>(i, j, costs, lifted_i, lifted_j, lifted_costs);

    Graph<VectorType> base_G(std::move(i), std::move(j), std::move(costs));
    Graph<VectorType> lifted_G;
    if (!lifted_i.empty())
        lifted_G = Graph<VectorType>(std::move(lifted_i), std::move(lifted_j), std::move(lifted_costs));

    const auto start = std::chrono::steady_clock::now();
    auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
    const int ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();

    if (compress_node_ids)
        node_mapping = desanitize_node_labels<VectorType>(node_mapping, sanitized_node_ids);
    return {std::move(node_mapping), lb, std::move(timeline), ms};
}

// The command line tool: solves the instance of opts.input_file, prints the cost of the decomposition on the input
// costs, the lower bound and the solver time, and writes the node labels to opts.output_sol_file.
template<template<typename> class VectorType>
int rama_text_input(const multicut_solver_options& opts, const char* backend_name)
{
    const MulticutInstance inst = read_file(opts.input_file);
    auto [node_mapping, lb, timeline, ms] = rama_solve_edge_lists<VectorType>(
        VectorType<int>(inst.i.begin(), inst.i.end()), VectorType<int>(inst.j.begin(), inst.j.end()),
        VectorType<float>(inst.costs.begin(), inst.costs.end()),
        VectorType<int>(inst.lifted_i.begin(), inst.lifted_i.end()),
        VectorType<int>(inst.lifted_j.begin(), inst.lifted_j.end()),
        VectorType<float>(inst.lifted_costs.begin(), inst.lifted_costs.end()), opts);

    if (!opts.only_compute_lb)
    {
        std::vector<int> labels(node_mapping.size());
        thrust::copy(node_mapping.begin(), node_mapping.end(), labels.begin());
        const double obj = get_obj(labels, inst.i, inst.j, inst.costs) +
            get_obj(labels, inst.lifted_i, inst.lifted_j, inst.lifted_costs);
        std::cout << "\tcost w.r.t original objective: " << obj << "\n";
        if (!opts.output_sol_file.empty())
        {
            std::ofstream out(opts.output_sol_file);
            for (const int l : labels)
                out << l << "\n";
        }
    }
    std::cout << "\tfinal lower bound: " << lb << "\n";
    std::cout << "\t" << backend_name << " compute time: " << ms << "ms\n";
    return 0;
}
