#pragma once

#include <tuple>
#include <vector>
#include "multicut_solver_options.h"

// Plain C++ interface to the host (CPP Thrust backend) instantiations, so that the GPU solver can run steps on small
// graphs on one CPU core: below a few thousand edges a GPU step costs launch, allocation and synchronisation latency
// only. Defined in src/host_dispatch_cpu.cpp, which is compiled with the CPP backend: CPU and GPU Thrust types never
// meet in one translation unit (as in rama_py).
struct host_graph_arrays {
    int num_nodes = 0;
    std::vector<int> tails, heads;   // symmetric and sorted, as in Graph
    std::vector<float> costs;
};

// find_contraction_mapping on the host: (node mapping, number of remaining MST edges)
std::tuple<std::vector<int>, int> host_find_contraction_mapping(
    const host_graph_arrays& base, const host_graph_arrays& lifted, int bisect_after, int overflow_rounds);

// The contraction loop on the host: node mapping. Without dual: greedy merging on the given costs. With dual: the rest
// of a contraction loop (dual_first: the dual also runs in the first iteration; matching: 1 on, 0 off, -1 as at the
// start of a loop; see contraction_loop). rest_base / rest_lifted, if given, receive the graphs left after the loop.
std::vector<int> host_contraction_loop(
    const host_graph_arrays& base, const host_graph_arrays& lifted, const multicut_solver_options& opts,
    bool is_lifted, bool with_dual = false, bool dual_first = false, int matching = -1,
    host_graph_arrays* rest_base = nullptr, host_graph_arrays* rest_lifted = nullptr);
