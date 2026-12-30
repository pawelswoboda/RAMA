#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "rama_solver.h"
#include "host_dispatch.h"

namespace {
Graph<thrust::host_vector> make_host_graph(const host_graph_arrays& a)
{
    return Graph<thrust::host_vector>(a.num_nodes,
        thrust::host_vector<int>(a.tails.begin(), a.tails.end()),
        thrust::host_vector<int>(a.heads.begin(), a.heads.end()),
        thrust::host_vector<float>(a.costs.begin(), a.costs.end()), true, true);
}
}

std::tuple<std::vector<int>, int> host_find_contraction_mapping(
    const host_graph_arrays& base, const host_graph_arrays& lifted, const int bisect_after, const int overflow_rounds)
{
    const Graph<thrust::host_vector> B = make_host_graph(base);
    const Graph<thrust::host_vector> L = lifted.tails.empty() ? Graph<thrust::host_vector>() : make_host_graph(lifted);
    auto [m, n] = find_contraction_mapping<thrust::host_vector>(B, L, false, bisect_after, overflow_rounds);
    return {std::vector<int>(m.begin(), m.end()), n};
}

namespace {
void to_arrays(const Graph<thrust::host_vector>& G, host_graph_arrays& a)
{
    a.num_nodes = G.num_nodes();
    a.tails.assign(G.get_tails().begin(), G.get_tails().end());
    a.heads.assign(G.get_heads().begin(), G.get_heads().end());
    a.costs.assign(G.get_costs().begin(), G.get_costs().end());
}
}

std::vector<int> host_contraction_loop(
    const host_graph_arrays& base, const host_graph_arrays& lifted, const multicut_solver_options& opts,
    const bool is_lifted, const bool with_dual, const bool dual_first, const int matching,
    host_graph_arrays* rest_base, host_graph_arrays* rest_lifted)
{
    // without base edges there is nothing to contract (and no graph to build from empty arrays)
    if (base.tails.empty())
    {
        std::vector<int> identity(base.num_nodes);
        for (int i = 0; i < base.num_nodes; ++i)
            identity[i] = i;
        if (rest_base)
            *rest_base = base;
        if (rest_lifted)
            *rest_lifted = lifted;
        return identity;
    }
    Graph<thrust::host_vector> B = make_host_graph(base);
    Graph<thrust::host_vector> L = lifted.tails.empty() ? Graph<thrust::host_vector>() : make_host_graph(lifted);
    std::vector<std::vector<int>> no_timeline;
    thrust::host_vector<int> m = rama_solver_detail::contraction_loop<thrust::host_vector>(
        B, L, opts, with_dual, is_lifted, no_timeline, std::chrono::steady_clock::now(), nullptr,
        dual_first, matching, 0);
    if (rest_base)
        to_arrays(B, *rest_base);
    if (rest_lifted)
        to_arrays(L, *rest_lifted);
    return std::vector<int>(m.begin(), m.end());
}
