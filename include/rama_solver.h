#pragma once

#include "graph.h"
#include "lifted_multicut_utils.h"
#include "pdhg_dual_solver.h"
#include "edge_contractions.h"
#include "lifted_edge_contraction.h"
#include "lifted_local_search.h"
#include "maximum_matching.h"
#include "multicut_solver_options.h"
#include "rama_utils.h"
#include "time_measure_util.h"
#include "host_dispatch.h"

#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <tuple>
#include <type_traits>
#include <chrono>
#include <iostream>
#include <stdexcept>

#include <thrust/sequence.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/copy.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/fill.h>
#include <thrust/sort.h>
#include <thrust/extrema.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/scatter.h>
#include <thrust/transform_reduce.h>

#ifdef __CUDACC__
#define SOLVER_HOST_DEVICE __host__ __device__
#else
#define SOLVER_HOST_DEVICE
#endif

namespace rama_solver_detail {

template<template<typename> class VectorType>
bool has_bad_contractions(const Graph<VectorType>& G)
{
    VectorType<float> d = G.self_loop_costs();
    auto is_neg = [] SOLVER_HOST_DEVICE (const float x) { return x < 0.0f; };
    return thrust::count_if(d.begin(), d.end(), is_neg) > 0;
}

template<template<typename> class VectorType>
void map_node_labels(const VectorType<int>& cur_node_mapping, VectorType<int>& orig_node_mapping)
{
    const int* cur_ptr = thrust::raw_pointer_cast(cur_node_mapping.data());
    int* orig_ptr = thrust::raw_pointer_cast(orig_node_mapping.data());
    const unsigned long num_nodes_cont = cur_node_mapping.size();

    thrust::for_each(
        thrust::make_counting_iterator<int>(0),
        thrust::make_counting_iterator<int>((int)orig_node_mapping.size()),
        [cur_ptr, orig_ptr, num_nodes_cont] SOLVER_HOST_DEVICE (const int n) {
            const int n_map = orig_ptr[n];
            if (n_map < (int)num_nodes_cont)
                orig_ptr[n] = cur_ptr[n_map];
        });
}

template<template<typename> class VectorType>
std::tuple<VectorType<int>, int> contraction_mapping_by_maximum_matching(
    const Graph<VectorType>& G, const float mean_multiplier_mm, const bool verbose)
{
    VectorType<int> node_mapping;
    int nr_matched;
    std::tie(node_mapping, nr_matched) =
        filter_edges_by_matching<VectorType>(G, mean_multiplier_mm, verbose);
    return {compress_label_sequence<VectorType>(node_mapping, node_mapping.size() - 1), nr_matched};
}

// Validate that every cluster is connected in the base graph.
// For lifted multicut, a feasible clustering requires that any two nodes
// assigned to the same cluster are connected by a path of uncut base edges.
template<template<typename> class VectorType>
void validate_clustering_connectivity(
    const int num_nodes,
    const VectorType<int>& base_tails,
    const VectorType<int>& base_heads,
    const VectorType<int>& node_mapping)
{
    const int m = (int)base_tails.size();
    if (m == 0) return;

    const int* t_ptr = thrust::raw_pointer_cast(base_tails.data());
    const int* h_ptr = thrust::raw_pointer_cast(base_heads.data());
    const int* map_ptr = thrust::raw_pointer_cast(node_mapping.data());

    // Keep only uncut edges (both endpoints in the same cluster).
    auto is_uncut = [t_ptr, h_ptr, map_ptr] SOLVER_HOST_DEVICE (int idx) {
        return map_ptr[t_ptr[idx]] == map_ptr[h_ptr[idx]];
    };

    int num_uncut = thrust::count_if(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(m),
        is_uncut);

    VectorType<int> uncut_indices(num_uncut);
    thrust::copy_if(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(m),
        uncut_indices.begin(), is_uncut);

    VectorType<int> uncut_tails(num_uncut), uncut_heads(num_uncut);
    thrust::gather(uncut_indices.begin(), uncut_indices.end(),
                   base_tails.begin(), uncut_tails.begin());
    thrust::gather(uncut_indices.begin(), uncut_indices.end(),
                   base_heads.begin(), uncut_heads.begin());

    // Connected components of the uncut subgraph.
    VectorType<int> cc = connected_components::compute_cc<VectorType>(
        num_nodes, uncut_tails, uncut_heads);

    // Check: nodes with the same cluster label must have the same CC label.
    // Sort by cluster label, then reduce_by_key with min and max over CC labels.
    VectorType<int> clusters(node_mapping);
    VectorType<int> cc_by_cluster(cc);
    thrust::sort_by_key(clusters.begin(), clusters.end(), cc_by_cluster.begin());

    VectorType<int> unique_clusters(num_nodes), min_cc(num_nodes), max_cc(num_nodes);

    auto end = thrust::reduce_by_key(
        clusters.begin(), clusters.end(), cc_by_cluster.begin(),
        unique_clusters.begin(), min_cc.begin(),
        thrust::equal_to<int>(), thrust::minimum<int>());
    int nc = end.first - unique_clusters.begin();

    thrust::reduce_by_key(
        clusters.begin(), clusters.end(), cc_by_cluster.begin(),
        thrust::make_discard_iterator(), max_cc.begin(),
        thrust::equal_to<int>(), thrust::maximum<int>());

    VectorType<int> bad(nc);
    thrust::transform(min_cc.begin(), min_cc.begin() + nc,
                      max_cc.begin(), bad.begin(),
                      thrust::not_equal_to<int>());
    int num_bad = thrust::reduce(bad.begin(), bad.end());

    if (num_bad > 0)
        throw std::runtime_error(
            "Invalid clustering: " + std::to_string(num_bad) +
            " / " + std::to_string(nc) +
            " clusters are disconnected in the base graph");
}

// Edge limit below which a step of the GPU solver runs on the host (host_dispatch.h); 0 = never. On the host backend
// the steps run there anyway.
template<template<typename> class VectorType>
long long host_edge_limit(const long long limit)
{
    return std::is_same<VectorType<int>, thrust::device_vector<int>>::value ? limit : 0;
}

// Copy of a graph for the host interface.
// A graph from host arrays (symmetric and sorted); without edges an empty graph.
template<template<typename> class VectorType>
Graph<VectorType> from_host_arrays(const host_graph_arrays& a)
{
    if (a.tails.empty())
        return Graph<VectorType>();
    return Graph<VectorType>(a.num_nodes, VectorType<int>(a.tails.begin(), a.tails.end()),
                             VectorType<int>(a.heads.begin(), a.heads.end()),
                             VectorType<float>(a.costs.begin(), a.costs.end()), true, true);
}

template<template<typename> class VectorType>
host_graph_arrays to_host_arrays(const Graph<VectorType>& G)
{
    host_graph_arrays a;
    a.num_nodes = G.num_nodes();
    a.tails.resize(G.get_tails().size());
    a.heads.resize(G.get_heads().size());
    a.costs.resize(G.get_costs().size());
    thrust::copy(G.get_tails().begin(), G.get_tails().end(), a.tails.begin());
    thrust::copy(G.get_heads().begin(), G.get_heads().end(), a.heads.begin());
    thrust::copy(G.get_costs().begin(), G.get_costs().end(), a.costs.begin());
    return a;
}

// Greedy contraction loop. Repeatedly contracts base edges (matching or
// MST) until nothing is left to contract. If
// with_dual, the costs are reparametrized by a few dual iterations (on cycle
// inequalities) before every contraction (iteration > 0; the caller does the
// initial dual solve).
// dual_first and matching_state describe a loop that is continued here: the dual also runs in the first iteration,
// matching is on (1) / off (0) / chosen as at the start of a loop (-1).
// host_tail_edges: once base and lifted graph together have fewer directed edges, the remaining levels (with their
// duals) run on the host, where a small level costs far less than the launch, allocation and synchronisation latency
// of its GPU steps. -1 = opts.host_tail_edges in the GPU solver and never on the host backend; a value >= 0 is taken
// as given on both backends (0 = never: the loop on the host itself; > 0: tests of the hand-over on the CPU).
// levels (for the multilevel local search): receives the node grouping of the levels where the number of clusters
// has at least halved since the last recorded one, and the final clustering as the last entry - O(log n) full-size
// mappings as in a multigrid V-cycle. The levels inside the host tail are not recorded (an input that starts below
// host_tail_edges gets only the final clustering, i.e. the plain node-move search).
// Returns the node mapping from base_G's nodes to the final clusters.
template<template<typename> class VectorType>
VectorType<int> contraction_loop(Graph<VectorType>& base_G, Graph<VectorType>& lifted_G,
                                 const multicut_solver_options& opts,
                                 const bool with_dual, const bool is_lifted,
                                 std::vector<std::vector<int>>& timeline,
                                 const std::chrono::steady_clock::time_point begin,
                                 std::vector<VectorType<int>>* levels = nullptr,
                                 const bool dual_first = false, const int matching_state = -1,
                                 const long long host_tail_edges = -1)
{
    VectorType<int> node_mapping(base_G.num_nodes());
    thrust::sequence(node_mapping.begin(), node_mapping.end());

    // Matching contracts each positive edge in isolation, blind to negative
    // lifted edges between the merged clusters' neighbourhoods. On lifted
    // instances this greedy behaviour is much worse than the MST
    // contraction, which keeps negative lifted edges out of each component
    // (BSDS LMC, 20 instances: sum of energies -220.8k vs -281.9k for P).
    // is_lifted must come from the input: after the dual solve lifted_G also
    // holds triangulation chords, even for plain multicut.
    bool try_matching = matching_state >= 0 ? matching_state == 1
        : opts.matching_thresh_crossover_ratio <= 1.0 && !is_lifted;

    const long long tail_below = host_tail_edges >= 0 ? host_tail_edges
        : host_edge_limit<VectorType>(opts.host_tail_edges);
    const long long host_below = host_edge_limit<VectorType>(opts.host_small_edges);

    // number of clusters at the last recorded level, and whether the current clustering is recorded
    long long last_recorded = base_G.num_nodes();
    bool current_recorded = true;

    for (size_t iter = 0; base_G.num_directed_edges() > 0; ++iter)
    {
        // The host loop records no timeline and does not know the start time of the solve; its levels are not
        // recorded (the clustering it returns is).
        if (tail_below > 0 && opts.max_time_sec < 0 && !opts.dump_timeline
            && (long long)(base_G.num_directed_edges() + lifted_G.num_directed_edges()) < tail_below)
        {
            // the callers use the graphs after the loop only for output in verbose mode: only then they come back
            host_graph_arrays rest_base, rest_lifted;
            const std::vector<int> m = host_contraction_loop(to_host_arrays(base_G), to_host_arrays(lifted_G), opts,
                is_lifted, with_dual, with_dual && (iter > 0 || dual_first), try_matching ? 1 : 0,
                opts.verbose ? &rest_base : nullptr, opts.verbose ? &rest_lifted : nullptr);
            const VectorType<int> tail_mapping(m.begin(), m.end());
            map_node_labels<VectorType>(tail_mapping, node_mapping);
            base_G = from_host_arrays<VectorType>(rest_base);
            lifted_G = from_host_arrays<VectorType>(rest_lifted);
            // a tail that contracted nothing leaves the recorded clustering as it is
            if (!m.empty() && *std::max_element(m.begin(), m.end()) + 1 < (int)m.size())
                current_recorded = false;
            break;
        }
        if ((iter > 0 || dual_first) && with_dual)
        {
            Graph<VectorType> union_G = create_union_graph(base_G, lifted_G);
            bool dual_unchanged = false;
            // The duals of the contracted graphs separate conflicted cycles only: the lifted cut inequalities
            // and the options of the bound (primal cycles, bands, separators) stay in the initial dual. The cut
            // search on every level takes most of the per-level time on the GPU and does not improve the
            // decompositions; primal cycles on the levels change the energies by -0.04% (20 BSDS images).
            pdhg_dual_solver<VectorType>(union_G, base_G, lifted_G, false,
                                         opts.max_cycle_length_primal, opts.num_dual_itr_primal, 1, 1e-4,
                                         opts.verbose, opts.max_raw_triangles, opts.pdhg_omega,
                                         opts.pdhg_restart_period, 0, pdhg_band_options(), &dual_unchanged);
            // The extraction also absorbs the lifted edges that became parallel to base edges in the last
            // contraction. Without lifted edges the union is the base graph: if the dual returned it unchanged
            // (level without triangles), the extraction would return base_G as it is and a lifted graph without
            // nodes.
            if (dual_unchanged && lifted_G.num_directed_edges() == 0)
                lifted_G = Graph<VectorType>();
            else
                std::tie(base_G, lifted_G) = extract_costs_from_union(union_G, base_G);
        }

        VectorType<int> cur_node_mapping;
        int nr_edges_to_contract = 0;

        if (try_matching)
        {
            std::tie(cur_node_mapping, nr_edges_to_contract) =
                contraction_mapping_by_maximum_matching<VectorType>(
                    base_G, opts.mean_multiplier_mm, opts.verbose);

            if (opts.verbose)
                std::cout << "contraction " << iter << ": matching ("
                          << nr_edges_to_contract << " edges)\n";

            if (nr_edges_to_contract < (int)base_G.num_nodes() * opts.matching_thresh_crossover_ratio)
            {
                if (opts.verbose)
                {
                    std::cout << "# edges to contract = " << nr_edges_to_contract
                              << ", # vertices = " << base_G.num_nodes() << "\n";
                    std::cout << "switching to MST based contraction edge selection\n";
                }
                try_matching = false;
            }
        }
        else
        {
            // On small graphs the breadth-first search is a long sequence of tiny GPU steps.
            if (host_below > 0 && (long long)(base_G.num_directed_edges() + lifted_G.num_directed_edges()) < host_below)
            {
                auto [m, n] = host_find_contraction_mapping(to_host_arrays(base_G), to_host_arrays(lifted_G),
                                                            opts.bfs_bisect_after, opts.bfs_overflow_rounds);
                cur_node_mapping = VectorType<int>(m.begin(), m.end());
                nr_edges_to_contract = n;
            }
            else
                std::tie(cur_node_mapping, nr_edges_to_contract) = find_contraction_mapping<VectorType>(
                    base_G, lifted_G, opts.verbose, opts.bfs_bisect_after, opts.bfs_overflow_rounds);

            if (opts.verbose)
                std::cout << "contraction " << iter << ": MST ("
                          << nr_edges_to_contract << " edges)\n";
        }

        // When nothing else can be contracted, merge triangles of an attractive
        // lifted edge and two repulsive base edges whose total cost is
        // positive. Only valid on true costs, i.e. without reparametrization.
        bool used_triangle_contraction = false;
        if (nr_edges_to_contract == 0 && !with_dual && is_lifted && opts.lifted_triangle_contraction)
        {
            std::tie(cur_node_mapping, nr_edges_to_contract) =
                find_lifted_triangle_contraction_mapping<VectorType>(base_G, lifted_G, opts.verbose);
            used_triangle_contraction = nr_edges_to_contract > 0;
        }

        if (nr_edges_to_contract == 0)
        {
            if (opts.verbose)
                std::cout << "# iterations = " << iter << "\n";
            break;
        }

        Graph<VectorType> new_base_G = base_G.contract(cur_node_mapping);

        if (opts.verbose)
        {
            std::cout << "original G size " << base_G.num_nodes() << "\n";
            std::cout << "contracted G size " << new_base_G.num_nodes() << "\n";
        }
        assert(new_base_G.num_nodes() < base_G.num_nodes());

        // Lifted triangle contraction contracts negative base edges (the
        // positive lifted cost outweighs them): negative self-loops are
        // expected there.
        if (!used_triangle_contraction &&
            has_bad_contractions<VectorType>(new_base_G))
            throw std::runtime_error("Found bad contractions");

        base_G = std::move(new_base_G);

        Graph<VectorType> new_lifted_G;
        if (lifted_G.num_directed_edges() > 0)
        {
            if (opts.verbose)
                std::cout << "contracting lifted graph: " << lifted_G.num_directed_edges()
                          << " directed edges, " << lifted_G.num_nodes() << " nodes"
                          << ", node_mapping size " << cur_node_mapping.size() << "\n";
            new_lifted_G = lifted_G.contract(cur_node_mapping);
        }

        if (opts.verbose)
        {
            VectorType<float> base_slc = base_G.self_loop_costs();
            float energy_reduction = thrust::reduce(base_slc.begin(), base_slc.end());
            if (new_lifted_G.num_directed_edges() > 0)
            {
                VectorType<float> lifted_slc = new_lifted_G.self_loop_costs();
                energy_reduction += thrust::reduce(lifted_slc.begin(), lifted_slc.end());
            }
            std::cout << "energy reduction " << energy_reduction << "\n";
        }

        base_G.remove_self_loops();

        if (new_lifted_G.num_directed_edges() > 0)
            new_lifted_G.remove_self_loops();
        lifted_G = std::move(new_lifted_G);

        // Absorb lifted edges that became parallel to base edges after contraction. With the dual, the union and
        // extraction at the start of the next level do the same additions.
        if (!with_dual && lifted_G.num_directed_edges() > 0 && base_G.num_directed_edges() > 0)
        {
            Graph<VectorType> u = create_union_graph(base_G, lifted_G);
            std::tie(base_G, lifted_G) = extract_costs_from_union(u, base_G);
        }

        if (opts.verbose)
            std::cout << "energy after iteration " << iter << ": "
                      << base_G.sum() + lifted_G.sum()
                      << ", #components = " << base_G.num_nodes() << "\n";

        map_node_labels<VectorType>(cur_node_mapping, node_mapping);
        current_recorded = false;
        if (levels && 2 * (long long)base_G.num_nodes() <= last_recorded)
        {
            levels->push_back(node_mapping);
            last_recorded = base_G.num_nodes();
            current_recorded = true;
        }

        if (opts.dump_timeline)
        {
            std::vector<int> current_timeline(node_mapping.size());
            thrust::copy(node_mapping.begin(), node_mapping.end(), current_timeline.begin());
            timeline.push_back(current_timeline);
        }

        if (opts.max_time_sec >= 0)
        {
            auto end = std::chrono::steady_clock::now();
            auto time = std::chrono::duration_cast<std::chrono::seconds>(end - begin).count();
            if (time > opts.max_time_sec)
                break;
        }
    }
    // the last recorded level is the final clustering (multilevel_local_search starts one level below it)
    if (levels && !current_recorded)
        levels->push_back(node_mapping);
    return node_mapping;
}

// Forward edge (tail < head) between two different clusters.
struct is_cut_forward_edge_func {
    const int* tails;
    const int* heads;
    const int* labels;

    SOLVER_HOST_DEVICE
    bool operator()(const int e) const
    {
        return tails[e] < heads[e] && labels[tails[e]] != labels[heads[e]];
    }
};

// Edge e between clusters: (smaller label, larger label, cost).
struct map_edge_to_clusters_func {
    const int* tails;
    const int* heads;
    const float* costs;
    const int* labels;

    SOLVER_HOST_DEVICE
    thrust::tuple<int, int, float> operator()(const int e) const
    {
        const int a = labels[tails[e]];
        const int b = labels[heads[e]];
        return (a <= b) ? thrust::make_tuple(a, b, costs[e]) : thrust::make_tuple(b, a, costs[e]);
    }
};

// G.contract(labels) followed by remove_self_loops(), without sorting the
// edges inside clusters: they are dropped before the sort instead of after
// it. For a clustering with few clusters these are nearly all edges. The
// remaining edges keep their order (stable sort), so the summands of every
// contracted edge are the same and in the same order; on the GPU the sums can
// still differ in the last bits, since reduce_by_key groups the additions by
// the position in the array.
template<template<typename> class VectorType>
Graph<VectorType> contract_cut_edges(const Graph<VectorType>& G, const VectorType<int>& labels)
{
    const int m = (int)G.num_directed_edges();
    const int* l = thrust::raw_pointer_cast(labels.data());
    const is_cut_forward_edge_func is_cut{G.get_tails_ptr(), G.get_heads_ptr(), l};
    const size_t num_cut = thrust::count_if(thrust::make_counting_iterator(0),
                                            thrust::make_counting_iterator(m), is_cut);
    if (num_cut == 0)
    {
        // A graph without edges but with the right number of nodes is only
        // built by Graph::contract.
        Graph<VectorType> c = G.contract(labels);
        c.remove_self_loops();
        return c;
    }

    VectorType<int> cut_tails(num_cut), cut_heads(num_cut);
    VectorType<float> cut_costs(num_cut);
    const map_edge_to_clusters_func map_edge{G.get_tails_ptr(), G.get_heads_ptr(), G.get_costs_ptr(), l};
    thrust::copy_if(
        thrust::make_transform_iterator(thrust::make_counting_iterator(0), map_edge),
        thrust::make_transform_iterator(thrust::make_counting_iterator(m), map_edge),
        thrust::make_counting_iterator(0),
        thrust::make_zip_iterator(thrust::make_tuple(cut_tails.begin(), cut_heads.begin(), cut_costs.begin())),
        is_cut);

    auto key_begin = thrust::make_zip_iterator(thrust::make_tuple(cut_tails.begin(), cut_heads.begin()));
    auto key_end = thrust::make_zip_iterator(thrust::make_tuple(cut_tails.end(), cut_heads.end()));
    thrust::stable_sort_by_key(key_begin, key_end, cut_costs.begin());

    VectorType<int> out_tails(num_cut), out_heads(num_cut);
    VectorType<float> out_costs(num_cut);
    auto new_end = thrust::reduce_by_key(key_begin, key_end, cut_costs.begin(),
        thrust::make_zip_iterator(thrust::make_tuple(out_tails.begin(), out_heads.begin())),
        out_costs.begin());
    const size_t new_size = new_end.second - out_costs.begin();
    out_tails.resize(new_size);
    out_heads.resize(new_size);
    out_costs.resize(new_size);

    const int new_num_nodes = *thrust::max_element(labels.begin(), labels.end()) + 1;
    // is_symmetric=false adds the reverse edges and sorts.
    return Graph<VectorType>(new_num_nodes, std::move(out_tails), std::move(out_heads),
                             std::move(out_costs), false, false);
}

// Contract base_G / lifted_G (original costs) by a clustering, absorbing
// lifted edges that become parallel to base edges.
template<template<typename> class VectorType>
std::tuple<Graph<VectorType>, Graph<VectorType>> contract_by_clustering(
    const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G,
    const VectorType<int>& labels)
{
    MEASURE_CUMULATIVE_FUNCTION_EXECUTION_TIME;
    Graph<VectorType> cb = contract_cut_edges<VectorType>(base_G, labels);
    Graph<VectorType> cl;
    if (lifted_G.num_directed_edges() > 0)
        cl = contract_cut_edges<VectorType>(lifted_G, labels);
    if (cl.num_directed_edges() > 0 && cb.num_directed_edges() > 0)
    {
        Graph<VectorType> u = create_union_graph(cb, cl);
        std::tie(cb, cl) = extract_costs_from_union(u, cb);
    }
    return {std::move(cb), std::move(cl)};
}

// Multilevel node-move local search (V-cycle refinement as in multilevel
// graph partitioning). levels[k] is the node grouping after contraction
// iteration k of the primal. Starting from a coarse level, groups (intersected
// with the current clusters) are moved between clusters as a whole, then the
// next finer level is refined, ending with single nodes.
template<template<typename> class VectorType>
VectorType<int> multilevel_local_search(const Graph<VectorType>& base_G,
                                        const Graph<VectorType>& lifted_G,
                                        const VectorType<int>& init_labels,
                                        const std::vector<VectorType<int>>& levels,
                                        const multicut_solver_options& opts,
                                        int& total_rounds)
{
    const int N = (int)init_labels.size();
    VectorType<int> labels(init_labels);
    total_rounds = 0;
    // The last level is the clustering itself; groups equal to clusters
    // cannot move without disconnecting, so start one level below.
    for (int L = (int)levels.size() - 2; L >= 0; --L)
    {
        VectorType<int> groups = lifted_local_search_detail::connected_relabel<VectorType>(
            N, base_G.get_tails(), base_G.get_heads(), labels, &levels[L]);
        const int num_groups = thrust::reduce(groups.begin(), groups.end(), 0, thrust::maximum<int>()) + 1;
        if (num_groups == N)
            break; // finest level reached
        auto [gb, gl] = contract_by_clustering<VectorType>(base_G, lifted_G, groups);
        VectorType<int> group_labels(num_groups);
        thrust::scatter(labels.begin(), labels.end(), groups.begin(), group_labels.begin());
        int rounds = 0;
        VectorType<int> new_group_labels = lifted_local_search<VectorType>(
            gb, gl, group_labels, opts.local_search_rounds, opts.verbose, &rounds);
        total_rounds += rounds;
        if (opts.verbose)
            std::cout << "multilevel local search: level " << L << ", " << num_groups
                      << " groups, " << rounds << " rounds\n";
        thrust::gather(groups.begin(), groups.end(), new_group_labels.begin(), labels.begin());
    }
    int rounds = 0;
    labels = lifted_local_search<VectorType>(base_G, lifted_G, labels,
                                             opts.local_search_rounds, opts.verbose, &rounds);
    total_rounds += rounds;
    return labels;
}

inline pdhg_band_options band_options(const multicut_solver_options& opts)
{
    pdhg_band_options band;
    band.slack = opts.pdhg_band_slack;
    band.max_dist = opts.pdhg_band_max_dist;
    band.sparse = opts.pdhg_band_sparse;
    band.max_rows = opts.pdhg_max_rows;
    band.separators = opts.pdhg_separators;
    band.separator_radius = opts.pdhg_separator_radius;
    band.two_partitions = opts.pdhg_two_partitions;
    return band;
}

// Cost of a decomposition on G: sum of the costs of the edges between different clusters.
template<template<typename> class VectorType>
double labeling_energy(const Graph<VectorType>& G, const VectorType<int>& labels)
{
    if (G.num_directed_edges() == 0)
        return 0.0;
    const int* l = thrust::raw_pointer_cast(labels.data());
    auto first = thrust::make_zip_iterator(thrust::make_tuple(G.get_tails().begin(), G.get_heads().begin(), G.get_costs().begin()));
    // edges are stored in both directions
    return 0.5 * thrust::transform_reduce(first, first + G.num_directed_edges(),
        [l] SOLVER_HOST_DEVICE (const thrust::tuple<int,int,float>& e) {
            return l[thrust::get<0>(e)] != l[thrust::get<1>(e)] ? (double)thrust::get<2>(e) : 0.0;
        }, 0.0, thrust::plus<double>());
}

// Groups of nodes on which all labelings agree: connected components of the base edges whose endpoints
// have equal labels in every labeling, with consecutive labels. Every labeling is a coarsening of them.
template<template<typename> class VectorType>
VectorType<int> agreement_groups(const Graph<VectorType>& base_G, const std::vector<VectorType<int>>& labelings)
{
    const int n = base_G.num_nodes(), m = base_G.num_directed_edges();
    VectorType<int> agree(m, 1);
    const int* t_ptr = base_G.get_tails_ptr();
    const int* h_ptr = base_G.get_heads_ptr();
    int* a_ptr = thrust::raw_pointer_cast(agree.data());
    for (const auto& lab : labelings)
    {
        const int* l = thrust::raw_pointer_cast(lab.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [=] SOLVER_HOST_DEVICE (const int e) { if (l[t_ptr[e]] != l[h_ptr[e]]) a_ptr[e] = 0; });
    }
    const int na = thrust::count(agree.begin(), agree.end(), 1);
    VectorType<int> at(na), ah(na);
    thrust::copy_if(base_G.get_tails().begin(), base_G.get_tails().end(), agree.begin(), at.begin(),
                    [] SOLVER_HOST_DEVICE (const int a) { return a == 1; });
    thrust::copy_if(base_G.get_heads().begin(), base_G.get_heads().end(), agree.begin(), ah.begin(),
                    [] SOLVER_HOST_DEVICE (const int a) { return a == 1; });
    VectorType<int> cc = connected_components::compute_cc<VectorType>(n, at, ah);
    return compress_label_sequence<VectorType>(cc, n - 1);
}

// Copy of G with costs multiplied by 1 + noise * u, u in [-1, 1] a hash of the undirected edge and seed
// (equal for both directions of an edge).
template<template<typename> class VectorType>
Graph<VectorType> perturbed_costs(const Graph<VectorType>& G, const float noise, const int seed)
{
    Graph<VectorType> P = G;
    if (G.num_directed_edges() == 0)
        return P;
    const int* t_ptr = P.get_tails_ptr();
    const int* h_ptr = P.get_heads_ptr();
    float* c_ptr = P.get_writeable_costs_ptr();
    const unsigned long long s = 0x9e3779b97f4a7c15ULL * (unsigned long long)(seed + 1);
    thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator((int)P.num_directed_edges()),
        [=] SOLVER_HOST_DEVICE (const int e) {
            const int a = t_ptr[e] < h_ptr[e] ? t_ptr[e] : h_ptr[e], b = t_ptr[e] < h_ptr[e] ? h_ptr[e] : t_ptr[e];
            const unsigned long long k = (unsigned long long)pdhg_detail::edge_key(a, b);
            const float u = (float)(pdhg_detail::mix64(k ^ s) >> 40) / (float)(1ULL << 24) * 2.0f - 1.0f;
            c_ptr[e] *= 1.0f + noise * u;
        });
    return P;
}

// Smooth random field on the nodes of G (i.i.d. uniform noise, `iters` rounds of averaging over the neighbours in G),
// normalized to mean 0 and standard deviation 1.
template<template<typename> class VectorType>
VectorType<float> smooth_node_field(const Graph<VectorType>& G, const int seed, const int iters)
{
    const int n = G.num_nodes(), m = G.num_directed_edges();
    VectorType<float> r(n);
    const unsigned long long s = 0x9e3779b97f4a7c15ULL * (unsigned long long)(seed + 7);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), r.begin(),
        [=] SOLVER_HOST_DEVICE (const int v) { return (float)(pdhg_detail::mix64((unsigned long long)v ^ s) >> 40) / (float)(1ULL << 24) * 2.0f - 1.0f; });
    if (m == 0) return r;
    // the edges of a Graph are sorted by tail: the neighbours of v are the heads off[v], ..., off[v + 1] - 1
    const VectorType<int> offsets = G.compute_node_offsets();
    const int* off = thrust::raw_pointer_cast(offsets.data());
    const int* h_ptr = G.get_heads_ptr();
    VectorType<float> next(n);
    for (int it = 0; it < iters; ++it)
    {
        const float* r_ptr = thrust::raw_pointer_cast(r.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), next.begin(),
            [=] SOLVER_HOST_DEVICE (const int v) {
                float sum = 0.0f;
                for (int e = off[v]; e < off[v + 1]; ++e)
                    sum += r_ptr[h_ptr[e]];
                return (r_ptr[v] + sum) / (1.0f + (float)(off[v + 1] - off[v]));
            });
        r.swap(next);
    }
    const float mean = thrust::reduce(r.begin(), r.end(), 0.0f) / (float)n;
    const float var = thrust::transform_reduce(r.begin(), r.end(), [=] SOLVER_HOST_DEVICE (const float v) { return (v - mean) * (v - mean); },
                                               0.0f, thrust::plus<float>()) / (float)n;
    const float sd = var > 0.0f ? std::sqrt(var) : 1.0f;
    thrust::transform(r.begin(), r.end(), r.begin(), [=] SOLVER_HOST_DEVICE (const float v) { return (v - mean) / sd; });
    return r;
}

// Costs scaled by 1 + a * (r_u + r_v) / 2 * sign(c): attractive edges stronger and repulsive ones weaker where the
// field is positive (regions that tend to merge), the opposite where it is negative.
template<template<typename> class VectorType>
void apply_node_field(Graph<VectorType>& G, const VectorType<float>& r, const float a)
{
    if (G.num_directed_edges() == 0) return;
    const int* t_ptr = G.get_tails_ptr();
    const int* h_ptr = G.get_heads_ptr();
    float* c_ptr = G.get_writeable_costs_ptr();
    const float* r_ptr = thrust::raw_pointer_cast(r.data());
    thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator((int)G.num_directed_edges()),
        [=] SOLVER_HOST_DEVICE (const int e) {
            float f = 1.0f + a * 0.5f * (r_ptr[t_ptr[e]] + r_ptr[h_ptr[e]]) * (c_ptr[e] > 0.0f ? 1.0f : -1.0f);
            c_ptr[e] *= f > 0.05f ? f : 0.05f;
        });
}

// Disjoint union of k copies of G (copy c on the nodes c * n, ..., c * n + n - 1, n = G.num_nodes()).
template<template<typename> class VectorType>
Graph<VectorType> disjoint_copies(const Graph<VectorType>& G, const int k, const int n)
{
    const int m = G.num_directed_edges();
    if (m == 0 || k == 0)
        return Graph<VectorType>();
    VectorType<int> tails((size_t)k * m), heads((size_t)k * m);
    VectorType<float> costs((size_t)k * m);
    const int* t_ptr = G.get_tails_ptr();
    const int* h_ptr = G.get_heads_ptr();
    const float* c_ptr = G.get_costs_ptr();
    int* tt = thrust::raw_pointer_cast(tails.data());
    int* hh = thrust::raw_pointer_cast(heads.data());
    float* cc = thrust::raw_pointer_cast(costs.data());
    thrust::for_each(thrust::make_counting_iterator<long long>(0), thrust::make_counting_iterator<long long>((long long)k * m),
        [=] SOLVER_HOST_DEVICE (const long long q) {
            const int e = (int)(q % m), c = (int)(q / m);
            tt[q] = t_ptr[e] + c * n; hh[q] = h_ptr[e] + c * n; cc[q] = c_ptr[e];
        });
    return Graph<VectorType>(k * n, std::move(tails), std::move(heads), std::move(costs), false, true);
}

// Weights of the threshold dynamics: the union graph of the base and lifted edges with w = c for repulsive edges and
// cmax (c / cmax)^(1 + power) for attractive ones (weak attractive edges become barriers: the walls follow the
// valleys of the costs).
template<template<typename> class VectorType>
Graph<VectorType> threshold_dynamics_weights(const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G,
                                             const float power)
{
    Graph<VectorType> W = create_union_graph(base_G, lifted_G);
    const float cmax = W.max();
    if (power > 0.0f && cmax > 0.0f)
    {
        float* w_ptr = W.get_writeable_costs_ptr();
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator((int)W.num_directed_edges()),
            [=] SOLVER_HOST_DEVICE (const int e) {
                if (w_ptr[e] > 0.0f)
                    w_ptr[e] = cmax * std::pow(w_ptr[e] / cmax, 1.0f + power);
            });
    }
    return W;
}

// Threshold dynamics (graph MBO scheme) for the two-colouring energy sum_e c_e [f_u != f_v], f in {-1, 1}: starting
// from the sign of a smooth random node field, `rounds` times `steps` steps of the lazy signed diffusion
// f_u <- (f_u + sum_v w_uv f_v / sum_v |w_uv|) / 2 over the edges of W (threshold_dynamics_weights; attractive edges
// average, repulsive edges average the flipped value), then f <- sign(f). The domain walls move by weighted
// curvature: they are pinned where the coupling is weak or repulsive (contours) and straighten across attractive
// regions, which closes the gaps of open contours (the contraction algorithms merge through such gaps).
// Returns the two-colouring (0 / 1). It is meant as a fusion proposal, not as a decomposition (its classes are not
// connected): fusion only uses which base edges a proposal cuts.
template<template<typename> class VectorType>
VectorType<int> threshold_dynamics_coloring(const Graph<VectorType>& base_G, const Graph<VectorType>& W,
                                            const int seed, const int rounds,
                                            const int steps = 20, const int field_iters = 20)
{
    const int n = base_G.num_nodes();
    VectorType<float> f = smooth_node_field<VectorType>(base_G, seed, field_iters), next(n);
    const VectorType<int> offsets = W.compute_node_offsets();
    const int* off = thrust::raw_pointer_cast(offsets.data());
    const int* h_ptr = W.get_heads_ptr();
    const float* w_ptr = W.get_costs_ptr();
    auto threshold = [&]() {
        thrust::transform(f.begin(), f.end(), f.begin(), [] SOLVER_HOST_DEVICE (const float v) { return v >= 0.0f ? 1.0f : -1.0f; });
    };
    threshold();
    for (int r = 0; r < rounds; ++r)
    {
        for (int it = 0; it < steps; ++it)
        {
            const float* f_ptr = thrust::raw_pointer_cast(f.data());
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), next.begin(),
                [=] SOLVER_HOST_DEVICE (const int v) {
                    float sum = 0.0f, den = 0.0f;
                    for (int e = off[v]; e < off[v + 1]; ++e)
                    {
                        sum += w_ptr[e] * f_ptr[h_ptr[e]];
                        den += w_ptr[e] < 0.0f ? -w_ptr[e] : w_ptr[e];
                    }
                    return den > 0.0f ? 0.5f * (f_ptr[v] + sum / den) : f_ptr[v];
                });
            f.swap(next);
        }
        threshold();
    }
    VectorType<int> colors(n);
    thrust::transform(f.begin(), f.end(), colors.begin(), [] SOLVER_HOST_DEVICE (const float v) { return v > 0.0f ? 1 : 0; });
    return colors;
}

} // namespace rama_solver_detail

// Lifted multicut solver. Works on both CPU (thrust::host_vector) and GPU (thrust::device_vector).
// The standard multicut is the special case with an empty lifted graph.
// Returns (node_mapping, lower_bound, timeline).
template<template<typename> class VectorType>
std::tuple<VectorType<int>, double, std::vector<std::vector<int>>>
rama_solver(Graph<VectorType>& base_G, Graph<VectorType>& lifted_G,
            const multicut_solver_options& opts)
{
    MEASURE_CUMULATIVE_FUNCTION_EXECUTION_TIME;
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

    // Decide once whether this is a lifted multicut problem.
    // Must be checked before any dual solving, because triangulation
    // introduces diagonal edges that end up in lifted_G via
    // extract_costs_from_union — those are NOT original lifted edges.
    const bool is_lifted = lifted_G.num_directed_edges() > 0;
    const bool use_cut_factors = opts.use_lifted_cut_constraints && is_lifted;

    // Original problem, kept for local search and final validation.
    const Graph<VectorType> input_base_G = base_G;
    const Graph<VectorType> input_lifted_G = lifted_G;

    // Initial dual solve on union graph
    Graph<VectorType> union_G = create_union_graph(base_G, lifted_G);
    double final_lb = pdhg_dual_solver<VectorType>(union_G, base_G, lifted_G,
        use_cut_factors, opts.max_cycle_length_lb, opts.num_dual_itr_lb,
        opts.num_outer_itr_dual, 1e-4, opts.verbose, opts.max_raw_triangles, opts.pdhg_omega,
        opts.pdhg_restart_period, opts.pdhg_primal_cycles, rama_solver_detail::band_options(opts));
    std::tie(base_G, lifted_G) = extract_costs_from_union(union_G, base_G);

    if (opts.verbose)
        std::cout << "initial energy = " << base_G.sum() + lifted_G.sum() << "\n";

    std::vector<std::vector<int>> timeline;

    if (opts.only_compute_lb)
        return {VectorType<int>(), final_lb, timeline};

    std::vector<VectorType<int>> levels;
    VectorType<int> node_mapping = rama_solver_detail::contraction_loop<VectorType>(
        base_G, lifted_G, opts, true, is_lifted, timeline, begin,
        opts.local_search_multilevel ? &levels : nullptr);

    // Greedy merging of adjacent clusters on the original costs (contraction
    // without dual reparametrization on the graph contracted by labels).
    auto merge_clusters = [&](VectorType<int>& labels) {
        auto [cb, cl] = rama_solver_detail::contract_by_clustering<VectorType>(
            input_base_G, input_lifted_G, labels);
        multicut_solver_options merge_opts = opts;
        merge_opts.dump_timeline = false;
        std::vector<std::vector<int>> no_timeline;
        VectorType<int> merge_mapping;
        // The merge loop on a small graph is a sequence of tiny steps; on the GPU it runs on the host.
        const long long host_below = rama_solver_detail::host_edge_limit<VectorType>(opts.host_small_edges);
        if (host_below > 0 && cb.num_directed_edges() > 0
            && (long long)(cb.num_directed_edges() + cl.num_directed_edges()) < host_below)
        {
            const std::vector<int> m = host_contraction_loop(rama_solver_detail::to_host_arrays(cb),
                rama_solver_detail::to_host_arrays(cl), merge_opts, is_lifted);
            merge_mapping = VectorType<int>(m.begin(), m.end());
        }
        else
            merge_mapping = rama_solver_detail::contraction_loop<VectorType>(
                cb, cl, merge_opts, false, is_lifted, no_timeline, begin);
        const int num_merges = merge_mapping.empty() ? 0 : (int)merge_mapping.size() -
            (thrust::reduce(merge_mapping.begin(), merge_mapping.end(), 0, thrust::maximum<int>()) + 1);
        rama_solver_detail::map_node_labels<VectorType>(merge_mapping, labels);
        return num_merges;
    };

    // The dual-guided contraction stops once no edge has positive
    // reparametrized cost, which can leave clusters whose merge pays off on
    // the original costs (BSDS LMC, PD, 20 instances: -287.8k -> -292.8k).
    // Continue contracting on the original costs.
    const int num_finish_merges = merge_clusters(node_mapping);
    if (opts.verbose)
        std::cout << "final energy = " << base_G.sum() + lifted_G.sum()
                  << ", " << num_finish_merges << " merges on original costs\n";
    if (opts.dump_timeline && num_finish_merges > 0)
    {
        std::vector<int> current_timeline(node_mapping.size());
        thrust::copy(node_mapping.begin(), node_mapping.end(), current_timeline.begin());
        timeline.push_back(current_timeline);
    }

    // Alternate node-move local search and greedy cluster merging.
    for (int cycle = 0; cycle < opts.local_search_cycles; ++cycle)
    {
        int rounds = 0;
        VectorType<int> ls_labels = (opts.local_search_multilevel && cycle == 0)
            ? rama_solver_detail::multilevel_local_search<VectorType>(
                  input_base_G, input_lifted_G, node_mapping, levels, opts, rounds)
            : lifted_local_search<VectorType>(
                  input_base_G, input_lifted_G, node_mapping, opts.local_search_rounds,
                  opts.verbose, &rounds, true); // node_mapping: contractions along base edges
        // Without an accepted round the clustering is the one on which the
        // previous merge_clusters stopped.
        const bool same_clustering = rounds == 0 && !(opts.local_search_multilevel && cycle == 0);
        const int num_merges = same_clustering ? 0 : merge_clusters(ls_labels);
        node_mapping = std::move(ls_labels);
        if (opts.verbose)
            std::cout << "local search cycle " << cycle << ": " << rounds
                      << " move rounds, " << num_merges << " merges\n";
        if (rounds == 0 && num_merges == 0)
            break;
    }

    // Fusion: the problem contracted by the groups on which the proposals (the decompositions of PD, of the
    // purely primal contraction, ...) agree is solved by the same algorithm. Each proposal is a solution of
    // the contracted problem; the best decomposition is kept.
    if (opts.fusion && input_base_G.num_directed_edges() > 0)
    {
        std::vector<VectorType<int>> proposals;
        proposals.push_back(node_mapping);
        std::vector<std::vector<int>> no_timeline;
        // the purely primal contraction (unless that is already the first proposal)
        if (opts.num_dual_itr_lb > 0 || opts.local_search_cycles > 0)
        {
            Graph<VectorType> pb = input_base_G, pl = input_lifted_G;
            VectorType<int> lab = rama_solver_detail::contraction_loop<VectorType>(
                pb, pl, opts, false, is_lifted, no_timeline, begin);
            merge_clusters(lab);
            proposals.push_back(std::move(lab));
        }
        // purely primal contraction on randomly perturbed costs; batches of copies of the problem are
        // contracted at once as one disjoint graph (one pass instead of one per proposal). With a field amplitude,
        // the costs are also perturbed by a smooth random field on the nodes (whole regions tend to merge or to cut).
        const long long directed = (long long)input_base_G.num_directed_edges() + input_lifted_G.num_directed_edges();
        auto perturbed_proposals = [&](const int num, const int seed0, const float field_amp, std::vector<VectorType<int>>& out) {
            const int per_batch = (int)std::max(1LL, std::min((long long)num, (64LL << 20) / std::max(1LL, directed)));
            for (int k0 = 0; k0 < num; k0 += per_batch)
            {
                const int kb = std::min(per_batch, num - k0), n = input_base_G.num_nodes();
                Graph<VectorType> rb = rama_solver_detail::disjoint_copies<VectorType>(input_base_G, kb, n);
                Graph<VectorType> rl = rama_solver_detail::disjoint_copies<VectorType>(input_lifted_G, kb, n);
                Graph<VectorType> pb = rama_solver_detail::perturbed_costs<VectorType>(rb, opts.fusion_noise, seed0 + k0);
                Graph<VectorType> pl = rama_solver_detail::perturbed_costs<VectorType>(rl, opts.fusion_noise, seed0 + k0);
                if (field_amp > 0.0f)
                {
                    const VectorType<float> field = rama_solver_detail::smooth_node_field<VectorType>(rb, seed0 + k0, opts.fusion_field_iters);
                    rama_solver_detail::apply_node_field<VectorType>(pb, field, field_amp);
                    rama_solver_detail::apply_node_field<VectorType>(pl, field, field_amp);
                }
                VectorType<int> lab = rama_solver_detail::contraction_loop<VectorType>(
                    pb, pl, opts, false, is_lifted, no_timeline, begin);
                // greedy merging on the original costs (as merge_clusters, on the copies)
                {
                    auto [cb, cl] = rama_solver_detail::contract_by_clustering<VectorType>(rb, rl, lab);
                    multicut_solver_options merge_opts = opts;
                    merge_opts.dump_timeline = false;
                    VectorType<int> merge_mapping = rama_solver_detail::contraction_loop<VectorType>(
                        cb, cl, merge_opts, false, is_lifted, no_timeline, begin);
                    rama_solver_detail::map_node_labels<VectorType>(merge_mapping, lab);
                }
                const int max_label = thrust::reduce(lab.begin(), lab.end(), 0, thrust::maximum<int>());
                for (int c = 0; c < kb; ++c)
                {
                    VectorType<int> sub(lab.begin() + (size_t)c * n, lab.begin() + (size_t)(c + 1) * n);
                    out.push_back(compress_label_sequence<VectorType>(sub, max_label));
                }
            }
        };
        perturbed_proposals(opts.fusion_random, 0, 0.0f, proposals);
        // region-perturbed proposals: fused in a chain of their own (they find global closures, e.g. of an object
        // outline, but would pull the main chain into another basin), whose result is fused with the main one
        std::vector<VectorType<int>> field_proposals;
        if (opts.fusion_field > 0)
            perturbed_proposals(opts.fusion_field, 1 << 20, opts.fusion_field_amp, field_proposals);
        auto energy_of = [&](const VectorType<int>& lab) {
            return rama_solver_detail::labeling_energy<VectorType>(input_base_G, lab) +
                rama_solver_detail::labeling_energy<VectorType>(input_lifted_G, lab);
        };
        // solve the problem contracted by the agreement groups of labs; returns the fused labeling
        // (empty if there is nothing to solve)
        // (inner: options of the solve of the fused problem instead of the default ones)
        auto fuse = [&](const std::vector<VectorType<int>>& labs, const multicut_solver_options* inner = nullptr) {
            VectorType<int> groups = rama_solver_detail::agreement_groups<VectorType>(input_base_G, labs);
            const int num_groups = thrust::reduce(groups.begin(), groups.end(), 0, thrust::maximum<int>()) + 1;
            auto [fb, fl] = rama_solver_detail::contract_by_clustering<VectorType>(input_base_G, input_lifted_G, groups);
            if (fb.num_directed_edges() == 0)
                return VectorType<int>();
            multicut_solver_options fopts = inner ? *inner : opts;
            if (!inner)
                fopts.fusion = false;
            fopts.dump_timeline = false;
            fopts.verbose = false;
            if (opts.num_dual_itr_lb == 0)
            {
                // purely primal proposals: the small fused problems are solved with PD
                const multicut_solver_options pd;
                fopts.max_cycle_length_lb = pd.max_cycle_length_lb;
                fopts.num_dual_itr_lb = pd.num_dual_itr_lb;
                fopts.max_cycle_length_primal = pd.max_cycle_length_primal;
                fopts.num_dual_itr_primal = pd.num_dual_itr_primal;
            }
            auto [fmap, flb, ftl] = rama_solver<VectorType>(fb, fl, fopts);
            if ((int)fmap.size() < num_groups)
            {
                // groups after the largest one with an edge are isolated: own clusters
                const int old = fmap.size();
                const int next = old > 0 ? thrust::reduce(fmap.begin(), fmap.end(), 0, thrust::maximum<int>()) + 1 : 0;
                fmap.resize(num_groups);
                thrust::sequence(fmap.begin() + old, fmap.end(), next);
            }
            VectorType<int> fused(groups.size());
            thrust::gather(groups.begin(), groups.end(), fmap.begin(), fused.begin());
            if (opts.verbose)
                std::cout << "fusion of " << labs.size() << " labelings: " << num_groups << " groups, energy "
                          << energy_of(fused) << "\n";
            return fused;
        };
        std::vector<double> energies;
        for (const auto& lab : proposals)
            energies.push_back(energy_of(lab));
        if (opts.verbose)
            for (int k = 0; k < (int)proposals.size(); ++k)
                std::cout << "fusion (" << input_base_G.num_nodes()
                          << " nodes): proposal " << k << " energy " << energies[k] << "\n";
        int best_k = std::min_element(energies.begin(), energies.end()) - energies.begin();
        VectorType<int> best = proposals[best_k];
        double best_e = energies[best_k];
        auto keep = [&](VectorType<int>&& lab) {
            if (lab.empty())
                return;
            const double e = energy_of(lab);
            if (e < best_e)
            {
                best_e = e;
                best = std::move(lab);
            }
        };
        // fuse the best so far with one proposal after the other, in the order of their energies (never worse
        // than the best proposal at any step)
        {
            std::vector<int> order(proposals.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](const int a, const int b) { return energies[a] < energies[b]; });
            for (int q = 1; q < (int)order.size(); ++q)
                keep(fuse({best, proposals[order[q]]}));
        }
        if (!field_proposals.empty())
        {
            std::vector<double> fe;
            for (const auto& lab : field_proposals)
                fe.push_back(energy_of(lab));
            std::vector<int> order(field_proposals.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](const int a, const int b) { return fe[a] < fe[b]; });
            VectorType<int> fbest = field_proposals[order[0]];
            double fbest_e = fe[order[0]];
            for (int q = 1; q < (int)order.size(); ++q)
            {
                VectorType<int> lab = fuse({fbest, field_proposals[order[q]]});
                if (lab.empty())
                    continue;
                const double e = energy_of(lab);
                if (e < fbest_e)
                {
                    fbest_e = e;
                    fbest = std::move(lab);
                }
            }
            if (opts.verbose)
                std::cout << "fusion: main chain " << best_e << ", field chain " << fbest_e << "\n";
            VectorType<int> both = fuse({best, fbest});
            keep(std::move(both));
            keep(std::move(fbest));
        }
        // threshold dynamics proposals: two-colourings whose walls follow the contours and close their gaps.
        // The walls of several proposals are needed to close one contour, so they are fused with the best eight at
        // a time. The fused problem is small (a few thousand groups), but the contraction leaks through the gaps on
        // it as well: it is solved with fusion itself (random and field proposals on the contracted graph, which
        // are cheap there and reach the closures)
        Graph<VectorType> wall_weights;
        if (opts.fusion_mbo > 0)
            wall_weights = rama_solver_detail::threshold_dynamics_weights<VectorType>(
                input_base_G, input_lifted_G, opts.fusion_mbo_power);
        for (int k0 = 0; k0 < opts.fusion_mbo; k0 += 8)
        {
            std::vector<VectorType<int>> walls;
            for (int k = k0; k < std::min(k0 + 8, opts.fusion_mbo); ++k)
                walls.push_back(rama_solver_detail::threshold_dynamics_coloring<VectorType>(
                    input_base_G, wall_weights, (12 << 20) + k, opts.fusion_mbo_rounds));
            walls.push_back(best);
            multicut_solver_options inner = opts;
            inner.fusion = true;
            inner.fusion_mbo = 0;
            inner.fusion_random = 16;
            inner.fusion_field = 16;
            keep(fuse(walls, &inner));
        }
        node_mapping = std::move(best);
    }

    rama_solver_detail::validate_clustering_connectivity<VectorType>(
        input_base_G.num_nodes(), input_base_G.get_tails(), input_base_G.get_heads(),
        node_mapping);

    return {node_mapping, final_lb, timeline};
}

// Standard multicut solver (special case with no lifted edges).
template<template<typename> class VectorType>
std::tuple<VectorType<int>, double, std::vector<std::vector<int>>>
rama_solver(Graph<VectorType>& G, const multicut_solver_options& opts)
{
    Graph<VectorType> empty_lifted;
    return rama_solver(G, empty_lifted, opts);
}

// Explicit instantiation declarations.
extern template
std::tuple<thrust::host_vector<int>, double, std::vector<std::vector<int>>>
rama_solver<thrust::host_vector>(
    Graph<thrust::host_vector>&, Graph<thrust::host_vector>&,
    const multicut_solver_options&);

extern template
std::tuple<thrust::device_vector<int>, double, std::vector<std::vector<int>>>
rama_solver<thrust::device_vector>(
    Graph<thrust::device_vector>&, Graph<thrust::device_vector>&,
    const multicut_solver_options&);

extern template
std::tuple<thrust::host_vector<int>, double, std::vector<std::vector<int>>>
rama_solver<thrust::host_vector>(
    Graph<thrust::host_vector>&, const multicut_solver_options&);

extern template
std::tuple<thrust::device_vector<int>, double, std::vector<std::vector<int>>>
rama_solver<thrust::device_vector>(
    Graph<thrust::device_vector>&, const multicut_solver_options&);
