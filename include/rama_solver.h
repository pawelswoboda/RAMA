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

#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <tuple>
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

// Greedy contraction loop. Repeatedly contracts base edges (matching or
// MST) until nothing is left to contract. If
// with_dual, the costs are reparametrized by a few dual iterations (on cycle
// inequalities) before every contraction (iteration > 0; the caller does the
// initial dual solve).
// With guide costs (guide_base0 / guide_lifted0, the reparametrized costs of
// the initial dual), base_G / lifted_G keep the original costs: the
// contraction set is chosen on the guide costs, the original costs are
// contracted, and every level's dual is solved on the contracted original costs.
// Returns the node mapping from base_G's nodes to the final clusters.
template<template<typename> class VectorType>
VectorType<int> contraction_loop(Graph<VectorType>& base_G, Graph<VectorType>& lifted_G,
                                 const multicut_solver_options& opts,
                                 const bool with_dual, const bool is_lifted,
                                 std::vector<std::vector<int>>& timeline,
                                 const std::chrono::steady_clock::time_point begin,
                                 std::vector<VectorType<int>>* levels = nullptr,
                                 const Graph<VectorType>* guide_base0 = nullptr,
                                 const Graph<VectorType>* guide_lifted0 = nullptr)
{
    VectorType<int> node_mapping(base_G.num_nodes());
    thrust::sequence(node_mapping.begin(), node_mapping.end());
    const bool guided = guide_base0 != nullptr;
    Graph<VectorType> guide_base, guide_lifted;

    // Matching contracts each positive edge in isolation, blind to negative
    // lifted edges between the merged clusters' neighbourhoods. On lifted
    // instances this greedy behaviour is much worse than the MST
    // contraction, which keeps negative lifted edges out of each component
    // (BSDS LMC, 20 instances: sum of energies -220.8k vs -281.9k for P).
    // is_lifted must come from the input: after the dual solve lifted_G also
    // holds triangulation chords, even for plain multicut.
    bool try_matching = opts.matching_thresh_crossover_ratio <= 1.0 &&
        (!is_lifted || opts.lifted_matching);

    for (size_t iter = 0; base_G.num_directed_edges() > 0; ++iter)
    {
        if (iter > 0 && with_dual)
        {
            Graph<VectorType> union_G = create_union_graph(base_G, lifted_G);
            // The duals of the contracted graphs separate cycles only: the lifted cut inequalities stay in
            // the initial dual (and hence in the bound). Their search on every level takes most of the
            // per-level time on the GPU and does not improve the decompositions.
            pdhg_dual_solver<VectorType>(union_G, base_G, lifted_G, false,
                                         opts.max_cycle_length_primal, opts.num_dual_itr_primal, 1, 1e-4,
                                         opts.verbose, opts.max_raw_triangles,
                                         opts.ring_radius, opts.pdhg_omega,
                                         opts.pdhg_restart_period, opts.pdhg_decode,
                                         opts.pdhg_primal_cycles);
            if (guided)
                std::tie(guide_base, guide_lifted) = extract_costs_from_union(union_G, base_G);
            else
                std::tie(base_G, lifted_G) = extract_costs_from_union(union_G, base_G);
        }
        else if (guided && iter == 0)
        {
            guide_base = *guide_base0;
            guide_lifted = *guide_lifted0;
        }
        // costs on which the contraction set is chosen
        const Graph<VectorType>& sel_base_G = guided ? guide_base : base_G;
        const Graph<VectorType>& sel_lifted_G = guided ? guide_lifted : lifted_G;

        VectorType<int> cur_node_mapping;
        int nr_edges_to_contract = 0;

        if (try_matching)
        {
            std::tie(cur_node_mapping, nr_edges_to_contract) =
                contraction_mapping_by_maximum_matching<VectorType>(
                    sel_base_G, opts.mean_multiplier_mm, opts.verbose);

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
            std::tie(cur_node_mapping, nr_edges_to_contract) =
                find_contraction_mapping<VectorType>(sel_base_G, sel_lifted_G, opts.verbose);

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
        // positive lifted cost outweighs them), and with guide costs the
        // contracted costs are not the ones the set was chosen on: negative
        // self-loops are expected there.
        if (!guided && !used_triangle_contraction &&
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

        // Absorb lifted edges that became parallel to base edges after contraction.
        if (lifted_G.num_directed_edges() > 0 && base_G.num_directed_edges() > 0)
        {
            Graph<VectorType> u = create_union_graph(base_G, lifted_G);
            std::tie(base_G, lifted_G) = extract_costs_from_union(u, base_G);
        }

        if (opts.verbose)
            std::cout << "energy after iteration " << iter << ": "
                      << base_G.sum() + lifted_G.sum()
                      << ", #components = " << base_G.num_nodes() << "\n";

        map_node_labels<VectorType>(cur_node_mapping, node_mapping);
        if (levels)
            levels->push_back(node_mapping);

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
    return node_mapping;
}

// Contract base_G / lifted_G (original costs) by a clustering, absorbing
// lifted edges that become parallel to base edges.
template<template<typename> class VectorType>
std::tuple<Graph<VectorType>, Graph<VectorType>> contract_by_clustering(
    const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G,
    const VectorType<int>& labels)
{
    Graph<VectorType> cb = base_G.contract(labels);
    cb.remove_self_loops();
    Graph<VectorType> cl;
    if (lifted_G.num_directed_edges() > 0)
    {
        cl = lifted_G.contract(labels);
        cl.remove_self_loops();
    }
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
    VectorType<int> t(G.get_tails()), h(G.get_heads());
    thrust::sort_by_key(t.begin(), t.end(), h.begin());
    VectorType<int> deg(n, 0), keys(n);
    VectorType<float> sums(n), part(n), vals(m);
    {
        VectorType<int> ones(m, 1), cnt(n);
        const int nk = std::distance(keys.begin(), thrust::reduce_by_key(t.begin(), t.end(), ones.begin(), keys.begin(), cnt.begin()).first);
        thrust::scatter(cnt.begin(), cnt.begin() + nk, keys.begin(), deg.begin());
    }
    const int* d_ptr = thrust::raw_pointer_cast(deg.data());
    for (int it = 0; it < iters; ++it)
    {
        const float* r_ptr = thrust::raw_pointer_cast(r.data());
        thrust::transform(h.begin(), h.end(), vals.begin(), [=] SOLVER_HOST_DEVICE (const int w) { return r_ptr[w]; });
        thrust::fill(sums.begin(), sums.end(), 0.0f);
        const int nk = std::distance(keys.begin(), thrust::reduce_by_key(t.begin(), t.end(), vals.begin(), keys.begin(), part.begin()).first);
        thrust::scatter(part.begin(), part.begin() + nk, keys.begin(), sums.begin());
        const float* s_ptr = thrust::raw_pointer_cast(sums.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), r.begin(),
            [=] SOLVER_HOST_DEVICE (const int v) { return (r_ptr[v] + s_ptr[v]) / (1.0f + (float)d_ptr[v]); });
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

// Threshold dynamics (graph MBO scheme) for the two-colouring energy sum_e c_e [f_u != f_v], f in {-1, 1}: starting
// from the sign of a smooth random node field, `rounds` times `steps` steps of the lazy signed diffusion
// f_u <- (f_u + sum_v w_uv f_v / sum_v |w_uv|) / 2 over the base and lifted edges (attractive edges average,
// repulsive edges average the flipped value), then f <- sign(f). The domain walls move by weighted curvature: they
// are pinned where the coupling is weak or repulsive (contours) and straighten across attractive regions, which
// closes the gaps of open contours (the contraction algorithms merge through such gaps). Weights: w = c for
// repulsive edges, cmax (c / cmax)^(1 + power) for attractive ones (weak attractive edges become barriers, the walls
// follow the valleys of the costs). Returns the connected components (in the base graph) of the two sign classes:
// an over-segmentation meant as a fusion proposal, not as a decomposition.
template<template<typename> class VectorType>
VectorType<int> threshold_dynamics_labeling(const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G,
                                            const int seed, const int rounds, const float power,
                                            const int steps = 20, const int field_iters = 20)
{
    const int n = base_G.num_nodes();
    const size_t mb = base_G.num_directed_edges(), ml = lifted_G.num_directed_edges(), m = mb + ml;
    VectorType<float> f = smooth_node_field<VectorType>(base_G, seed, field_iters);
    VectorType<int> t(m), h(m);
    VectorType<float> w(m);
    thrust::copy(base_G.get_tails().begin(), base_G.get_tails().end(), t.begin());
    thrust::copy(base_G.get_heads().begin(), base_G.get_heads().end(), h.begin());
    thrust::copy(base_G.get_costs().begin(), base_G.get_costs().end(), w.begin());
    if (ml > 0)
    {
        thrust::copy(lifted_G.get_tails().begin(), lifted_G.get_tails().end(), t.begin() + mb);
        thrust::copy(lifted_G.get_heads().begin(), lifted_G.get_heads().end(), h.begin() + mb);
        thrust::copy(lifted_G.get_costs().begin(), lifted_G.get_costs().end(), w.begin() + mb);
    }
    const float cmax = thrust::reduce(w.begin(), w.end(), 0.0f, thrust::maximum<float>());
    if (power > 0.0f && cmax > 0.0f)
        thrust::transform(w.begin(), w.end(), w.begin(), [=] SOLVER_HOST_DEVICE (const float c) {
            return c > 0.0f ? cmax * std::pow(c / cmax, 1.0f + power) : c; });
    thrust::sort_by_key(t.begin(), t.end(), thrust::make_zip_iterator(thrust::make_tuple(h.begin(), w.begin())));
    VectorType<int> keys(n);
    VectorType<float> part(n), den(n, 0.0f), sums(n), vals(m);
    thrust::transform(w.begin(), w.end(), vals.begin(), [] SOLVER_HOST_DEVICE (const float c) { return c < 0.0f ? -c : c; });
    {
        const int nk = std::distance(keys.begin(), thrust::reduce_by_key(t.begin(), t.end(), vals.begin(), keys.begin(), part.begin()).first);
        thrust::scatter(part.begin(), part.begin() + nk, keys.begin(), den.begin());
    }
    const float* d_ptr = thrust::raw_pointer_cast(den.data());
    const int* h_ptr = thrust::raw_pointer_cast(h.data());
    const float* w_ptr = thrust::raw_pointer_cast(w.data());
    auto threshold = [&]() {
        thrust::transform(f.begin(), f.end(), f.begin(), [] SOLVER_HOST_DEVICE (const float v) { return v >= 0.0f ? 1.0f : -1.0f; });
    };
    threshold();
    for (int r = 0; r < rounds; ++r)
    {
        for (int it = 0; it < steps; ++it)
        {
            const float* f_ptr = thrust::raw_pointer_cast(f.data());
            thrust::transform(thrust::make_counting_iterator<size_t>(0), thrust::make_counting_iterator<size_t>(m), vals.begin(),
                [=] SOLVER_HOST_DEVICE (const size_t e) { return w_ptr[e] * f_ptr[h_ptr[e]]; });
            thrust::fill(sums.begin(), sums.end(), 0.0f);
            const int nk = std::distance(keys.begin(), thrust::reduce_by_key(t.begin(), t.end(), vals.begin(), keys.begin(), part.begin()).first);
            thrust::scatter(part.begin(), part.begin() + nk, keys.begin(), sums.begin());
            const float* s_ptr = thrust::raw_pointer_cast(sums.data());
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), f.begin(),
                [=] SOLVER_HOST_DEVICE (const int v) { return d_ptr[v] > 0.0f ? 0.5f * (f_ptr[v] + s_ptr[v] / d_ptr[v]) : f_ptr[v]; });
        }
        threshold();
    }
    // components of the base edges whose endpoints have the same sign
    const float* f_ptr = thrust::raw_pointer_cast(f.data());
    const int* bt = base_G.get_tails_ptr();
    const int* bh = base_G.get_heads_ptr();
    VectorType<int> same(mb);
    thrust::transform(thrust::make_counting_iterator<size_t>(0), thrust::make_counting_iterator<size_t>(mb), same.begin(),
        [=] SOLVER_HOST_DEVICE (const size_t e) { return f_ptr[bt[e]] == f_ptr[bh[e]] ? 1 : 0; });
    const int na = thrust::count(same.begin(), same.end(), 1);
    VectorType<int> at(na), ah(na);
    thrust::copy_if(base_G.get_tails().begin(), base_G.get_tails().end(), same.begin(), at.begin(),
                    [] SOLVER_HOST_DEVICE (const int a) { return a == 1; });
    thrust::copy_if(base_G.get_heads().begin(), base_G.get_heads().end(), same.begin(), ah.begin(),
                    [] SOLVER_HOST_DEVICE (const int a) { return a == 1; });
    VectorType<int> cc = connected_components::compute_cc<VectorType>(n, at, ah);
    return compress_label_sequence<VectorType>(cc, n - 1);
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
        opts.num_outer_itr_dual, 1e-4, opts.verbose, opts.max_raw_triangles, opts.ring_radius, opts.pdhg_omega,
        opts.pdhg_restart_period, opts.only_compute_lb ? 0 : opts.pdhg_decode,
        opts.pdhg_primal_cycles, nullptr, rama_solver_detail::band_options(opts));
    std::tie(base_G, lifted_G) = extract_costs_from_union(union_G, base_G);
    // reparametrized costs of the initial dual: the guide of the original-cost proposal of fusion
    Graph<VectorType> guide_base, guide_lifted;
    if (opts.fusion && opts.fusion_orig)
    {
        guide_base = base_G;
        guide_lifted = lifted_G;
    }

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
        VectorType<int> merge_mapping = rama_solver_detail::contraction_loop<VectorType>(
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
                  opts.verbose, &rounds);
        const int num_merges = merge_clusters(ls_labels);
        node_mapping = std::move(ls_labels);
        if (opts.verbose)
            std::cout << "local search cycle " << cycle << ": " << rounds
                      << " move rounds, " << num_merges << " merges\n";
        if (rounds == 0 && num_merges == 0)
            break;
    }

    // Fusion: the problem contracted by the groups on which the decompositions of PD, of the purely primal
    // contraction and of contracting the rounding costs of an LP solution agree is solved by the same
    // algorithm. Each proposal is a solution of the contracted problem; the best decomposition is kept.
    if (opts.fusion && input_base_G.num_directed_edges() > 0)
    {
        std::vector<VectorType<int>> proposals;
        proposals.push_back(node_mapping);
        std::vector<std::vector<int>> no_timeline;
        // the primal-dual algorithm on the original costs: the dual of every level is solved on the contracted
        // original costs and its decoded costs only choose the contraction set (the dual is not accumulated over
        // the levels, which reaches other decompositions)
        if (opts.fusion_orig && opts.num_dual_itr_lb > 0)
        {
            Graph<VectorType> ob = input_base_G, ol = input_lifted_G;
            VectorType<int> lab = rama_solver_detail::contraction_loop<VectorType>(
                ob, ol, opts, true, is_lifted, no_timeline, begin, nullptr, &guide_base, &guide_lifted);
            merge_clusters(lab);
            proposals.push_back(std::move(lab));
        }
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
        if (opts.fusion_lp_rounds > 0)
        {
            Graph<VectorType> xu = create_union_graph(input_base_G, input_lifted_G), rounding_G;
            // the bound of this LP solve (e.g. with band stars, which the single round of PD does not add) is a bound
            // of the problem as well
            final_lb = std::max(final_lb, pdhg_dual_solver<VectorType>(xu, input_base_G, input_lifted_G, use_cut_factors,
                opts.max_cycle_length_lb, opts.fusion_lp_iter, opts.fusion_lp_rounds, 1e-4, opts.verbose,
                opts.max_raw_triangles, opts.ring_radius,
                opts.pdhg_omega, opts.pdhg_restart_period, 0, opts.fusion_primal_cycles,
                &rounding_G, rama_solver_detail::band_options(opts)));
            // the rounding of the LP solution
            if (rounding_G.num_directed_edges() > 0)
            {
                auto [xb, xl] = extract_costs_from_union(rounding_G, input_base_G);
                VectorType<int> lab = rama_solver_detail::contraction_loop<VectorType>(
                    xb, xl, opts, false, is_lifted, no_timeline, begin);
                merge_clusters(lab);
                proposals.push_back(std::move(lab));
            }
        }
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
        // threshold dynamics proposals: over-segmentations whose walls follow the contours and close their gaps.
        // The walls of several proposals are needed to close one contour, so they are fused with the best eight at
        // a time. The fused problem is small (a few thousand groups), but the contraction leaks through the gaps on
        // it as well: it is solved with fusion itself (random and field proposals on the contracted graph, which
        // are cheap there and reach the closures)
        for (int k0 = 0; k0 < opts.fusion_mbo; k0 += 8)
        {
            std::vector<VectorType<int>> walls;
            for (int k = k0; k < std::min(k0 + 8, opts.fusion_mbo); ++k)
                walls.push_back(rama_solver_detail::threshold_dynamics_labeling<VectorType>(
                    input_base_G, input_lifted_G, (12 << 20) + k, opts.fusion_mbo_rounds, opts.fusion_mbo_power));
            walls.push_back(best);
            multicut_solver_options inner = opts;
            inner.fusion = true;
            inner.fusion_orig = false;
            inner.fusion_lp_rounds = 0;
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
