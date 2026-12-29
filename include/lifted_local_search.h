#pragma once

#include "graph.h"
#include "connected_components.h"
#include "rama_utils.h"
#include "time_measure_util.h"

#include <cmath>
#include <iostream>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

#ifdef __CUDACC__
#define LLS_HOST_DEVICE __host__ __device__
#else
#define LLS_HOST_DEVICE
#endif

// Parallel node-move local search for the (lifted) multicut problem.
//
// Starting from a clustering whose clusters are connected in the base graph,
// every node computes the best move to the cluster of a base neighbour (or to
// a new singleton cluster) on the union of base and lifted edges. Each node
// does so on its own adjacency in the two graphs; only if node degrees are
// too high for that, the sums per node and cluster are computed by sorting
// the union edge list. Moves with positive gain are applied in parallel for
// nodes that are local maxima of the gain among their union-graph neighbours,
// so the predicted gains of simultaneously moving nodes add up exactly.
// Clusters that lose connectivity are split into their base-graph components,
// and a round is only accepted if the exact energy decreases.
//
// Energy = sum of costs of edges (base and lifted) whose endpoints are in
// different clusters.
namespace lifted_local_search_detail {

template<template<typename> class VectorType>
double clustering_energy(const VectorType<int>& tails, const VectorType<int>& heads,
                         const VectorType<float>& costs, const VectorType<int>& labels)
{
    const int* t = thrust::raw_pointer_cast(tails.data());
    const int* h = thrust::raw_pointer_cast(heads.data());
    const float* c = thrust::raw_pointer_cast(costs.data());
    const int* l = thrust::raw_pointer_cast(labels.data());
    // Edges are stored in both directions, hence the factor 0.5.
    return 0.5 * thrust::transform_reduce(
        thrust::make_counting_iterator(0), thrust::make_counting_iterator((int)costs.size()),
        [t, h, c, l] LLS_HOST_DEVICE (int e) -> double {
            return l[t[e]] != l[h[e]] ? (double)c[e] : 0.0;
        }, 0.0, thrust::plus<double>());
}

// Split every cluster into its connected components w.r.t. base edges and
// return consecutive labels. If groups is non-null, nodes must also share
// their group to stay together (used to intersect two partitions).
template<template<typename> class VectorType>
VectorType<int> connected_relabel(const int num_nodes,
                                  const VectorType<int>& base_tails,
                                  const VectorType<int>& base_heads,
                                  const VectorType<int>& labels,
                                  const VectorType<int>* groups = nullptr)
{
    const int m = (int)base_tails.size();
    const int* t = thrust::raw_pointer_cast(base_tails.data());
    const int* h = thrust::raw_pointer_cast(base_heads.data());
    const int* l = thrust::raw_pointer_cast(labels.data());
    const int* g = groups ? thrust::raw_pointer_cast(groups->data()) : l;
    auto same = [t, h, l, g] LLS_HOST_DEVICE (int e) {
        return l[t[e]] == l[h[e]] && g[t[e]] == g[h[e]];
    };
    const int n_same = thrust::count_if(thrust::make_counting_iterator(0),
                                        thrust::make_counting_iterator(m), same);
    VectorType<int> idx(n_same);
    thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
                    idx.begin(), same);
    VectorType<int> st(n_same), sh(n_same);
    thrust::gather(idx.begin(), idx.end(), base_tails.begin(), st.begin());
    thrust::gather(idx.begin(), idx.end(), base_heads.begin(), sh.begin());
    VectorType<int> cc = connected_components::compute_cc<VectorType>(num_nodes, st, sh);
    return compress_label_sequence<VectorType>(cc, num_nodes - 1);
}

// Energy over the base and the lifted edge list, summed in the order of the
// concatenated list (as clustering_energy on the union edge list).
template<template<typename> class VectorType>
double clustering_energy(const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G,
                         const VectorType<int>& labels)
{
    const int Eb = (int)base_G.num_directed_edges();
    const int El = (int)lifted_G.num_directed_edges();
    const int* bt = base_G.get_tails_ptr();
    const int* bh = base_G.get_heads_ptr();
    const float* bc = base_G.get_costs_ptr();
    const int* lt = lifted_G.get_tails_ptr();
    const int* lh = lifted_G.get_heads_ptr();
    const float* lc = lifted_G.get_costs_ptr();
    const int* l = thrust::raw_pointer_cast(labels.data());
    return 0.5 * thrust::transform_reduce(
        thrust::make_counting_iterator(0), thrust::make_counting_iterator(Eb + El),
        [bt, bh, bc, lt, lh, lc, l, Eb] LLS_HOST_DEVICE (int e) -> double {
            if (e < Eb)
                return l[bt[e]] != l[bh[e]] ? (double)bc[e] : 0.0;
            const int k = e - Eb;
            return l[lt[k]] != l[lh[k]] ? (double)lc[k] : 0.0;
        }, 0.0, thrust::plus<double>());
}

// offsets[v] = number of directed edges with tail < v, for v = 0..n (the
// graphs are sorted by tail). Graph::compute_node_offsets stops at the
// graph's own node count, which can be smaller than the number of labels.
template<template<typename> class VectorType>
VectorType<int> adjacency_offsets(const Graph<VectorType>& G, const int n)
{
    VectorType<int> offsets(n + 1);
    thrust::lower_bound(G.get_tails().begin(), G.get_tails().end(),
                        thrust::make_counting_iterator(0), thrust::make_counting_iterator(n + 1),
                        offsets.begin());
    return offsets;
}

// Best move of one node, computed on its own adjacency: the sum of costs to
// the own cluster and, for every distinct cluster among the base neighbours,
// the sum over all base and lifted edges into that cluster. The best cluster
// is the one with the largest sum, ties go to the smallest label (the sort
// path does the same: its entries are sorted by label and the earlier one
// wins on equality). The sums are accumulated in double.
// There is no buffer of clusters seen so far, which a node of high degree
// could overflow: a base neighbour stands for its cluster iff no earlier
// base neighbour has the same label. This costs O(base degree * degree) per
// node; the caller falls back to the sort path where that is too much.
struct node_move_func {
    const int* base_offsets;
    const int* base_heads;
    const float* base_costs;
    const int* lifted_offsets;
    const int* lifted_heads;
    const float* lifted_costs;
    const int* labels;
    float* gain;
    int* best_label;
    int num_nodes;

    LLS_HOST_DEVICE
    void operator()(const int v) const
    {
        const int own_label = labels[v];
        const int b0 = base_offsets[v], b1 = base_offsets[v + 1];
        const int l0 = lifted_offsets[v], l1 = lifted_offsets[v + 1];

        double own = 0;
        for (int i = b0; i < b1; ++i)
            if (labels[base_heads[i]] == own_label) own += base_costs[i];
        for (int i = l0; i < l1; ++i)
            if (labels[lifted_heads[i]] == own_label) own += lifted_costs[i];

        double best = 0;
        int best_c = -1;
        for (int i = b0; i < b1; ++i)
        {
            const int c = labels[base_heads[i]];
            if (c == own_label) continue;
            bool first = true;
            for (int j = b0; j < i && first; ++j)
                first = labels[base_heads[j]] != c;
            if (!first) continue;
            double sum = base_costs[i];
            for (int j = i + 1; j < b1; ++j)
                if (labels[base_heads[j]] == c) sum += base_costs[j];
            for (int j = l0; j < l1; ++j)
                if (labels[lifted_heads[j]] == c) sum += lifted_costs[j];
            if (best_c < 0 || sum > best || (sum == best && c < best_c))
            {
                best = sum;
                best_c = c;
            }
        }

        // Moving v from A to C changes the energy by S_A - S_C; moving to a
        // new singleton changes it by S_A.
        const double gain_cluster = (best_c >= 0) ? best - own : (double)-1e30f;
        const double gain_single = -own;
        if (gain_single > gain_cluster && gain_single > 0)
        {
            gain[v] = (float)gain_single;
            best_label[v] = num_nodes + v; // singleton
        }
        else
        {
            gain[v] = (float)gain_cluster;
            best_label[v] = best_c;
        }
    }
};

// Whether the node-wise kernel is affordable: its worst case per node is
// base degree * degree operations in one thread (as many distinct clusters as
// base neighbours). Bound that per node and, summed over the nodes, relative
// to the number of edges the sort path would sort.
template<template<typename> class VectorType>
bool node_kernel_affordable(const VectorType<int>& base_offsets,
                            const VectorType<int>& lifted_offsets, const int n, const int E)
{
    const int* bo = thrust::raw_pointer_cast(base_offsets.data());
    const int* lo = thrust::raw_pointer_cast(lifted_offsets.data());
    auto work = [bo, lo] LLS_HOST_DEVICE (int v) -> long long {
        const long long db = bo[v + 1] - bo[v];
        const long long dl = lo[v + 1] - lo[v];
        return db * (db + dl);
    };
    const long long max_work = thrust::transform_reduce(
        thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
        work, (long long)0, thrust::maximum<long long>());
    const long long total_work = thrust::transform_reduce(
        thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
        work, (long long)0, thrust::plus<long long>());
    const long long max_work_per_node = 1LL << 18;
    const long long max_work_per_edge = 256;
    return max_work <= max_work_per_node && total_work <= max_work_per_edge * (long long)E;
}

} // namespace lifted_local_search_detail

// Returns the improved labels and writes the number of accepted rounds to
// num_rounds (if non-null). base_G and lifted_G hold the original costs.
// input_connected: the caller guarantees that the clusters of init_labels are
// connected in the base graph and that the labels are smaller than the number
// of nodes (true for the result of contractions along base edges).
template<template<typename> class VectorType>
VectorType<int> lifted_local_search(const Graph<VectorType>& base_G,
                                    const Graph<VectorType>& lifted_G,
                                    const VectorType<int>& init_labels,
                                    const int max_rounds,
                                    const bool verbose,
                                    int* num_rounds = nullptr,
                                    const bool input_connected = false)
{
    MEASURE_CUMULATIVE_FUNCTION_EXECUTION_TIME;
    using namespace lifted_local_search_detail;

    // A contracted graph may report fewer nodes than there are labels
    // (trailing isolated nodes), so size everything by the labels.
    const int N = (int)init_labels.size();
    const int Eb = (int)base_G.num_directed_edges();
    const int El = (int)lifted_G.num_directed_edges();
    const int E = Eb + El;

    // Node-wise kernel: every node computes its best move on its own
    // adjacency in the two graphs. This needs no union edge list, no sort and
    // none of the edge-sized work arrays below (only node-sized arrays).
    VectorType<int> base_offsets = adjacency_offsets<VectorType>(base_G, N);
    VectorType<int> lifted_offsets = adjacency_offsets<VectorType>(lifted_G, N);
    const bool node_kernel = node_kernel_affordable<VectorType>(base_offsets, lifted_offsets, N, E);
    if (!node_kernel)
    {
        if (verbose)
            std::cout << "local search: node degrees too high for the node-wise kernel, using the sort path\n";
        VectorType<int>().swap(base_offsets);
        VectorType<int>().swap(lifted_offsets);
    }
    // The edge-sized arrays are only used by the sort path.
    const int Eu = node_kernel ? 0 : E;

    // Union edge list (both directions); is_base marks base edges.
    VectorType<int> ut(Eu), uh(Eu), is_base(Eu, 0);
    VectorType<float> uc(Eu);
    if (!node_kernel)
    {
        thrust::copy(base_G.get_tails().begin(), base_G.get_tails().end(), ut.begin());
        thrust::copy(base_G.get_heads().begin(), base_G.get_heads().end(), uh.begin());
        thrust::copy(base_G.get_costs().begin(), base_G.get_costs().end(), uc.begin());
        thrust::fill(is_base.begin(), is_base.begin() + Eb, 1);
        if (El > 0)
        {
            thrust::copy(lifted_G.get_tails().begin(), lifted_G.get_tails().end(), ut.begin() + Eb);
            thrust::copy(lifted_G.get_heads().begin(), lifted_G.get_heads().end(), uh.begin() + Eb);
            thrust::copy(lifted_G.get_costs().begin(), lifted_G.get_costs().end(), uc.begin() + Eb);
        }
    }
    auto current_energy = [&](const VectorType<int>& l) {
        return node_kernel ? clustering_energy<VectorType>(base_G, lifted_G, l)
                           : clustering_energy<VectorType>(ut, uh, uc, l);
    };

    // Clusters that are connected by construction need no split into
    // components (the labels are not renumbered then).
    VectorType<int> labels = input_connected
        ? init_labels
        : connected_relabel<VectorType>(N, base_G.get_tails(), base_G.get_heads(), init_labels);
    double energy = current_energy(labels);
    const double start_energy = energy;

    VectorType<long long> keys(Eu);
    VectorType<float> vals(Eu);
    VectorType<int> flags(Eu);
    VectorType<long long> red_keys(Eu);
    VectorType<float> red_vals(Eu);
    VectorType<int> red_flags(Eu);

    VectorType<int> entry_node(Eu), cand_label(Eu), red_node(Eu), red_best_label(Eu);
    VectorType<float> cand_val(Eu), red_best_val(Eu);

    const int Nu = node_kernel ? 0 : N;
    VectorType<float> own_sum(Nu), best_sum(Nu), gain(N);
    VectorType<int> best_label(N), blocked(Nu);

    int accepted = 0;
    for (int round = 0; round < max_rounds; ++round)
    {
        if (node_kernel)
        {
            // 1.-3. Best move and its gain per node, on the node's adjacency.
            const int* bo = thrust::raw_pointer_cast(base_offsets.data());
            const int* lo = thrust::raw_pointer_cast(lifted_offsets.data());
            const int* l = thrust::raw_pointer_cast(labels.data());
            float* g = thrust::raw_pointer_cast(gain.data());
            int* bl = thrust::raw_pointer_cast(best_label.data());
            thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(N),
                node_move_func{bo, base_G.get_heads_ptr(), base_G.get_costs_ptr(),
                               lo, lifted_G.get_heads_ptr(), lifted_G.get_costs_ptr(), l, g, bl, N});
        }
        else
        {
            // 1. Sum of costs from every node v to every adjacent cluster C.
            {
                const int* t = thrust::raw_pointer_cast(ut.data());
                const int* h = thrust::raw_pointer_cast(uh.data());
                const int* l = thrust::raw_pointer_cast(labels.data());
                long long* k = thrust::raw_pointer_cast(keys.data());
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(E),
                    [t, h, l, k] LLS_HOST_DEVICE (int e) {
                        k[e] = ((long long)t[e] << 32) | (long long)(unsigned int)l[h[e]];
                    });
            }
            thrust::copy(uc.begin(), uc.end(), vals.begin());
            thrust::copy(is_base.begin(), is_base.end(), flags.begin());
            thrust::sort_by_key(keys.begin(), keys.end(),
                thrust::make_zip_iterator(thrust::make_tuple(vals.begin(), flags.begin())));
            auto red_end = thrust::reduce_by_key(keys.begin(), keys.end(),
                thrust::make_zip_iterator(thrust::make_tuple(vals.begin(), flags.begin())),
                red_keys.begin(),
                thrust::make_zip_iterator(thrust::make_tuple(red_vals.begin(), red_flags.begin())),
                thrust::equal_to<long long>(),
                [] LLS_HOST_DEVICE (const thrust::tuple<float,int>& a, const thrust::tuple<float,int>& b) {
                    return thrust::make_tuple(thrust::get<0>(a) + thrust::get<0>(b),
                                              thrust::get<1>(a) | thrust::get<1>(b));
                });
            const int R = (int)(red_end.first - red_keys.begin());

            // 2. Per node: sum to its own cluster (at most one entry per node) and
            //    the best foreign cluster reachable through a base edge (max over
            //    the node's entries via reduce_by_key).
            thrust::fill(own_sum.begin(), own_sum.end(), 0.0f);
            thrust::fill(best_sum.begin(), best_sum.end(), -1e30f);
            thrust::fill(best_label.begin(), best_label.end(), -1);
            {
                const long long* rk = thrust::raw_pointer_cast(red_keys.data());
                const float* rv = thrust::raw_pointer_cast(red_vals.data());
                const int* rf = thrust::raw_pointer_cast(red_flags.data());
                const int* l = thrust::raw_pointer_cast(labels.data());
                float* own = thrust::raw_pointer_cast(own_sum.data());
                int* node = thrust::raw_pointer_cast(entry_node.data());
                float* cv = thrust::raw_pointer_cast(cand_val.data());
                int* cl = thrust::raw_pointer_cast(cand_label.data());
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(R),
                    [rk, rv, rf, l, own, node, cv, cl] LLS_HOST_DEVICE (int r) {
                        const int v = (int)(rk[r] >> 32);
                        const int c = (int)(rk[r] & 0xFFFFFFFF);
                        node[r] = v;
                        const bool foreign = c != l[v] && rf[r];
                        cv[r] = foreign ? rv[r] : -1e30f;
                        cl[r] = foreign ? c : -1;
                        if (c == l[v]) own[v] = rv[r];
                    });
            }
            {
                auto best_end = thrust::reduce_by_key(entry_node.begin(), entry_node.begin() + R,
                    thrust::make_zip_iterator(thrust::make_tuple(cand_val.begin(), cand_label.begin())),
                    red_node.begin(),
                    thrust::make_zip_iterator(thrust::make_tuple(red_best_val.begin(), red_best_label.begin())),
                    thrust::equal_to<int>(),
                    [] LLS_HOST_DEVICE (const thrust::tuple<float,int>& a, const thrust::tuple<float,int>& b) {
                        return thrust::get<0>(a) >= thrust::get<0>(b) ? a : b;
                    });
                const int num_nodes_with_entries = (int)(best_end.first - red_node.begin());
                thrust::scatter(red_best_val.begin(), red_best_val.begin() + num_nodes_with_entries,
                                red_node.begin(), best_sum.begin());
                thrust::scatter(red_best_label.begin(), red_best_label.begin() + num_nodes_with_entries,
                                red_node.begin(), best_label.begin());
            }

            // 3. Gain of best move. Moving v from A to C changes the energy by
            //    S_A - S_C; moving to a new singleton changes it by S_A.
            {
                const float* own = thrust::raw_pointer_cast(own_sum.data());
                const float* bs = thrust::raw_pointer_cast(best_sum.data());
                int* bl = thrust::raw_pointer_cast(best_label.data());
                float* g = thrust::raw_pointer_cast(gain.data());
                const int n = N;
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(N),
                    [own, bs, bl, g, n] LLS_HOST_DEVICE (int v) {
                        float gc = (bl[v] >= 0) ? bs[v] - own[v] : -1e30f;
                        float gs = -own[v];
                        if (gs > gc && gs > 0.0f) { g[v] = gs; bl[v] = n + v; } // singleton
                        else g[v] = gc;
                    });
            }
        }

        const float eps = 1e-6f;
        const int num_cand = thrust::count_if(gain.begin(), gain.end(),
            [eps] LLS_HOST_DEVICE (float x) { return x > eps; });
        if (num_cand == 0)
            break;

        VectorType<int> new_labels(labels);
        if (node_kernel)
        {
            // 4.-5. A candidate moves iff no union-graph neighbour is a
            //       candidate with a larger gain (ties: smaller node index).
            const int* bo = thrust::raw_pointer_cast(base_offsets.data());
            const int* lo = thrust::raw_pointer_cast(lifted_offsets.data());
            const int* bh = base_G.get_heads_ptr();
            const int* lh = lifted_G.get_heads_ptr();
            const float* g = thrust::raw_pointer_cast(gain.data());
            const int* tgt = thrust::raw_pointer_cast(best_label.data());
            int* nl = thrust::raw_pointer_cast(new_labels.data());
            thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(N),
                [bo, lo, bh, lh, g, tgt, nl, eps] LLS_HOST_DEVICE (int v) {
                    if (!(g[v] > eps)) return;
                    for (int i = bo[v]; i < bo[v + 1]; ++i)
                    {
                        const int u = bh[i];
                        if (g[u] > eps && (g[u] > g[v] || (g[u] == g[v] && u < v))) return;
                    }
                    for (int i = lo[v]; i < lo[v + 1]; ++i)
                    {
                        const int u = lh[i];
                        if (g[u] > eps && (g[u] > g[v] || (g[u] == g[v] && u < v))) return;
                    }
                    nl[v] = tgt[v];
                });
        }
        else
        {
            // 4. Keep only local maxima of the gain among union-graph neighbours.
            thrust::fill(blocked.begin(), blocked.end(), 0);
            {
                const int* t = thrust::raw_pointer_cast(ut.data());
                const int* h = thrust::raw_pointer_cast(uh.data());
                const float* g = thrust::raw_pointer_cast(gain.data());
                int* bl = thrust::raw_pointer_cast(blocked.data());
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(E),
                    [t, h, g, bl, eps] LLS_HOST_DEVICE (int e) {
                        const int v = t[e], u = h[e];
                        if (g[v] > eps && g[u] > eps && (g[u] > g[v] || (g[u] == g[v] && u < v)))
                            bl[v] = 1;
                    });
            }

            // 5. Apply moves, split disconnected clusters, accept if energy drops.
            {
                const float* g = thrust::raw_pointer_cast(gain.data());
                const int* blk = thrust::raw_pointer_cast(blocked.data());
                const int* tgt = thrust::raw_pointer_cast(best_label.data());
                int* nl = thrust::raw_pointer_cast(new_labels.data());
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(N),
                    [g, blk, tgt, nl, eps] LLS_HOST_DEVICE (int v) {
                        if (g[v] > eps && !blk[v]) nl[v] = tgt[v];
                    });
            }
        }
        // Singleton targets use labels >= N; connected_relabel only compares
        // labels for equality and returns consecutive ones.
        new_labels = connected_relabel<VectorType>(
            N, base_G.get_tails(), base_G.get_heads(), new_labels);

        const double new_energy = current_energy(new_labels);
        if (verbose)
            std::cout << "local search round " << round << ": " << num_cand << " candidates, "
                      << "energy " << energy << " -> " << new_energy << "\n";
        if (new_energy < energy - 1e-6 * std::abs(energy))
        {
            labels = std::move(new_labels);
            energy = new_energy;
            ++accepted;
        }
        else
            break;
    }

    if (verbose)
        std::cout << "local search: " << accepted << " rounds, energy "
                  << start_energy << " -> " << energy << "\n";
    if (num_rounds) *num_rounds = accepted;
    return labels;
}

extern template
thrust::host_vector<int> lifted_local_search<thrust::host_vector>(
    const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    const thrust::host_vector<int>&, const int, const bool, int*, const bool);

extern template
thrust::device_vector<int> lifted_local_search<thrust::device_vector>(
    const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    const thrust::device_vector<int>&, const int, const bool, int*, const bool);
