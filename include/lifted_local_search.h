#pragma once

#include "graph.h"
#include "connected_components.h"
#include "rama_utils.h"
#include "time_measure_util.h"

#include <iostream>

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
// a new singleton cluster) on the union of base and lifted edges. Moves with
// positive gain are applied in parallel for nodes that are local maxima of the
// gain among their union-graph neighbours, so the predicted gains of
// simultaneously moving nodes add up exactly. Clusters that lose
// connectivity are split into their base-graph components, and a round is
// only accepted if the exact energy decreases.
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

} // namespace lifted_local_search_detail

// Returns the improved labels and writes the number of accepted rounds to
// num_rounds (if non-null). base_G and lifted_G hold the original costs.
template<template<typename> class VectorType>
VectorType<int> lifted_local_search(const Graph<VectorType>& base_G,
                                    const Graph<VectorType>& lifted_G,
                                    const VectorType<int>& init_labels,
                                    const int max_rounds,
                                    const bool verbose,
                                    int* num_rounds = nullptr)
{
    MEASURE_CUMULATIVE_FUNCTION_EXECUTION_TIME;
    using namespace lifted_local_search_detail;

    // A contracted graph may report fewer nodes than there are labels
    // (trailing isolated nodes), so size everything by the labels.
    const int N = (int)init_labels.size();
    const int Eb = (int)base_G.num_directed_edges();
    const int El = (int)lifted_G.num_directed_edges();
    const int E = Eb + El;

    // Union edge list (both directions); is_base marks base edges.
    VectorType<int> ut(E), uh(E), is_base(E, 0);
    VectorType<float> uc(E);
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

    VectorType<int> labels = connected_relabel<VectorType>(
        N, base_G.get_tails(), base_G.get_heads(), init_labels);
    double energy = clustering_energy<VectorType>(ut, uh, uc, labels);
    const double start_energy = energy;

    VectorType<long long> keys(E);
    VectorType<float> vals(E);
    VectorType<int> flags(E);
    VectorType<long long> red_keys(E);
    VectorType<float> red_vals(E);
    VectorType<int> red_flags(E);

    VectorType<int> entry_node(E), cand_label(E), red_node(E), red_best_label(E);
    VectorType<float> cand_val(E), red_best_val(E);

    VectorType<float> own_sum(N), best_sum(N), gain(N);
    VectorType<int> best_label(N), blocked(N);

    int accepted = 0;
    for (int round = 0; round < max_rounds; ++round)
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

        const float eps = 1e-6f;
        const int num_cand = thrust::count_if(gain.begin(), gain.end(),
            [eps] LLS_HOST_DEVICE (float x) { return x > eps; });
        if (num_cand == 0)
            break;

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
        VectorType<int> new_labels(labels);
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
        // Singleton targets use labels >= N; connected_relabel only compares
        // labels for equality and returns consecutive ones.
        new_labels = connected_relabel<VectorType>(
            N, base_G.get_tails(), base_G.get_heads(), new_labels);

        const double new_energy = clustering_energy<VectorType>(ut, uh, uc, new_labels);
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
    const thrust::host_vector<int>&, const int, const bool, int*);

extern template
thrust::device_vector<int> lifted_local_search<thrust::device_vector>(
    const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    const thrust::device_vector<int>&, const int, const bool, int*);
