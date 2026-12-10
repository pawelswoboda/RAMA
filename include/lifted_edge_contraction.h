#pragma once

#include "graph.h"
#include "connected_components.h"
#include "rama_utils.h"

#include <iostream>

#include <thrust/sequence.h>
#include <thrust/fill.h>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>

#ifdef __CUDACC__
#define LEC_HOST_DEVICE __host__ __device__
#else
#define LEC_HOST_DEVICE
#endif

// Lifted triangle contraction. For an attractive lifted edge (u,w) whose
// endpoints have a common base neighbour v, merging {u,v,w} changes the
// energy by -(c_uv + c_vw + c_uw), which can be positive although both base
// edges are repulsive. Merges with positive gain are selected in parallel so
// that each node takes part in at most one merge: a merge is accepted if it
// is the best merge (by gain, ties by lifted edge index) at all three nodes.
// Needs true (not reparametrized) costs and lifted edges parallel to base
// edges absorbed into them. Returns (node_mapping, num_contracted_edges).
template<template<typename> class VectorType>
std::tuple<VectorType<int>, int>
find_lifted_triangle_contraction_mapping(
    const Graph<VectorType>& base_G,
    const Graph<VectorType>& lifted_G,
    bool verbose = false)
{
    const int N = base_G.num_nodes();
    const int L = (int)lifted_G.num_directed_edges();
    VectorType<int> node_mapping(N);
    thrust::sequence(node_mapping.begin(), node_mapping.end());
    if (L == 0 || base_G.num_directed_edges() == 0)
        return {std::move(node_mapping), 0};

    // 1. Best common base neighbour for every forward attractive lifted edge.
    //    Adjacency lists are sorted by head, so a merge walk finds common neighbours.
    const VectorType<int> offsets = base_G.compute_node_offsets();
    VectorType<float> gain(L, 0.0f);
    VectorType<int> mid(L, -1);
    {
        const int* off = thrust::raw_pointer_cast(offsets.data());
        const int* bh = base_G.get_heads_ptr();
        const float* bc = base_G.get_costs_ptr();
        const int* lt = lifted_G.get_tails_ptr();
        const int* lh = lifted_G.get_heads_ptr();
        const float* lc = lifted_G.get_costs_ptr();
        float* g = thrust::raw_pointer_cast(gain.data());
        int* m = thrust::raw_pointer_cast(mid.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L),
            [off, bh, bc, lt, lh, lc, g, m, N] LEC_HOST_DEVICE (int e) {
                const int u = lt[e], w = lh[e];
                if (u >= w || lc[e] <= 0.0f || w >= N) return;
                int a = off[u], b = off[w];
                const int a_end = off[u + 1], b_end = off[w + 1];
                float best = 0.0f;
                int best_v = -1;
                while (a < a_end && b < b_end)
                {
                    if (bh[a] < bh[b]) ++a;
                    else if (bh[a] > bh[b]) ++b;
                    else
                    {
                        const float gv = lc[e] + bc[a] + bc[b];
                        if (gv > best) { best = gv; best_v = bh[a]; }
                        ++a; ++b;
                    }
                }
                g[e] = best;
                m[e] = best_v;
            });
    }

    auto is_candidate = [] LEC_HOST_DEVICE (int v) { return v >= 0; };
    const int K = thrust::count_if(mid.begin(), mid.end(), is_candidate);
    if (K == 0)
        return {std::move(node_mapping), 0};
    VectorType<int> cand(K);
    thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L),
                    mid.begin(), cand.begin(), is_candidate);

    // 2. Best merge per node: max over (gain, -edge index) of the merges it is part of.
    VectorType<int> node_keys(3 * K), node_best(N, -1);
    VectorType<float> entry_gain(3 * K);
    VectorType<int> entry_edge(3 * K);
    {
        const int* c = thrust::raw_pointer_cast(cand.data());
        const int* lt = lifted_G.get_tails_ptr();
        const int* lh = lifted_G.get_heads_ptr();
        const int* m = thrust::raw_pointer_cast(mid.data());
        const float* g = thrust::raw_pointer_cast(gain.data());
        int* nk = thrust::raw_pointer_cast(node_keys.data());
        float* eg = thrust::raw_pointer_cast(entry_gain.data());
        int* ee = thrust::raw_pointer_cast(entry_edge.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(K),
            [c, lt, lh, m, g, nk, eg, ee] LEC_HOST_DEVICE (int k) {
                const int e = c[k];
                const int nodes[3] = {lt[e], m[e], lh[e]};
                for (int i = 0; i < 3; ++i)
                {
                    nk[3 * k + i] = nodes[i];
                    eg[3 * k + i] = g[e];
                    ee[3 * k + i] = e;
                }
            });
    }
    auto entries = thrust::make_zip_iterator(thrust::make_tuple(entry_gain.begin(), entry_edge.begin()));
    thrust::sort_by_key(node_keys.begin(), node_keys.end(), entries);
    VectorType<int> red_nodes(3 * K), red_edges(3 * K);
    VectorType<float> red_gains(3 * K);
    auto red_end = thrust::reduce_by_key(node_keys.begin(), node_keys.end(), entries,
        red_nodes.begin(),
        thrust::make_zip_iterator(thrust::make_tuple(red_gains.begin(), red_edges.begin())),
        thrust::equal_to<int>(),
        [] LEC_HOST_DEVICE (const thrust::tuple<float,int>& a, const thrust::tuple<float,int>& b) {
            const bool a_better = thrust::get<0>(a) > thrust::get<0>(b) ||
                (thrust::get<0>(a) == thrust::get<0>(b) && thrust::get<1>(a) < thrust::get<1>(b));
            return a_better ? a : b;
        });
    const int num_red = (int)(red_end.first - red_nodes.begin());
    thrust::scatter(red_edges.begin(), red_edges.begin() + num_red, red_nodes.begin(), node_best.begin());

    // 3. Accept merges that are the best at all three nodes and map v, w to u.
    VectorType<int> accepted(K, 0);
    {
        const int* c = thrust::raw_pointer_cast(cand.data());
        const int* lt = lifted_G.get_tails_ptr();
        const int* lh = lifted_G.get_heads_ptr();
        const int* m = thrust::raw_pointer_cast(mid.data());
        const int* best = thrust::raw_pointer_cast(node_best.data());
        int* nm = thrust::raw_pointer_cast(node_mapping.data());
        int* acc = thrust::raw_pointer_cast(accepted.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(K),
            [c, lt, lh, m, best, nm, acc] LEC_HOST_DEVICE (int k) {
                const int e = c[k];
                const int u = lt[e], v = m[e], w = lh[e];
                if (best[u] == e && best[v] == e && best[w] == e)
                {
                    nm[v] = u;
                    nm[w] = u;
                    acc[k] = 1;
                }
            });
    }
    const int num_accepted = thrust::reduce(accepted.begin(), accepted.end(), 0);
    if (verbose)
        std::cout << "lifted triangle contraction: " << K << " candidates, "
                  << num_accepted << " merges\n";
    if (num_accepted == 0)
        return {std::move(node_mapping), 0};
    return {compress_label_sequence<VectorType>(node_mapping, N - 1), 2 * num_accepted};
}

// Explicit instantiation declarations.
extern template
std::tuple<thrust::host_vector<int>, int>
find_lifted_triangle_contraction_mapping<thrust::host_vector>(
    const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&, bool);

extern template
std::tuple<thrust::device_vector<int>, int>
find_lifted_triangle_contraction_mapping<thrust::device_vector>(
    const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&, bool);
