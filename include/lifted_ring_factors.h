#pragma once

#include "graph.h"
#include "lifted_cut_constraints.h"

#include <iostream>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/merge.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/unique.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>

#ifdef __CUDACC__
#define RING_HOST_DEVICE __host__ __device__
#else
#define RING_HOST_DEVICE
#endif

// Ring factors: lifted connectivity constraints from BFS layers of the base graph.
//
// If u and v are in the same cluster, a path of uncut base edges inside that cluster joins
// them. For rho < d(u,v), every u-v path in the base graph passes through the BFS layer
// A = {a : d(u,a) = rho}, so some a in A is in the cluster of u and v:
//     1 - x_uv <= sum_{a in A} (1 - x_{p(a)}),  p(a) in {ua, av},
// i.e. "if all pairs p(a), a in A, are cut, then (u,v) is cut". This is a cut factor whose cut
// side holds union graph edges, so it is handled like the lifted cut factors. Compared to cut
// inequalities over base edges, which a cut of k edges satisfies with each edge 1 - 1/k cut,
// charging the separator with pairs to u or v also forces u ~ a ~ v.

// Hop distances in the base graph, 1 <= d(u,a) <= max_radius, keys (u << 32 | a), sorted.
template<template<typename> class VectorType>
struct HopPairs {
    VectorType<long long> keys;
    VectorType<int> dist;
};

namespace ring_detail {

RING_HOST_DEVICE inline long long pair_key(const int u, const int a)
{
    return ((long long)u << 32) | (long long)(unsigned int)a;
}

// Position of key in sorted keys, -1 if absent.
RING_HOST_DEVICE inline int find_key(const long long* keys, const int n, const long long key)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) / 2; if (keys[mid] < key) lo = mid + 1; else hi = mid; }
    return (lo < n && keys[lo] == key) ? lo : -1;
}

} // namespace ring_detail

// Breadth-first search from all nodes at once: frontier pairs (u,a) at distance rho - 1
// are expanded to (u,b) for all base neighbours b of a, pairs seen before are removed.
template<template<typename> class VectorType>
HopPairs<VectorType> compute_hop_pairs(const Graph<VectorType>& base_G, const int max_radius)
{
    using namespace ring_detail;
    const int n = base_G.num_nodes();
    const VectorType<int> offsets = base_G.compute_node_offsets();
    const int* off = thrust::raw_pointer_cast(offsets.data());
    const int* heads = base_G.get_heads_ptr();

    VectorType<long long> visited(n);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
        visited.begin(), [] RING_HOST_DEVICE (int u) { return pair_key(u, u); });
    VectorType<int> visited_d(n, 0);
    VectorType<long long> frontier = visited;

    for (int rho = 1; rho <= max_radius && frontier.size() > 0; ++rho)
    {
        const int nf = frontier.size();
        const long long* f_ptr = thrust::raw_pointer_cast(frontier.data());
        VectorType<int> pos(nf + 1, 0);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            pos.begin(), [f_ptr, off] RING_HOST_DEVICE (int i) {
                const int a = (int)(f_ptr[i] & 0xffffffffLL);
                return off[a + 1] - off[a];
            });
        thrust::exclusive_scan(pos.begin(), pos.end(), pos.begin());
        const int total = pos[nf];

        VectorType<long long> cand(total);
        long long* c_ptr = thrust::raw_pointer_cast(cand.data());
        const int* p_ptr = thrust::raw_pointer_cast(pos.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [f_ptr, off, heads, p_ptr, c_ptr] RING_HOST_DEVICE (int i) {
                const int u = (int)(f_ptr[i] >> 32);
                const int a = (int)(f_ptr[i] & 0xffffffffLL);
                for (int k = off[a]; k < off[a + 1]; ++k)
                    c_ptr[p_ptr[i] + k - off[a]] = pair_key(u, heads[k]);
            });
        thrust::sort(cand.begin(), cand.end());
        cand.erase(thrust::unique(cand.begin(), cand.end()), cand.end());

        VectorType<long long> next(cand.size());
        next.erase(thrust::set_difference(cand.begin(), cand.end(), visited.begin(), visited.end(),
                                          next.begin()), next.end());

        VectorType<long long> merged(visited.size() + next.size());
        VectorType<int> merged_d(merged.size());
        thrust::merge_by_key(visited.begin(), visited.end(), next.begin(), next.end(),
                             visited_d.begin(), thrust::make_constant_iterator(rho),
                             merged.begin(), merged_d.begin());
        visited = std::move(merged);
        visited_d = std::move(merged_d);
        frontier = std::move(next);
    }

    HopPairs<VectorType> hop;
    const int num_pairs = thrust::count_if(visited_d.begin(), visited_d.end(),
        [] RING_HOST_DEVICE (int d) { return d > 0; });
    hop.keys.resize(num_pairs);
    hop.dist.resize(num_pairs);
    thrust::copy_if(thrust::make_zip_iterator(thrust::make_tuple(visited.begin(), visited_d.begin())),
                    thrust::make_zip_iterator(thrust::make_tuple(visited.end(), visited_d.end())),
                    visited_d.begin(),
                    thrust::make_zip_iterator(thrust::make_tuple(hop.keys.begin(), hop.dist.begin())),
                    [] RING_HOST_DEVICE (int d) { return d > 0; });
    return hop;
}

extern template HopPairs<thrust::host_vector>
compute_hop_pairs<thrust::host_vector>(const Graph<thrust::host_vector>&, const int);
extern template HopPairs<thrust::device_vector>
compute_hop_pairs<thrust::device_vector>(const Graph<thrust::device_vector>&, const int);
