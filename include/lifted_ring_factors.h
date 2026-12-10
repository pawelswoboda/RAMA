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

// Ring factors on the union graph G with reparametrized costs: for every attractive edge (u,v)
// and rho < d(u,v), each node a of the ring {a : d(u,a) = rho} is charged with the more
// repulsive of the pairs (u,a), (a,v). A factor (one lifted entry, the edge) is returned if all
// charged pairs are repulsive (cost < -tol) and it was not added before (keys (u, v, rho) in
// added, sorted, updated on return; nodes must be < 2^28). Edge indices refer to G (pass G as
// both graphs to pdhg_lp::add_factor_rows).
template<template<typename> class VectorType>
LiftedCutFactors<VectorType> find_ring_cut_factors(const Graph<VectorType>& G,
                                                        const HopPairs<VectorType>& hop,
                                                        const int max_radius,
                                                        VectorType<long long>& added,
                                                        const float tol, const bool verbose)
{
    using namespace ring_detail;
    const long long R1 = max_radius + 1;
    const int m = G.num_directed_edges();
    const int* t_ptr = G.get_tails_ptr();
    const int* h_ptr = G.get_heads_ptr();
    const float* cost_ptr = G.get_costs_ptr();

    VectorType<long long> gkeys(m);
    VectorType<int> gidx(m);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
        gkeys.begin(), [t_ptr, h_ptr] RING_HOST_DEVICE (int e) { return pair_key(t_ptr[e], h_ptr[e]); });
    thrust::sequence(gidx.begin(), gidx.end());
    thrust::sort_by_key(gkeys.begin(), gkeys.end(), gidx.begin());
    const long long* gk_ptr = thrust::raw_pointer_cast(gkeys.data());
    const int* gi_ptr = thrust::raw_pointer_cast(gidx.data());

    // Rings: hop pairs sorted by (u, rho).
    const int P = hop.keys.size();
    const long long* hk_ptr = thrust::raw_pointer_cast(hop.keys.data());
    const int* hd_ptr = thrust::raw_pointer_cast(hop.dist.data());
    VectorType<long long> ring_key(P);
    VectorType<int> ring_node(P);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(P),
        thrust::make_zip_iterator(thrust::make_tuple(ring_key.begin(), ring_node.begin())),
        [hk_ptr, hd_ptr, R1] RING_HOST_DEVICE (int i) {
            return thrust::make_tuple((hk_ptr[i] >> 32) * R1 + hd_ptr[i], (int)(hk_ptr[i] & 0xffffffffLL));
        });
    thrust::sort_by_key(ring_key.begin(), ring_key.end(), ring_node.begin());
    const long long* rk_ptr = thrust::raw_pointer_cast(ring_key.data());
    const int* rn_ptr = thrust::raw_pointer_cast(ring_node.data());

    // Candidates (edge, rho): attractive edges, 1 <= rho < d(u,v).
    VectorType<int> cnt(m + 1, 0);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), cnt.begin(),
        [=] RING_HOST_DEVICE (int e) {
            if (cost_ptr[e] <= tol) return 0;
            const int pos = find_key(hk_ptr, P, pair_key(t_ptr[e], h_ptr[e]));
            return (pos >= 0 ? hd_ptr[pos] : (int)R1) - 1;
        });
    thrust::exclusive_scan(cnt.begin(), cnt.end(), cnt.begin());
    const int C = cnt[m];
    VectorType<int> cand_edge(C), cand_rho(C);
    {
        const int* c = thrust::raw_pointer_cast(cnt.data());
        int* ce = thrust::raw_pointer_cast(cand_edge.data());
        int* cr = thrust::raw_pointer_cast(cand_rho.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [c, ce, cr] RING_HOST_DEVICE (int e) {
                for (int k = c[e]; k < c[e + 1]; ++k) { ce[k] = e; cr[k] = k - c[e] + 1; }
            });
    }

    // Ring of a candidate: segment [lo, hi) of the sorted rings, charged pairs cut side.
    // size = ring size if violated and new, else 0.
    const long long* ad_ptr = thrust::raw_pointer_cast(added.data());
    const int na = added.size();
    VectorType<int> size(C + 1, 0);
    VectorType<long long> ckey(C);
    {
        const int* ce = thrust::raw_pointer_cast(cand_edge.data());
        const int* cr = thrust::raw_pointer_cast(cand_rho.data());
        int* sz = thrust::raw_pointer_cast(size.data());
        long long* ck = thrust::raw_pointer_cast(ckey.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(C),
            [=] RING_HOST_DEVICE (int k) {
                const int e = ce[k], u = t_ptr[e], v = h_ptr[e];
                const long long key = (((long long)u << 28 | (long long)v) << 8) | cr[k];
                ck[k] = key;
                sz[k] = 0;
                if (find_key(ad_ptr, na, key) >= 0) return;
                const long long rkey = (long long)u * R1 + cr[k];
                int lo = 0, hi = P;
                while (lo < hi) { const int mid = (lo + hi) / 2; if (rk_ptr[mid] < rkey) lo = mid + 1; else hi = mid; }
                float bmax = -1e30f;
                int n = 0;
                for (int i = lo; i < P && rk_ptr[i] == rkey; ++i, ++n) {
                    const int a = rn_ptr[i];
                    const int p1 = find_key(gk_ptr, m, pair_key(u, a));
                    const int p2 = find_key(gk_ptr, m, pair_key(a, v));
                    float best = 1e30f;
                    if (p1 >= 0) best = cost_ptr[gi_ptr[p1]];
                    if (p2 >= 0 && cost_ptr[gi_ptr[p2]] < best) best = cost_ptr[gi_ptr[p2]];
                    bmax = best > bmax ? best : bmax;
                }
                if (n > 0 && bmax < -tol) sz[k] = n;
            });
    }
    thrust::exclusive_scan(size.begin(), size.end(), size.begin());
    const int total = size[C];

    // Selected candidates.
    VectorType<int> sel(C);
    const int* size_ptr = thrust::raw_pointer_cast(size.data());
    sel.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(C),
        sel.begin(), [size_ptr] RING_HOST_DEVICE (int k) { return size_ptr[k + 1] > size_ptr[k]; }), sel.end());
    const int nf = sel.size();

    LiftedCutFactors<VectorType> factors;
    factors.num_factors = nf;
    if (verbose)
        std::cout << "ring factors: " << C << " candidates, " << nf << " new violated\n";
    if (nf == 0)
        return factors;

    factors.base_offsets.resize(nf + 1);
    factors.base_edge_idx.resize(total);
    factors.lifted_offsets.resize(nf + 1);
    factors.lifted_edge_idx.resize(nf);
    thrust::sequence(factors.lifted_offsets.begin(), factors.lifted_offsets.end());
    {
        const int* sl = thrust::raw_pointer_cast(sel.data());
        const int* sz = thrust::raw_pointer_cast(size.data());
        const int* ce = thrust::raw_pointer_cast(cand_edge.data());
        const int* cr = thrust::raw_pointer_cast(cand_rho.data());
        int* bo = thrust::raw_pointer_cast(factors.base_offsets.data());
        int* bi = thrust::raw_pointer_cast(factors.base_edge_idx.data());
        int* li = thrust::raw_pointer_cast(factors.lifted_edge_idx.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [=] RING_HOST_DEVICE (int f) {
                const int k = sl[f], e = ce[k], u = t_ptr[e], v = h_ptr[e];
                bo[f] = sz[k];
                if (f == nf - 1) bo[nf] = sz[k + 1];
                li[f] = e;
                const long long rkey = (long long)u * R1 + cr[k];
                int lo = 0, hi = P;
                while (lo < hi) { const int mid = (lo + hi) / 2; if (rk_ptr[mid] < rkey) lo = mid + 1; else hi = mid; }
                int out = sz[k];
                for (int i = lo; i < P && rk_ptr[i] == rkey; ++i) {
                    const int a = rn_ptr[i];
                    const int p1 = find_key(gk_ptr, m, pair_key(u, a));
                    const int p2 = find_key(gk_ptr, m, pair_key(a, v));
                    const int e1 = p1 >= 0 ? gi_ptr[p1] : -1, e2 = p2 >= 0 ? gi_ptr[p2] : -1;
                    bi[out++] = (e2 >= 0 && (e1 < 0 || cost_ptr[e2] < cost_ptr[e1])) ? e2 : e1;
                }
            });
    }
    VectorType<long long> new_keys(nf);
    thrust::gather(sel.begin(), sel.end(), ckey.begin(), new_keys.begin());
    thrust::sort(new_keys.begin(), new_keys.end());
    VectorType<long long> merged(added.size() + nf);
    thrust::merge(added.begin(), added.end(), new_keys.begin(), new_keys.end(), merged.begin());
    added = std::move(merged);
    return factors;
}

// Explicit instantiation declarations.
extern template HopPairs<thrust::host_vector>
compute_hop_pairs<thrust::host_vector>(const Graph<thrust::host_vector>&, const int);
extern template HopPairs<thrust::device_vector>
compute_hop_pairs<thrust::device_vector>(const Graph<thrust::device_vector>&, const int);

extern template LiftedCutFactors<thrust::host_vector>
find_ring_cut_factors<thrust::host_vector>(const Graph<thrust::host_vector>&,
    const HopPairs<thrust::host_vector>&, const int, thrust::host_vector<long long>&, const float, const bool);
extern template LiftedCutFactors<thrust::device_vector>
find_ring_cut_factors<thrust::device_vector>(const Graph<thrust::device_vector>&,
    const HopPairs<thrust::device_vector>&, const int, thrust::device_vector<long long>&, const float, const bool);
