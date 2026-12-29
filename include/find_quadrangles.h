#pragma once

#include <cassert>
#include <tuple>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/for_each.h>
#include <thrust/transform.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/extrema.h>
#include "find_triangles.h" // for cc_detail::pack_triangle, cc_detail::compute_write_offsets

namespace qd_detail {

// Write a triangle with sorted vertices (min, mid, max) at the given index;
// as one packed key if keys is given (see cc_detail::pack_triangle).
CC_HOST_DEVICE
inline void write_sorted_triangle(
    const int a, const int b, const int c,
    int* const __restrict__ tri_v1,
    int* const __restrict__ tri_v2,
    int* const __restrict__ tri_v3,
    const long long idx,
    unsigned long long* const __restrict__ keys = nullptr)
{
    const int min_v = thrust::min(a, thrust::min(b, c));
    const int max_v = thrust::max(a, thrust::max(b, c));
    const int mid_v = a + b + c - min_v - max_v;
    if (keys != nullptr)
    {
        keys[idx] = cc_detail::pack_triangle(min_v, mid_v, max_v);
        return;
    }
    tri_v1[idx] = min_v;
    tri_v2[idx] = mid_v;
    tri_v3[idx] = max_v;
}

// Calls f(i, j) for all positions i in row u and j in row o of the CSR graph (rows sorted by column) with
// col_ids[i] == col_ids[j]. Merges the two rows, or, if that takes fewer steps, searches the entries of the shorter
// row in the remaining part of the longer one (rows of very different lengths: a small cluster next to a large one).
template<typename F>
CC_HOST_DEVICE
inline void for_each_common_neighbour(
    const int u, const int o,
    const int* const __restrict__ offsets,
    const int* const __restrict__ col_ids,
    F& f)
{
    int ib = offsets[u], jb = offsets[o];
    const int ie = offsets[u + 1], je = offsets[o + 1];
    const int nu = ie - ib, no = je - jb;
    if (nu == 0 || no == 0)
        return;
    const bool u_short = nu <= no;
    const long long ns = u_short ? nu : no, nl = u_short ? no : nu;
    int log_nl = 1;
    while ((1LL << log_nl) < nl) ++log_nl;
    if (ns * log_nl < ns + nl)
    {
        int lb = u_short ? jb : ib;
        const int le = u_short ? je : ie;
        const int se = u_short ? ie : je;
        for (int q = u_short ? ib : jb; q < se && lb < le; ++q)
        {
            const int key = col_ids[q];
            int lo = lb, hi = le;
            while (lo < hi)
            {
                const int mid = lo + (hi - lo) / 2;
                if (col_ids[mid] < key) lo = mid + 1; else hi = mid;
            }
            lb = lo;
            if (lo < le && col_ids[lo] == key)
            {
                if (u_short) f(q, lo); else f(lo, q);
                lb = lo + 1;
            }
        }
        return;
    }
    while (ib < ie && jb < je)
    {
        const int a = col_ids[ib], b = col_ids[jb];
        if (a == b) { f(ib, jb); ++ib; ++jb; }
        else if (a < b) ++ib;
        else ++jb;
    }
}

struct count_common_op {
    long long n = 0;
    CC_HOST_DEVICE void operator()(const int, const int) { ++n; }
};

// The search runs over the pairs (repulsive edge e, positive neighbour u of one endpoint s of e), numbered
// consecutively over the edges (pair_offsets). s is the endpoint with fewer positive neighbours, o the other one;
// the quadrangles of the pair are the paths s-u-m-o for the common neighbours m of u and o.
struct quadrangle_pair {
    int e, s, o, u;
    bool s_is_tail;
};

CC_HOST_DEVICE
inline quadrangle_pair get_quadrangle_pair(
    const long long p, const int num_rep_edges,
    const long long* const __restrict__ pair_offsets,
    const int* const __restrict__ tails, const int* const __restrict__ heads,
    const int* const __restrict__ offsets, const int* const __restrict__ col_ids)
{
    // last edge whose first pair is <= p (edges without pairs have empty ranges)
    int lo = 0, hi = num_rep_edges;
    while (hi - lo > 1)
    {
        const int mid = lo + (hi - lo) / 2;
        if (pair_offsets[mid] <= p) lo = mid; else hi = mid;
    }
    quadrangle_pair q;
    q.e = lo;
    const int a = tails[lo], b = heads[lo];
    q.s_is_tail = offsets[a + 1] - offsets[a] <= offsets[b + 1] - offsets[b];
    q.s = q.s_is_tail ? a : b;
    q.o = q.s_is_tail ? b : a;
    q.u = col_ids[offsets[q.s] + (int)(p - pair_offsets[lo])];
    return q;
}

// Writes the two triangles of every quadrangle v1-w-m-v2 of a pair, where (v1, v2) = (tail, head) of its repulsive
// edge: (v1, v2, w) and (v2, w, m).
struct fill_pair_op {
    const quadrangle_pair q;
    const int v1, v2;
    const int* const col_ids;
    int* const tri_v1;
    int* const tri_v2;
    int* const tri_v3;
    unsigned long long* const keys;  // if given, the triangles are written here as packed keys
    long long idx;
    CC_HOST_DEVICE void operator()(const int i, const int)
    {
        const int m = col_ids[i];
        // the path s-u-m-o is v1-u-m-v2 if s is the tail and v1-m-u-v2 otherwise
        const int w = q.s_is_tail ? q.u : m;
        const int far = q.s_is_tail ? m : q.u;
        write_sorted_triangle(v1, v2, w, tri_v1, tri_v2, tri_v3, idx, keys);
        write_sorted_triangle(v2, w, far, tri_v1, tri_v2, tri_v3, idx + 1, keys);
        idx += 2;
    }
};

} // namespace qd_detail

// Sorts the packed triangles (cc_detail::pack_triangle), removes the duplicates and unpacks the rest into
// (tri_v1, tri_v2, tri_v3), which are then sorted lexicographically.
template<template<typename> class VectorType>
void unique_packed_triangles(
    VectorType<unsigned long long>& keys,
    VectorType<int>& tri_v1,
    VectorType<int>& tri_v2,
    VectorType<int>& tri_v3)
{
    thrust::sort(keys.begin(), keys.end());
    const size_t new_size = thrust::unique(keys.begin(), keys.end()) - keys.begin();
    tri_v1.resize(new_size);
    tri_v2.resize(new_size);
    tri_v3.resize(new_size);
    const unsigned long long* keys_ptr = thrust::raw_pointer_cast(keys.data());
    int* v1_ptr = thrust::raw_pointer_cast(tri_v1.data());
    int* v2_ptr = thrust::raw_pointer_cast(tri_v2.data());
    int* v3_ptr = thrust::raw_pointer_cast(tri_v3.data());
    thrust::for_each(
        thrust::make_counting_iterator<size_t>(0), thrust::make_counting_iterator<size_t>(new_size),
        [keys_ptr, v1_ptr, v2_ptr, v3_ptr] CC_HOST_DEVICE (const size_t i) {
            const unsigned long long mask = (1ULL << cc_detail::packed_node_bits) - 1;
            const unsigned long long k = keys_ptr[i];
            v1_ptr[i] = (int)(k >> (2 * cc_detail::packed_node_bits));
            v2_ptr[i] = (int)((k >> cc_detail::packed_node_bits) & mask);
            v3_ptr[i] = (int)(k & mask);
        });
}

// Remove duplicate triangles: the result is the lexicographically sorted, unique list of (v1, v2, v3). num_nodes is
// an upper bound on the node ids + 1; if they fit into 21 bits, the triangles are sorted as packed 64-bit keys (radix
// sort), otherwise as tuples.
template<template<typename> class VectorType>
void deduplicate_triangles(
    VectorType<int>& tri_v1,
    VectorType<int>& tri_v2,
    VectorType<int>& tri_v3,
    const long long num_nodes)
{
    const size_t n = tri_v1.size();
    if (n == 0)
        return;
    if (num_nodes <= (1LL << cc_detail::packed_node_bits))
    {
        VectorType<unsigned long long> keys(n);
        const int* v1_ptr = thrust::raw_pointer_cast(tri_v1.data());
        const int* v2_ptr = thrust::raw_pointer_cast(tri_v2.data());
        const int* v3_ptr = thrust::raw_pointer_cast(tri_v3.data());
        thrust::transform(
            thrust::make_counting_iterator<size_t>(0), thrust::make_counting_iterator<size_t>(n), keys.begin(),
            [v1_ptr, v2_ptr, v3_ptr] CC_HOST_DEVICE (const size_t i) {
                return cc_detail::pack_triangle(v1_ptr[i], v2_ptr[i], v3_ptr[i]);
            });
        unique_packed_triangles<VectorType>(keys, tri_v1, tri_v2, tri_v3);
        return;
    }
    auto first = thrust::make_zip_iterator(thrust::make_tuple(tri_v1.begin(), tri_v2.begin(), tri_v3.begin()));
    auto last = thrust::make_zip_iterator(thrust::make_tuple(tri_v1.end(), tri_v2.end(), tri_v3.end()));
    thrust::sort(first, last);
    const size_t new_size = thrust::unique(first, last) - first;
    tri_v1.resize(new_size);
    tri_v2.resize(new_size);
    tri_v3.resize(new_size);
}

namespace qd_detail {

// The raw (not yet deduplicated) triangles of a cycle search: only the packed keys if the node ids fit into them (8
// instead of 12 bytes per raw triangle, and a radix sort), the three nodes otherwise. The pointers of the buffers that
// are not used are nullptr.
template<template<typename> class VectorType>
struct raw_triangles {
    VectorType<int> v1, v2, v3;
    VectorType<unsigned long long> keys;
    const long long num_nodes;
    int* v1_ptr = nullptr;
    int* v2_ptr = nullptr;
    int* v3_ptr = nullptr;
    unsigned long long* keys_ptr = nullptr;

    raw_triangles(const long long n, const long long num_nodes_)
        : num_nodes(num_nodes_)
    {
        if (num_nodes <= (1LL << cc_detail::packed_node_bits))
        {
            keys.resize(n);
            keys_ptr = thrust::raw_pointer_cast(keys.data());
            return;
        }
        v1.resize(n);
        v2.resize(n);
        v3.resize(n);
        v1_ptr = thrust::raw_pointer_cast(v1.data());
        v2_ptr = thrust::raw_pointer_cast(v2.data());
        v3_ptr = thrust::raw_pointer_cast(v3.data());
    }

    // Deduplicates and returns the sorted unique triangles.
    std::tuple<VectorType<int>, VectorType<int>, VectorType<int>> finish()
    {
        if (keys_ptr != nullptr)
            unique_packed_triangles<VectorType>(keys, v1, v2, v3);
        else
            deduplicate_triangles<VectorType>(v1, v2, v3, num_nodes);
        return {std::move(v1), std::move(v2), std::move(v3)};
    }
};

} // namespace qd_detail

// Find all quadrangles (4-cycles) formed by repulsive edges and a symmetric
// positive graph, and decompose each into two triangles.
//
// For each repulsive edge (v1, v2), every path v1-w-m-v2 in the positive graph
// is a 4-cycle, decomposed into triangles (v1,v2,w) and (v2,w,m).
//
// The search is parallel over the pairs (repulsive edge, positive neighbour u of
// its endpoint with fewer positive neighbours), each of which intersects the
// neighbourhoods of u and of the other endpoint. One thread per repulsive edge
// with the whole double loop of the edge is much slower on contracted graphs:
// there a few large clusters have thousands of neighbours, and the threads of
// their edges run for most of the time of the search (BSDS lifted multicut, PD:
// 53% of the solver time went into this search on the contraction levels).
//
// Returns deduplicated triangles with sorted vertices (v1 < v2 < v3), in
// lexicographic order.
//
// rep_edge_tails, rep_edge_heads: endpoints of repulsive (negative) edges.
// pos_graph_offsets: CSR row offsets of the symmetric positive graph.
// pos_graph_heads: CSR column indices of the symmetric positive graph.
// max_triangles: cap on the number of triangles emitted (0 = unlimited); repulsive
//                edges whose triangles do not fit are left out as a whole.
template<template<typename> class VectorType>
std::tuple<VectorType<int>, VectorType<int>, VectorType<int>>
find_quadrangles(
    const VectorType<int>& rep_edge_tails,
    const VectorType<int>& rep_edge_heads,
    const VectorType<int>& pos_graph_offsets,
    const VectorType<int>& pos_graph_heads,
    const long long max_triangles = 0)
{
    using result_t = std::tuple<VectorType<int>, VectorType<int>, VectorType<int>>;
    const int num_rep_edges = rep_edge_tails.size();
    assert(num_rep_edges == (int)rep_edge_heads.size());

    if (num_rep_edges == 0)
        return result_t();

    const int* tails_ptr = thrust::raw_pointer_cast(rep_edge_tails.data());
    const int* heads_ptr = thrust::raw_pointer_cast(rep_edge_heads.data());
    const int* pos_offsets_ptr = thrust::raw_pointer_cast(pos_graph_offsets.data());
    const int* pos_heads_ptr = thrust::raw_pointer_cast(pos_graph_heads.data());

    // Pairs per repulsive edge: the positive neighbours of its endpoint with fewer of them.
    VectorType<long long> pair_offsets(num_rep_edges + 1);
    thrust::transform(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(num_rep_edges),
        pair_offsets.begin(),
        [tails_ptr, heads_ptr, pos_offsets_ptr]
        CC_HOST_DEVICE (const int edge_idx) -> long long {
            const int v1 = tails_ptr[edge_idx], v2 = heads_ptr[edge_idx];
            return thrust::min(pos_offsets_ptr[v1 + 1] - pos_offsets_ptr[v1],
                               pos_offsets_ptr[v2 + 1] - pos_offsets_ptr[v2]);
        });
    pair_offsets[num_rep_edges] = 0;
    thrust::exclusive_scan(pair_offsets.begin(), pair_offsets.end(), pair_offsets.begin());
    const long long num_pairs = pair_offsets[num_rep_edges];
    if (num_pairs == 0)
        return result_t();
    const long long* pair_offsets_ptr = thrust::raw_pointer_cast(pair_offsets.data());

    // Pass 1: count triangles per pair, as prefix sums over the pairs
    // (pair_prefix[p] = number of triangles of the pairs before p).
    VectorType<long long> pair_prefix(num_pairs + 1);
    thrust::transform(
        thrust::make_counting_iterator<long long>(0),
        thrust::make_counting_iterator<long long>(num_pairs),
        pair_prefix.begin(),
        [pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr, num_rep_edges]
        CC_HOST_DEVICE (const long long p) -> long long {
            const qd_detail::quadrangle_pair q = qd_detail::get_quadrangle_pair(
                p, num_rep_edges, pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr);
            qd_detail::count_common_op count;
            qd_detail::for_each_common_neighbour(q.u, q.o, pos_offsets_ptr, pos_heads_ptr, count);
            return 2 * count.n;
        });
    pair_prefix[num_pairs] = 0;
    thrust::exclusive_scan(pair_prefix.begin(), pair_prefix.end(), pair_prefix.begin());
    const long long* pair_prefix_ptr = thrust::raw_pointer_cast(pair_prefix.data());

    // Triangles per repulsive edge; write offsets via exclusive scan (64-bit, see helper).
    VectorType<long long> counts(num_rep_edges);
    thrust::transform(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(num_rep_edges),
        counts.begin(),
        [pair_offsets_ptr, pair_prefix_ptr] CC_HOST_DEVICE (const int edge_idx) -> long long {
            return pair_prefix_ptr[pair_offsets_ptr[edge_idx + 1]] - pair_prefix_ptr[pair_offsets_ptr[edge_idx]];
        });
    VectorType<long long> offsets(num_rep_edges);
    const long long total_triangles =
        cc_detail::compute_write_offsets<VectorType>(counts, offsets, max_triangles);
    if (total_triangles == 0)
        return result_t();

    // Allocate output (all nodes of the triangles have a row in the positive graph).
    qd_detail::raw_triangles<VectorType> raw(total_triangles, (long long)pos_graph_offsets.size() - 1);
    int* tri_v1_ptr = raw.v1_ptr;
    int* tri_v2_ptr = raw.v2_ptr;
    int* tri_v3_ptr = raw.v3_ptr;
    unsigned long long* tri_keys_ptr = raw.keys_ptr;
    const long long* offsets_ptr = thrust::raw_pointer_cast(offsets.data());
    const long long* counts_ptr = thrust::raw_pointer_cast(counts.data());

    // Pass 2: every pair writes its triangles behind those of the earlier pairs
    // of its edge. Edges zeroed out by the cap are skipped.
    thrust::for_each(
        thrust::make_counting_iterator<long long>(0),
        thrust::make_counting_iterator<long long>(num_pairs),
        [pair_offsets_ptr, pair_prefix_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr,
         offsets_ptr, counts_ptr, tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_keys_ptr, num_rep_edges]
        CC_HOST_DEVICE (const long long p) {
            if (pair_prefix_ptr[p + 1] == pair_prefix_ptr[p])
                return;
            const qd_detail::quadrangle_pair q = qd_detail::get_quadrangle_pair(
                p, num_rep_edges, pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr);
            if (counts_ptr[q.e] == 0)
                return;
            qd_detail::fill_pair_op fill{q, tails_ptr[q.e], heads_ptr[q.e], pos_heads_ptr,
                tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_keys_ptr,
                offsets_ptr[q.e] + pair_prefix_ptr[p] - pair_prefix_ptr[pair_offsets_ptr[q.e]]};
            qd_detail::for_each_common_neighbour(q.u, q.o, pos_offsets_ptr, pos_heads_ptr, fill);
        });

    // Pass 3: deduplicate.
    return raw.finish();
}

// Explicit instantiation declarations.
extern template
void deduplicate_triangles<thrust::host_vector>(
    thrust::host_vector<int>&, thrust::host_vector<int>&, thrust::host_vector<int>&,
    long long);
extern template
void deduplicate_triangles<thrust::device_vector>(
    thrust::device_vector<int>&, thrust::device_vector<int>&, thrust::device_vector<int>&,
    long long);

extern template
std::tuple<thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<int>>
find_quadrangles<thrust::host_vector>(
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    long long);

extern template
std::tuple<thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<int>>
find_quadrangles<thrust::device_vector>(
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    long long);