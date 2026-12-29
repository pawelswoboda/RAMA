#pragma once

#include <cassert>
#include <climits>
#include <deque>
#include <tuple>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/for_each.h>
#include <thrust/transform.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include "find_quadrangles.h" // for qd_detail::for_each_common_neighbour, qd_detail::raw_triangles

namespace pent_detail {

// The search runs over the pairs (repulsive edge e = (v1, v2), positive neighbour x of its endpoint s with fewer
// positive neighbours), numbered consecutively over the edges (pair_offsets), like the quadrangle search; each pair
// loops over the positive neighbours y of the other endpoint o and intersects the neighbourhoods of x and y.
struct pentagon_pair {
    int e, v1, v2, s, o, x;
    bool s_is_tail;
};

CC_HOST_DEVICE
inline pentagon_pair get_pentagon_pair(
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
    pentagon_pair q;
    q.e = lo;
    q.v1 = tails[lo];
    q.v2 = heads[lo];
    q.s_is_tail = offsets[q.v1 + 1] - offsets[q.v1] <= offsets[q.v2 + 1] - offsets[q.v2];
    q.s = q.s_is_tail ? q.v1 : q.v2;
    q.o = q.s_is_tail ? q.v2 : q.v1;
    q.x = col_ids[offsets[q.s] + (int)(p - pair_offsets[lo])];
    return q;
}

struct count_mid_op {
    const int ex1, ex2;
    const int* const col_ids;
    long long n;
    CC_HOST_DEVICE void operator()(const int i, const int)
    {
        const int m = col_ids[i];
        if (m != ex1 && m != ex2) ++n;
    }
};

// The three triangles of the pentagon v1 - a - m - b - v2 (a positive neighbour of v1, b of v2):
// (v1, v2, a), (v2, a, m), (v2, m, b); i is the position of m in the row of x.
struct fill_mid_op {
    const int v1, v2, a, b;
    const int* const col_ids;
    int* const tri_v1;
    int* const tri_v2;
    int* const tri_v3;
    unsigned long long* const keys;  // if given, the triangles are written here as packed keys
    long long idx;
    CC_HOST_DEVICE void operator()(const int i, const int)
    {
        const int m = col_ids[i];
        if (m == v1 || m == v2) return;
        qd_detail::write_sorted_triangle(v1, v2, a, tri_v1, tri_v2, tri_v3, idx, keys);
        qd_detail::write_sorted_triangle(v2, a, m, tri_v1, tri_v2, tri_v3, idx + 1, keys);
        qd_detail::write_sorted_triangle(v2, m, b, tri_v1, tri_v2, tri_v3, idx + 2, keys);
        idx += 3;
    }
};

// Raw triangles (3 per pentagon) of the pair p.
CC_HOST_DEVICE
inline long long count_pair_triangles(
    const long long p, const int num_rep_edges,
    const long long* const __restrict__ pair_offsets,
    const int* const __restrict__ tails, const int* const __restrict__ heads,
    const int* const __restrict__ offsets, const int* const __restrict__ col_ids)
{
    const pentagon_pair q = get_pentagon_pair(p, num_rep_edges, pair_offsets, tails, heads, offsets, col_ids);
    long long n = 0;
    for (int r = offsets[q.o]; r < offsets[q.o + 1]; ++r)
    {
        const int y = col_ids[r];
        if (y == q.x)
            continue;
        count_mid_op count{q.v1, q.v2, col_ids, 0};
        qd_detail::for_each_common_neighbour(q.x, y, offsets, col_ids, count);
        n += count.n;
    }
    return 3 * n;
}

} // namespace pent_detail

// Find all pentagons (5-cycles) formed by repulsive edges and a symmetric
// positive graph, and decompose each into three triangles.
//
// For each repulsive edge (v1, v2), for each pair of neighbours (v1_n1 of v1,
// v2_n1 of v2) where v1_n1 != v2_n1, finds all common neighbours mid of
// (v1_n1, v2_n1) excluding v1 and v2. Each such path v1-v1_n1-mid-v2_n1-v2
// is a 5-cycle, decomposed into triangles (v1,v2,v1_n1), (v2,v1_n1,mid),
// and (v2,mid,v2_n1).
//
// The search is parallel over the pairs (repulsive edge, positive neighbour of
// its endpoint with fewer positive neighbours), as in find_quadrangles: one
// thread per repulsive edge is much slower on contracted graphs, where the
// edges of a few large clusters have most of the pentagons.
//
// Returns deduplicated triangles with sorted vertices (v1 < v2 < v3), in
// lexicographic order.
//
// rep_edge_tails, rep_edge_heads: endpoints of repulsive (negative) edges.
// pos_graph_offsets: CSR row offsets of the symmetric positive graph.
// pos_graph_heads: CSR column indices of the symmetric positive graph.
// max_triangles: cap on the number of triangles emitted before deduplication
//                (0 = unlimited). The repulsive edges before the first one whose
//                triangles end beyond the cap are kept, as by
//                cc_detail::compute_write_offsets.
//
// Pentagon enumeration is O(deg^3) per repulsive edge and produces mostly
// duplicates on dense graphs, so max_triangles is what keeps this affordable:
// the complete graph on 227 nodes yields ~1.3e10 raw triangles (210 GB) that
// deduplicate down to at most C(227,3) = 1.9e6 distinct ones.
template<template<typename> class VectorType>
std::tuple<VectorType<int>, VectorType<int>, VectorType<int>>
find_pentagons(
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
        thrust::make_counting_iterator(0), thrust::make_counting_iterator(num_rep_edges), pair_offsets.begin(),
        [tails_ptr, heads_ptr, pos_offsets_ptr] CC_HOST_DEVICE (const int e) -> long long {
            const int a = tails_ptr[e], b = heads_ptr[e];
            return thrust::min(pos_offsets_ptr[a + 1] - pos_offsets_ptr[a], pos_offsets_ptr[b + 1] - pos_offsets_ptr[b]);
        });
    pair_offsets[num_rep_edges] = 0;
    thrust::exclusive_scan(pair_offsets.begin(), pair_offsets.end(), pair_offsets.begin());
    const long long num_pairs = pair_offsets[num_rep_edges];
    if (num_pairs == 0)
        return result_t();
    const long long* pair_offsets_ptr = thrust::raw_pointer_cast(pair_offsets.data());

    // Pass 1: count the raw triangles per pair, but only as far as the cap needs them. On dense graphs the cap keeps
    // few of the repulsive edges, and counting the pentagons of all the others costs far more than the search of the
    // kept ones (lifted multicut of a mesh: 98.7% of a full count pass was spent behind the cap). Hence the edges are
    // counted in chunks, in their order, until a chunk crosses the cap. The first chunk is small; each further one
    // has as many edges as should reach the cap at the number of triangles per edge seen so far (plus a reserve),
    // and at least half as many as all chunks before it, which bounds the number of chunks. If the cap is out of
    // reach, the second chunk has all remaining edges.
    //
    // Per chunk: prefix[p - first_pair] = raw triangles of the pairs of the chunk before p; base = raw triangles of
    // the chunks before it, so that the triangles of pair p start at base + prefix[p - first_pair]. The chunks stay
    // until the fill pass (in a deque, so that they never move).
    struct chunk_t {
        long long first_pair, last_pair, base;
        VectorType<long long> prefix;
    };
    std::deque<chunk_t> chunks;
    long long total_triangles = 0;
    long long kept_pairs = num_pairs; // the pairs [0, kept_pairs) are filled
    int chunk_size = max_triangles > 0 ? 128 : num_rep_edges;
    bool over_cap = false;
    long long p0 = 0;
    for (int e0 = 0; e0 < num_rep_edges && !over_cap; )
    {
        const int e1 = num_rep_edges - e0 <= chunk_size ? num_rep_edges : e0 + chunk_size;
        const long long p1 = e1 == num_rep_edges ? num_pairs : (long long)pair_offsets[e1];
        if (p1 > p0)
        {
            VectorType<long long> prefix(p1 - p0 + 1);
            thrust::transform(
                thrust::make_counting_iterator<long long>(p0), thrust::make_counting_iterator<long long>(p1 + 1),
                prefix.begin(),
                [pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr, num_rep_edges, p1]
                CC_HOST_DEVICE (const long long p) -> long long {
                    if (p == p1) // the entry behind the chunk; after the scan the total of the chunk
                        return 0;
                    return pent_detail::count_pair_triangles(
                        p, num_rep_edges, pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr);
                });
            thrust::exclusive_scan(prefix.begin(), prefix.end(), prefix.begin());
            long long chunk_triangles = prefix[p1 - p0];
            if (max_triangles > 0 && total_triangles + chunk_triangles > max_triangles)
            {
                // The chunk has the first edge over the cap: its number is the number of edges of the chunk
                // that end below the cap, as the ends grow with the edge.
                over_cap = true;
                const long long room = max_triangles - total_triangles;
                const long long* prefix_ptr = thrust::raw_pointer_cast(prefix.data());
                const int num_fit = thrust::count_if(
                    thrust::make_counting_iterator(e0), thrust::make_counting_iterator(e1),
                    [pair_offsets_ptr, prefix_ptr, p0, room] CC_HOST_DEVICE (const int e) {
                        return prefix_ptr[pair_offsets_ptr[e + 1] - p0] <= room;
                    });
                kept_pairs = pair_offsets[e0 + num_fit];
                chunk_triangles = prefix[kept_pairs - p0];
            }
            chunks.emplace_back();
            chunks.back().first_pair = p0;
            chunks.back().last_pair = thrust::min(p1, kept_pairs);
            chunks.back().base = total_triangles;
            chunks.back().prefix.swap(prefix);
            total_triangles += chunk_triangles;
        }
        e0 = e1;
        p0 = p1;
        // edges that still fit at the density so far, with a quarter in reserve (all, as long as there are no
        // triangles)
        const double fit = total_triangles > 0
            ? 1.25 * e1 * ((double)(max_triangles - total_triangles) / total_triangles) + 16 : (double)INT_MAX;
        chunk_size = (int)thrust::min((double)INT_MAX, thrust::max(fit, 0.5 * e1));
    }
    if (total_triangles == 0)
        return result_t();

    // Allocate output (all nodes of the triangles have a row in the positive graph).
    qd_detail::raw_triangles<VectorType> raw(total_triangles, (long long)pos_graph_offsets.size() - 1);
    int* tri_v1_ptr = raw.v1_ptr;
    int* tri_v2_ptr = raw.v2_ptr;
    int* tri_v3_ptr = raw.v3_ptr;
    unsigned long long* tri_keys_ptr = raw.keys_ptr;

    // Pass 2: the kept pairs of every chunk write their triangles.
    for (const chunk_t& c : chunks)
    {
        const long long* prefix_ptr = thrust::raw_pointer_cast(c.prefix.data());
        const long long first_pair = c.first_pair, base = c.base;
        thrust::for_each(
            thrust::make_counting_iterator<long long>(c.first_pair),
            thrust::make_counting_iterator<long long>(c.last_pair),
            [pair_offsets_ptr, prefix_ptr, first_pair, base, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr,
             tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_keys_ptr, num_rep_edges]
            CC_HOST_DEVICE (const long long p) {
                if (prefix_ptr[p - first_pair + 1] == prefix_ptr[p - first_pair])
                    return;
                const pent_detail::pentagon_pair q = pent_detail::get_pentagon_pair(
                    p, num_rep_edges, pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr);
                long long idx = base + prefix_ptr[p - first_pair];
                for (int r = pos_offsets_ptr[q.o]; r < pos_offsets_ptr[q.o + 1]; ++r)
                {
                    const int y = pos_heads_ptr[r];
                    if (y == q.x)
                        continue;
                    pent_detail::fill_mid_op fill{q.v1, q.v2, q.s_is_tail ? q.x : y, q.s_is_tail ? y : q.x,
                        pos_heads_ptr, tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_keys_ptr, idx};
                    qd_detail::for_each_common_neighbour(q.x, y, pos_offsets_ptr, pos_heads_ptr, fill);
                    idx = fill.idx;
                }
            });
    }

    // Pass 3: deduplicate.
    return raw.finish();
}

// Explicit instantiation declarations.
extern template
std::tuple<thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<int>>
find_pentagons<thrust::host_vector>(
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    long long);

extern template
std::tuple<thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<int>>
find_pentagons<thrust::device_vector>(
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    long long);
