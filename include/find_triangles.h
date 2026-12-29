#pragma once

#include <cassert>
#include <tuple>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/for_each.h>
#include <thrust/transform.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/extrema.h>

#ifdef __CUDACC__
#define CC_HOST_DEVICE __host__ __device__
#else
#define CC_HOST_DEVICE
#endif

namespace cc_detail {

// A triangle with sorted nodes (a < b < c) as one 64-bit key, 21 bits per node: the order of the keys is the
// lexicographic order of (a, b, c), and Thrust sorts integer keys with a radix sort instead of the merge sort it
// needs for tuples. Only for graphs with at most 2^21 nodes.
constexpr int packed_node_bits = 21;

CC_HOST_DEVICE
inline unsigned long long pack_triangle(const int a, const int b, const int c)
{
    return ((unsigned long long)a << (2 * packed_node_bits)) | ((unsigned long long)b << packed_node_bits)
        | (unsigned long long)c;
}

// Count common neighbours of v1 and v2 in a symmetric CSR graph.
// offsets: CSR row offsets (size num_nodes + 1), col_ids: CSR column indices.
// Adjacency lists must be sorted by column id.
CC_HOST_DEVICE
inline int count_common_neighbours(
    const int v1, const int v2,
    const int* const __restrict__ offsets,
    const int* const __restrict__ col_ids)
{
    int v1_idx = offsets[v1];
    int v2_idx = offsets[v2];
    int count = 0;
    while (v1_idx < offsets[v1 + 1] && v2_idx < offsets[v2 + 1])
    {
        const int v1_n = col_ids[v1_idx];
        const int v2_n = col_ids[v2_idx];
        if (v1_n == v2_n)
        {
            ++count;
            ++v1_idx;
            ++v2_idx;
        }
        else if (v1_n < v2_n)
            ++v1_idx;
        else
            ++v2_idx;
    }
    return count;
}

// Write common-neighbour triangles for edge (v1, v2) into output arrays.
// Each triangle is stored with sorted vertices (min, mid, max).
// write_offset: starting index in the output arrays for this edge.
CC_HOST_DEVICE
inline void fill_triangles_for_edge(
    const int v1, const int v2,
    const int* const __restrict__ offsets,
    const int* const __restrict__ col_ids,
    int* const __restrict__ tri_v1,
    int* const __restrict__ tri_v2,
    int* const __restrict__ tri_v3,
    const long long write_offset)
{
    int v1_idx = offsets[v1];
    int v2_idx = offsets[v2];
    long long local_idx = 0;
    while (v1_idx < offsets[v1 + 1] && v2_idx < offsets[v2 + 1])
    {
        const int v1_n = col_ids[v1_idx];
        const int v2_n = col_ids[v2_idx];
        if (v1_n == v2_n)
        {
            const int min_v = thrust::min(v1, thrust::min(v2, v1_n));
            const int max_v = thrust::max(v1, thrust::max(v2, v1_n));
            const int mid_v = v1 + v2 + v1_n - min_v - max_v;
            const long long idx = write_offset + local_idx;
            tri_v1[idx] = min_v;
            tri_v2[idx] = mid_v;
            tri_v3[idx] = max_v;
            ++local_idx;
            ++v1_idx;
            ++v2_idx;
        }
        else if (v1_n < v2_n)
            ++v1_idx;
        else
            ++v2_idx;
    }
}

// Turn per-repulsive-edge triangle counts into write offsets, optionally
// capping the total.
//
// Counting must happen in 64 bits. A repulsive edge yields O(deg) triangles,
// O(deg^2) quadrangle triangles and O(deg^3) pentagon triangles, so the total
// exceeds 2^31 even on small graphs -- the complete graph on 227 nodes yields
// ~1.3e10 pentagon triangles. A 32-bit scan silently wraps and the fill pass
// then writes far outside the output arrays.
//
// max_triangles (0 = unlimited) bounds how many triangles are materialized.
// The scan is monotone, so zeroing every edge whose triangles would cross the
// cap keeps a prefix of the repulsive edges and leaves the offsets of the kept
// ones valid; the dropped edges write nothing in the fill pass.
//
// Keeping a contiguous prefix rather than, say, a uniform stride over the
// repulsive edges is deliberate: the dual tightens the bound through triangles
// that share edges, so a dense set of triangles over few edges is worth more
// than the same number spread thinly.
// Striding was measured and gave consistently weaker lower bounds.
//
// Returns the number of triangles to allocate.
template<template<typename> class VectorType>
long long compute_write_offsets(
    VectorType<long long>& counts,
    VectorType<long long>& offsets,
    const long long max_triangles)
{
    thrust::exclusive_scan(counts.begin(), counts.end(), offsets.begin());
    long long total = thrust::reduce(counts.begin(), counts.end(), 0LL);

    if (max_triangles > 0 && total > max_triangles)
    {
        long long* counts_ptr = thrust::raw_pointer_cast(counts.data());
        const long long* offsets_ptr = thrust::raw_pointer_cast(offsets.data());
        thrust::for_each(
            thrust::make_counting_iterator(0),
            thrust::make_counting_iterator((int)counts.size()),
            [counts_ptr, offsets_ptr, max_triangles] CC_HOST_DEVICE (const int i) {
                if (offsets_ptr[i] + counts_ptr[i] > max_triangles)
                    counts_ptr[i] = 0;
            });
        total = thrust::reduce(counts.begin(), counts.end(), 0LL);
    }

    return total;
}

} // namespace cc_detail

// Find all triangles formed by repulsive edges and a symmetric positive graph.
// For each repulsive edge (tail, head), finds all common neighbours in the
// positive graph and emits one triangle per common neighbour.
// Triangles are returned with sorted vertices (v1 < v2 < v3) and are
// unique (no deduplication needed).
//
// rep_edge_tails, rep_edge_heads: endpoints of repulsive (negative) edges.
// pos_graph_offsets: CSR row offsets of the symmetric positive graph (size >= max_node + 2).
// pos_graph_heads: CSR column indices of the symmetric positive graph.
// max_triangles: cap on the number of triangles emitted (0 = unlimited).
//
// Returns (v1, v2, v3).
template<template<typename> class VectorType>
std::tuple<VectorType<int>, VectorType<int>, VectorType<int>>
find_triangles(
    const VectorType<int>& rep_edge_tails,
    const VectorType<int>& rep_edge_heads,
    const VectorType<int>& pos_graph_offsets,
    const VectorType<int>& pos_graph_heads,
    const long long max_triangles = 0)
{
    const int num_rep_edges = rep_edge_tails.size();
    assert(num_rep_edges == (int)rep_edge_heads.size());

    if (num_rep_edges == 0)
        return {VectorType<int>(), VectorType<int>(), VectorType<int>()};

    const int* tails_ptr = thrust::raw_pointer_cast(rep_edge_tails.data());
    const int* heads_ptr = thrust::raw_pointer_cast(rep_edge_heads.data());
    const int* pos_offsets_ptr = thrust::raw_pointer_cast(pos_graph_offsets.data());
    const int* pos_heads_ptr = thrust::raw_pointer_cast(pos_graph_heads.data());

    // Pass 1: count triangles per repulsive edge.
    VectorType<long long> counts(num_rep_edges);
    thrust::transform(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(num_rep_edges),
        counts.begin(),
        [tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr]
        CC_HOST_DEVICE (const int edge_idx) -> long long {
            return cc_detail::count_common_neighbours(
                tails_ptr[edge_idx], heads_ptr[edge_idx],
                pos_offsets_ptr, pos_heads_ptr);
        });

    // Compute write offsets via exclusive scan (64-bit, see helper).
    VectorType<long long> offsets(num_rep_edges);
    const long long total_triangles =
        cc_detail::compute_write_offsets<VectorType>(counts, offsets, max_triangles);
    if (total_triangles == 0)
        return {VectorType<int>(), VectorType<int>(), VectorType<int>()};

    // Allocate output.
    VectorType<int> tri_v1(total_triangles);
    VectorType<int> tri_v2(total_triangles);
    VectorType<int> tri_v3(total_triangles);

    int* tri_v1_ptr = thrust::raw_pointer_cast(tri_v1.data());
    int* tri_v2_ptr = thrust::raw_pointer_cast(tri_v2.data());
    int* tri_v3_ptr = thrust::raw_pointer_cast(tri_v3.data());
    const long long* offsets_ptr = thrust::raw_pointer_cast(offsets.data());

    // Pass 2: fill triangles at computed offsets. Edges zeroed out by the
    // cap are skipped -- the fill helper recomputes the neighbourhood
    // intersection and would otherwise write past the end of the output.
    const long long* counts_ptr = thrust::raw_pointer_cast(counts.data());
    thrust::for_each(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(num_rep_edges),
        [tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr,
         tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, offsets_ptr, counts_ptr]
        CC_HOST_DEVICE (const int edge_idx) {
            if (counts_ptr[edge_idx] == 0)
                return;
            cc_detail::fill_triangles_for_edge(
                tails_ptr[edge_idx], heads_ptr[edge_idx],
                pos_offsets_ptr, pos_heads_ptr,
                tri_v1_ptr, tri_v2_ptr, tri_v3_ptr,
                offsets_ptr[edge_idx]);
        });

    return {std::move(tri_v1), std::move(tri_v2), std::move(tri_v3)};
}

// Explicit instantiation declarations.
extern template
std::tuple<thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<int>>
find_triangles<thrust::host_vector>(
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    long long);

extern template
std::tuple<thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<int>>
find_triangles<thrust::device_vector>(
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    long long);