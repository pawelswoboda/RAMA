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
#include "find_triangles.h" // for cc_detail::count_common_neighbours

namespace qd_detail {

// Write a triangle with sorted vertices (min, mid, max) at the given index.
CC_HOST_DEVICE
inline void write_sorted_triangle(
    const int a, const int b, const int c,
    int* const __restrict__ tri_v1,
    int* const __restrict__ tri_v2,
    int* const __restrict__ tri_v3,
    const long long idx)
{
    const int min_v = thrust::min(a, thrust::min(b, c));
    const int max_v = thrust::max(a, thrust::max(b, c));
    const int mid_v = a + b + c - min_v - max_v;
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
    int e, s, o, u, pos_su;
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
    q.pos_su = offsets[q.s] + (int)(p - pair_offsets[lo]);
    q.u = col_ids[q.pos_su];
    return q;
}

// Writes the two triangles of every quadrangle v1-w-m-v2 of a pair, where (v1, v2) = (tail, head) of its repulsive
// edge: (v1, v2, w) and (v2, w, m), with strength = min(|rep_cost|, |v1-w|, |w-m|, |m-v2|).
struct fill_pair_op {
    const quadrangle_pair q;
    const int v1, v2;
    const int* const col_ids;
    const float* const costs;
    const float abs_rep, abs_su;
    int* const tri_v1;
    int* const tri_v2;
    int* const tri_v3;
    float* const strength;
    long long idx;
    CC_HOST_DEVICE void operator()(const int i, const int j)
    {
        const int m = col_ids[i];
        const float abs_um = costs[i] < 0 ? -costs[i] : costs[i];
        const float abs_mo = costs[j] < 0 ? -costs[j] : costs[j];
        const float st = thrust::min(abs_rep, thrust::min(abs_su, thrust::min(abs_um, abs_mo)));
        // the path s-u-m-o is v1-u-m-v2 if s is the tail and v1-m-u-v2 otherwise
        const int w = q.s_is_tail ? q.u : m;
        const int far = q.s_is_tail ? m : q.u;
        write_sorted_triangle(v1, v2, w, tri_v1, tri_v2, tri_v3, idx);
        strength[idx] = st;
        write_sorted_triangle(v2, w, far, tri_v1, tri_v2, tri_v3, idx + 1);
        strength[idx + 1] = st;
        idx += 2;
    }
};

} // namespace qd_detail

// Remove duplicate triangles, keeping the one with maximum strength.
// Sorts by (v1, v2, v3, -strength), then unique on (v1, v2, v3) keeps first (max strength).
template<template<typename> class VectorType>
void deduplicate_triangles(
    VectorType<int>& tri_v1,
    VectorType<int>& tri_v2,
    VectorType<int>& tri_v3,
    VectorType<float>& strength)
{
    if (tri_v1.size() == 0)
        return;

    // Negate strength so that sorting ascending gives highest strength first.
    thrust::transform(strength.begin(), strength.end(), strength.begin(),
        [] CC_HOST_DEVICE (float s) { return -s; });

    auto first = thrust::make_zip_iterator(
        thrust::make_tuple(tri_v1.begin(), tri_v2.begin(), tri_v3.begin(), strength.begin()));
    auto last = thrust::make_zip_iterator(
        thrust::make_tuple(tri_v1.end(), tri_v2.end(), tri_v3.end(), strength.end()));

    thrust::sort(first, last);

    // Unique on (v1, v2, v3), ignoring strength — first occurrence (max strength) wins.
    auto new_last = thrust::unique(first, last,
        [] CC_HOST_DEVICE (const thrust::tuple<int,int,int,float>& a,
                           const thrust::tuple<int,int,int,float>& b) {
            return thrust::get<0>(a) == thrust::get<0>(b) &&
                   thrust::get<1>(a) == thrust::get<1>(b) &&
                   thrust::get<2>(a) == thrust::get<2>(b);
        });
    const int new_size = new_last - first;

    tri_v1.resize(new_size);
    tri_v2.resize(new_size);
    tri_v3.resize(new_size);
    strength.resize(new_size);

    // Restore positive strength.
    thrust::transform(strength.begin(), strength.end(), strength.begin(),
        [] CC_HOST_DEVICE (float s) { return -s; });
}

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
// Returns deduplicated triangles with sorted vertices (v1 < v2 < v3) and strength.
//
// rep_edge_tails, rep_edge_heads: endpoints of repulsive (negative) edges.
// pos_graph_offsets: CSR row offsets of the symmetric positive graph.
// pos_graph_heads: CSR column indices of the symmetric positive graph.
// pos_graph_costs: CSR edge costs (parallel to pos_graph_heads).
// rep_edge_costs: costs of repulsive edges (parallel to rep_edge_tails/heads).
// max_triangles: cap on the number of triangles emitted (0 = unlimited); repulsive
//                edges whose triangles do not fit are left out as a whole.
template<template<typename> class VectorType>
std::tuple<VectorType<int>, VectorType<int>, VectorType<int>, VectorType<float>>
find_quadrangles(
    const VectorType<int>& rep_edge_tails,
    const VectorType<int>& rep_edge_heads,
    const VectorType<int>& pos_graph_offsets,
    const VectorType<int>& pos_graph_heads,
    const VectorType<float>& pos_graph_costs,
    const VectorType<float>& rep_edge_costs,
    const long long max_triangles = 0)
{
    using result_t = std::tuple<VectorType<int>, VectorType<int>, VectorType<int>, VectorType<float>>;
    const int num_rep_edges = rep_edge_tails.size();
    assert(num_rep_edges == (int)rep_edge_heads.size());

    if (num_rep_edges == 0)
        return result_t();

    const int* tails_ptr = thrust::raw_pointer_cast(rep_edge_tails.data());
    const int* heads_ptr = thrust::raw_pointer_cast(rep_edge_heads.data());
    const int* pos_offsets_ptr = thrust::raw_pointer_cast(pos_graph_offsets.data());
    const int* pos_heads_ptr = thrust::raw_pointer_cast(pos_graph_heads.data());
    const float* pos_costs_ptr = thrust::raw_pointer_cast(pos_graph_costs.data());
    const float* rep_costs_ptr = thrust::raw_pointer_cast(rep_edge_costs.data());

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

    // Allocate output.
    VectorType<int> tri_v1(total_triangles);
    VectorType<int> tri_v2(total_triangles);
    VectorType<int> tri_v3(total_triangles);
    VectorType<float> tri_strength(total_triangles);

    int* tri_v1_ptr = thrust::raw_pointer_cast(tri_v1.data());
    int* tri_v2_ptr = thrust::raw_pointer_cast(tri_v2.data());
    int* tri_v3_ptr = thrust::raw_pointer_cast(tri_v3.data());
    float* tri_str_ptr = thrust::raw_pointer_cast(tri_strength.data());
    const long long* offsets_ptr = thrust::raw_pointer_cast(offsets.data());
    const long long* counts_ptr = thrust::raw_pointer_cast(counts.data());

    // Pass 2: every pair writes its triangles behind those of the earlier pairs
    // of its edge. Edges zeroed out by the cap are skipped.
    thrust::for_each(
        thrust::make_counting_iterator<long long>(0),
        thrust::make_counting_iterator<long long>(num_pairs),
        [pair_offsets_ptr, pair_prefix_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr,
         pos_costs_ptr, rep_costs_ptr, offsets_ptr, counts_ptr,
         tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_str_ptr, num_rep_edges]
        CC_HOST_DEVICE (const long long p) {
            if (pair_prefix_ptr[p + 1] == pair_prefix_ptr[p])
                return;
            const qd_detail::quadrangle_pair q = qd_detail::get_quadrangle_pair(
                p, num_rep_edges, pair_offsets_ptr, tails_ptr, heads_ptr, pos_offsets_ptr, pos_heads_ptr);
            if (counts_ptr[q.e] == 0)
                return;
            const float rep_cost = rep_costs_ptr[q.e], su_cost = pos_costs_ptr[q.pos_su];
            qd_detail::fill_pair_op fill{q, tails_ptr[q.e], heads_ptr[q.e], pos_heads_ptr, pos_costs_ptr,
                rep_cost < 0 ? -rep_cost : rep_cost, su_cost < 0 ? -su_cost : su_cost,
                tri_v1_ptr, tri_v2_ptr, tri_v3_ptr, tri_str_ptr,
                offsets_ptr[q.e] + pair_prefix_ptr[p] - pair_prefix_ptr[pair_offsets_ptr[q.e]]};
            qd_detail::for_each_common_neighbour(q.u, q.o, pos_offsets_ptr, pos_heads_ptr, fill);
        });

    // Pass 3: deduplicate (keeping max strength).
    deduplicate_triangles<VectorType>(tri_v1, tri_v2, tri_v3, tri_strength);

    return {std::move(tri_v1), std::move(tri_v2), std::move(tri_v3), std::move(tri_strength)};
}

// Explicit instantiation declarations.
extern template
void deduplicate_triangles<thrust::host_vector>(
    thrust::host_vector<int>&, thrust::host_vector<int>&, thrust::host_vector<int>&,
    thrust::host_vector<float>&);
extern template
void deduplicate_triangles<thrust::device_vector>(
    thrust::device_vector<int>&, thrust::device_vector<int>&, thrust::device_vector<int>&,
    thrust::device_vector<float>&);

extern template
std::tuple<thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<float>>
find_quadrangles<thrust::host_vector>(
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    const thrust::host_vector<int>&, const thrust::host_vector<int>&,
    const thrust::host_vector<float>&, const thrust::host_vector<float>&,
    long long);

extern template
std::tuple<thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<float>>
find_quadrangles<thrust::device_vector>(
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    const thrust::device_vector<int>&, const thrust::device_vector<int>&,
    const thrust::device_vector<float>&, const thrust::device_vector<float>&,
    long long);