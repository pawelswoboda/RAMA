#pragma once

#include <tuple>
#include <iostream>
#include <cfloat>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include "graph.h"
#include "find_triangles.h"
#include "find_quadrangles.h"
#include "find_pentagons.h"

// Find all conflicted cycles of length 3 to max_cycle_length (at most 5) in the graph,
// decompose them into triangles, and return deduplicated sorted triangles.
//
// A conflicted cycle contains exactly one repulsive (negative cost) edge and
// connects its endpoints through positive-cost edges. Edges with |cost| below
// tol_ratio times the largest |cost| of their sign are ignored.
//
// Returns (v1, v2, v3) with v1 < v2 < v3 the triangle nodes.
template<template<typename> class VectorType>
std::tuple<VectorType<int>, VectorType<int>, VectorType<int>>
conflicted_cycles(const Graph<VectorType>& G, int max_cycle_length,
                  float tol_ratio = 1e-4, bool verbose = true,
                  long long max_raw_triangles = 0)
{
    VectorType<int> all_v1, all_v2, all_v3;
    if (max_cycle_length < 3)
        return {std::move(all_v1), std::move(all_v2), std::move(all_v3)};

    VectorType<float> all_strength;

    auto append = [](VectorType<int>& dst, const VectorType<int>& src) {
        if (src.size() == 0) return;
        const size_t old = dst.size();
        dst.resize(old + src.size());
        thrust::copy(src.begin(), src.end(), dst.begin() + old);
    };
    auto append_f = [](VectorType<float>& dst, const VectorType<float>& src) {
        if (src.size() == 0) return;
        const size_t old = dst.size();
        dst.resize(old + src.size());
        thrust::copy(src.begin(), src.end(), dst.begin() + old);
    };
    // Triangles each cycle finder may still materialize before deduplication.
    // Quadrangle/pentagon enumeration is O(deg^2)/O(deg^3) per repulsive edge,
    // so on dense graphs this is what bounds peak memory.
    auto remaining_raw = [&]() -> long long {
        if (max_raw_triangles <= 0) return 0;
        const long long left = max_raw_triangles - (long long)all_v1.size();
        return left > 1 ? left : 1;
    };

    const float neg_thresh = tol_ratio * G.min();
    const float pos_thresh = tol_ratio * G.max();
    if (neg_thresh >= 0 || pos_thresh <= 0)
        return {std::move(all_v1), std::move(all_v2), std::move(all_v3)};

    // Extract repulsive edges (single orientation: tail < head) with costs.
    const int num_directed = G.num_directed_edges();
    const int* tails_ptr = G.get_tails_ptr();
    const int* heads_ptr = G.get_heads_ptr();
    const float* costs_ptr = G.get_costs_ptr();

    const int num_rep = thrust::count_if(
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(num_directed),
        [tails_ptr, heads_ptr, costs_ptr, neg_thresh]
        CC_HOST_DEVICE (const int i) {
            return costs_ptr[i] < neg_thresh && tails_ptr[i] < heads_ptr[i];
        });

    if (num_rep == 0)
        return {std::move(all_v1), std::move(all_v2), std::move(all_v3)};

    VectorType<int> rep_tails(num_rep);
    VectorType<int> rep_heads(num_rep);
    VectorType<float> rep_costs(num_rep);

    auto src_first = thrust::make_zip_iterator(
        thrust::make_tuple(G.get_tails().begin(), G.get_heads().begin(), G.get_costs().begin()));
    auto src_last = thrust::make_zip_iterator(
        thrust::make_tuple(G.get_tails().end(), G.get_heads().end(), G.get_costs().end()));
    auto dst_first = thrust::make_zip_iterator(
        thrust::make_tuple(rep_tails.begin(), rep_heads.begin(), rep_costs.begin()));

    thrust::copy_if(
        src_first, src_last,
        thrust::make_counting_iterator(0),
        dst_first,
        [tails_ptr, heads_ptr, costs_ptr, neg_thresh]
        CC_HOST_DEVICE (const int i) {
            return costs_ptr[i] < neg_thresh && tails_ptr[i] < heads_ptr[i];
        });

    // Build positive subgraph in CSR format.
    Graph<VectorType> pos_graph = G.filter(pos_thresh, FLT_MAX);
    if (pos_graph.num_directed_edges() == 0)
        return {std::move(all_v1), std::move(all_v2), std::move(all_v3)};

    VectorType<int> pos_offsets = pos_graph.compute_node_offsets();
    const VectorType<int>& pos_heads = pos_graph.get_heads();
    const VectorType<float>& pos_costs = pos_graph.get_costs();

    if (verbose)
        std::cout << num_rep << " repulsive edges, " << pos_graph.num_edges() << " positive edges\n";

    // Find triangles from 3-cycles.
    {
        auto [v1, v2, v3, str] = find_triangles<VectorType>(
            rep_tails, rep_heads, pos_offsets, pos_heads, pos_costs, rep_costs,
            remaining_raw());
        if (verbose)
            std::cout << "3-cycles: found " << v1.size() << " triangles\n";
        append(all_v1, v1); append(all_v2, v2); append(all_v3, v3);
        append_f(all_strength, str);
    }

    // Find triangles from 4-cycles.
    if (max_cycle_length >= 4)
    {
        auto [v1, v2, v3, str] = find_quadrangles<VectorType>(
            rep_tails, rep_heads, pos_offsets, pos_heads, pos_costs, rep_costs,
            remaining_raw());
        if (verbose)
            std::cout << "4-cycles: found " << v1.size() << " triangles\n";
        append(all_v1, v1); append(all_v2, v2); append(all_v3, v3);
        append_f(all_strength, str);
    }

    // Find triangles from 5-cycles.
    if (max_cycle_length >= 5)
    {
        auto [v1, v2, v3, str] = find_pentagons<VectorType>(
            rep_tails, rep_heads, pos_offsets, pos_heads, pos_costs, rep_costs,
            remaining_raw());
        if (verbose)
            std::cout << "5-cycles: found " << v1.size() << " triangles\n";
        append(all_v1, v1); append(all_v2, v2); append(all_v3, v3);
        append_f(all_strength, str);
    }

    deduplicate_triangles<VectorType>(all_v1, all_v2, all_v3, all_strength);
    if (verbose)
        std::cout << "After dedup: " << all_v1.size() << " triangles\n";

    return {std::move(all_v1), std::move(all_v2), std::move(all_v3)};
}

// Explicit instantiation declarations.
extern template
std::tuple<thrust::host_vector<int>, thrust::host_vector<int>, thrust::host_vector<int>>
conflicted_cycles<thrust::host_vector>(
    const Graph<thrust::host_vector>&, int, float, bool, long long);

extern template
std::tuple<thrust::device_vector<int>, thrust::device_vector<int>, thrust::device_vector<int>>
conflicted_cycles<thrust::device_vector>(
    const Graph<thrust::device_vector>&, int, float, bool, long long);
