#pragma once

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/equal.h>
#include <thrust/functional.h>
#include <thrust/copy.h>
#include <thrust/swap.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

#ifdef __CUDACC__
#define CCOMP_HOST_DEVICE __host__ __device__
#else
#define CCOMP_HOST_DEVICE
#endif

namespace connected_components {

// Compute connected components of an undirected graph.
// Input: symmetric COO edges (both directions must be present) and num_nodes.
// Output: vector of size num_nodes where labels[i] = smallest node id of the component of node i.
//
// Algorithm: the nodes form trees by their labels (label = parent, roots have their own id). Every round hooks,
// for every edge between two trees, the larger root below the smaller one, and then flattens all trees by pointer
// jumping. The number of rounds is logarithmic in the number of nodes and does not depend on the diameter of the
// components. (Min-label propagation along the edges needs a number of iterations that grows with the diameter:
// several hundred on the spanning trees of the contraction set search of a 154k node grid, where it took most of
// the time of that search.)
// The hooks of one round are concurrent writes without synchronization: a write only ever replaces a parent by a
// smaller node of the same component, and an edge whose hook was overwritten is found again in the next round, so
// the result does not depend on their order. All thrust calls run on the system of the vectors (the host_vector
// variant is also instantiated in CUDA translation units).
template<template<typename> class VectorType>
VectorType<int> compute_cc(const int num_nodes,
                           const VectorType<int>& tails,
                           const VectorType<int>& heads)
{
    const int m = tails.size();
    VectorType<int> labels(num_nodes);
    thrust::sequence(labels.begin(), labels.end());

    if (num_nodes == 0 || m == 0)
        return labels;

    int* const L = thrust::raw_pointer_cast(labels.data());
    auto e_first = thrust::make_zip_iterator(thrust::make_tuple(tails.begin(), heads.begin()));
    auto e_last = e_first + m;
    // The termination tests set a flag inside the kernels instead of counting (a reduction with its temporary
    // allocation per test). Writing the flag needs no synchronization: every writer stores the same value.
    VectorType<int> flag(1);
    int* const F = thrust::raw_pointer_cast(flag.data());
    while (true)
    {
        // hook the larger root of every edge between two trees below the smaller one
        thrust::for_each(e_first, e_last, [L] CCOMP_HOST_DEVICE (const thrust::tuple<int,int>& e) {
            const int a = L[thrust::get<0>(e)], b = L[thrust::get<1>(e)];
            if (a == b)
                return;
            const int hi = a > b ? a : b, lo = a > b ? b : a;
            if (lo < L[hi])
                L[hi] = lo;
        });
        // pointer jumping until a pass changes no label, i.e. every node points to its root
        do
        {
            flag[0] = 0;
            thrust::for_each(labels.begin(), labels.end(), [L, F] CCOMP_HOST_DEVICE (int& l) {
                const int p = L[l];
                if (p != l) { l = p; F[0] = 1; }
            });
        } while (flag[0] != 0);
        // done when no edge joins two trees
        flag[0] = 0;
        thrust::for_each(e_first, e_last, [L, F] CCOMP_HOST_DEVICE (const thrust::tuple<int,int>& e) {
            if (L[thrust::get<0>(e)] != L[thrust::get<1>(e)]) F[0] = 1; });
        if (flag[0] == 0)
            break;
    }

    return labels;
}

} // namespace connected_components

// Explicit instantiation declarations.
extern template
thrust::host_vector<int>
connected_components::compute_cc<thrust::host_vector>(
    int, const thrust::host_vector<int>&, const thrust::host_vector<int>&);

extern template
thrust::device_vector<int>
connected_components::compute_cc<thrust::device_vector>(
    int, const thrust::device_vector<int>&, const thrust::device_vector<int>&);
