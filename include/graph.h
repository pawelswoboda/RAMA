#pragma once

#include <cassert>
#include <algorithm>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/extrema.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>
#include <thrust/generate.h>
#include <thrust/copy.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#include <thrust/for_each.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/remove.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scatter.h>
#include <thrust/scan.h>
#include <thrust/count.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/merge.h>
#include <thrust/iterator/transform_iterator.h>
#include <iostream>

// Portable host/device annotation for functors.
// When compiled with nvcc (__CUDACC__), expands to __host__ __device__.
// When compiled with a standard C++ compiler, expands to nothing.
#ifdef __CUDACC__
#define GRAPH_HOST_DEVICE __host__ __device__
#else
#define GRAPH_HOST_DEVICE
#endif

namespace graph_detail {

// Edges are sorted by one packed 64-bit key (tail << 32 | head) instead of the pair (tail, head): thrust sorts a
// primitive key with a radix sort, a tuple key with a slower comparison sort. The order is the same, since node
// ids are non-negative ints.
GRAPH_HOST_DEVICE inline long long pack_edge(const int tail, const int head) {
    return ((long long)tail << 32) | (long long)(unsigned int)head;
}
GRAPH_HOST_DEVICE inline int packed_tail(const long long k) { return (int)(k >> 32); }
GRAPH_HOST_DEVICE inline int packed_head(const long long k) { return (int)(k & 0xffffffffLL); }

struct pack_edge_func {
    GRAPH_HOST_DEVICE
    long long operator()(const thrust::tuple<int,int>& t) const { return pack_edge(thrust::get<0>(t), thrust::get<1>(t)); }
};

struct unpack_edge_func {
    GRAPH_HOST_DEVICE
    thrust::tuple<int,int> operator()(const long long k) const { return thrust::make_tuple(packed_tail(k), packed_head(k)); }
};

// (key of (tail, head), cost) -> (key of (head, tail), cost)
struct mirror_edge_func {
    GRAPH_HOST_DEVICE
    thrust::tuple<long long,float> operator()(const thrust::tuple<long long,float>& t) const {
        const long long k = thrust::get<0>(t);
        return thrust::make_tuple(pack_edge(packed_head(k), packed_tail(k)), thrust::get<1>(t));
    }
};

struct is_not_packed_self_loop {
    GRAPH_HOST_DEVICE
    bool operator()(const thrust::tuple<long long,float>& t) const {
        return packed_tail(thrust::get<0>(t)) != packed_head(thrust::get<0>(t));
    }
};

// Directed edge (tail, head, cost) -> (key of the mapped edge with the smaller endpoint first, cost)
struct map_and_pack_edge_func {
    const int* node_mapping;
    GRAPH_HOST_DEVICE
    thrust::tuple<long long,float> operator()(const thrust::tuple<int,int,float>& t) const {
        const int a = node_mapping[thrust::get<0>(t)];
        const int b = node_mapping[thrust::get<1>(t)];
        return thrust::make_tuple(a <= b ? pack_edge(a, b) : pack_edge(b, a), thrust::get<2>(t));
    }
};

struct is_forward_edge {
    GRAPH_HOST_DEVICE
    bool operator()(const thrust::tuple<int,int,float>& t) const { return thrust::get<0>(t) < thrust::get<1>(t); }
};

} // namespace graph_detail

// Templatized graph class that stores symmetric edges (i->j and j->i).
// VectorType can be thrust::device_vector or thrust::host_vector.
template<template<typename> class VectorType>
class Graph {
public:
    Graph() {}

    // Constructor from iterators
    template<typename TAIL_ITERATOR, typename HEAD_ITERATOR, typename COST_ITERATOR>
    Graph(const int num_nodes,
          TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
          HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end,
          COST_ITERATOR cost_begin, COST_ITERATOR cost_end,
          const bool is_sorted = false, const bool is_symmetric = false);

    // Constructor without explicit num_nodes - infers from data
    template<typename TAIL_ITERATOR, typename HEAD_ITERATOR, typename COST_ITERATOR>
    Graph(TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
          HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end,
          COST_ITERATOR cost_begin, COST_ITERATOR cost_end,
          const bool is_sorted = false, const bool is_symmetric = false);

    // Move constructor from vectors
    Graph(VectorType<int>&& tails, VectorType<int>&& heads,
          VectorType<float>&& costs, const bool is_sorted = false,
          const bool is_symmetric = false);

    Graph(const int num_nodes,
          VectorType<int>&& tails, VectorType<int>&& heads,
          VectorType<float>&& costs, const bool is_sorted = false,
          const bool is_symmetric = false);

    // Accessors
    size_t num_nodes() const { return num_nodes_; }
    size_t num_edges() const { return costs_.size() / 2; }
    size_t num_directed_edges() const { return costs_.size(); }

    // Data statistics
    float sum() const;
    float min() const;
    float max() const;

    // Graph operations
    void remove_self_loops();
    VectorType<float> self_loop_costs() const;
    VectorType<int> compute_node_offsets() const;
    Graph<VectorType> contract(const VectorType<int>& node_mapping) const;

    // Data access
    const int* get_tails_ptr() const { return thrust::raw_pointer_cast(tails_.data()); }
    const int* get_heads_ptr() const { return thrust::raw_pointer_cast(heads_.data()); }
    const float* get_costs_ptr() const { return thrust::raw_pointer_cast(costs_.data()); }
    float* get_writeable_costs_ptr() { return thrust::raw_pointer_cast(costs_.data()); }

    const VectorType<int>& get_tails() const { return tails_; }
    const VectorType<int>& get_heads() const { return heads_; }
    const VectorType<float>& get_costs() const { return costs_; }

    // Graph from one orientation per edge, given as packed keys (tail << 32 | head with tail <= head) that are
    // sorted and unique: the reverse edges are sorted (radix sort of the keys) and merged in, instead of sorting
    // both orientations together as the generic constructor does. Same result as the generic constructor.
    static Graph<VectorType> from_sorted_forward_keys(const int num_nodes, VectorType<long long>&& keys,
                                                      VectorType<float>&& costs);

    // Return filtered subgraph with costs in [lb, ub]
    Graph<VectorType> filter(const float lb, const float ub) const;

    // Check that no edge appears in both orientations.
    template<typename TAIL_ITERATOR, typename HEAD_ITERATOR>
    static bool is_single_orientation(TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
                                      HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end);

    // Check that duplicate (tail,head) pairs exist.
    template<typename TAIL_ITERATOR, typename HEAD_ITERATOR>
    static bool has_duplicate_edges(TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
                                    HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end);

private:
    void init(const bool is_sorted, const bool is_symmetric = false);
    void ensure_symmetric();

    // Helper for sorting COO format
    void coo_sort(VectorType<int>& i, VectorType<int>& j, VectorType<float>& costs);

    int num_nodes_ = 0;
    VectorType<float> costs_;
    VectorType<int> tails_;
    VectorType<int> heads_;
};

// Implementation

template<template<typename> class VectorType>
Graph<VectorType>::Graph(VectorType<int>&& tails, VectorType<int>&& heads,
                         VectorType<float>&& costs, const bool is_sorted,
                         const bool is_symmetric)
    : tails_(std::move(tails)),
      heads_(std::move(heads)),
      costs_(std::move(costs))
{
    init(is_sorted, is_symmetric);
}

template<template<typename> class VectorType>
Graph<VectorType>::Graph(const int num_nodes,
                         VectorType<int>&& tails, VectorType<int>&& heads,
                         VectorType<float>&& costs, const bool is_sorted,
                         const bool is_symmetric)
    : num_nodes_(num_nodes),
      tails_(std::move(tails)),
      heads_(std::move(heads)),
      costs_(std::move(costs))
{
    init(is_sorted, is_symmetric);
}

template<template<typename> class VectorType>
template<typename TAIL_ITERATOR, typename HEAD_ITERATOR, typename COST_ITERATOR>
Graph<VectorType>::Graph(const int num_nodes,
                          TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
                          HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end,
                          COST_ITERATOR cost_begin, COST_ITERATOR cost_end,
                          const bool is_sorted, const bool is_symmetric)
    : num_nodes_(num_nodes),
      tails_(tail_begin, tail_end),
      heads_(head_begin, head_end),
      costs_(cost_begin, cost_end)
{
    init(is_sorted, is_symmetric);
}

template<template<typename> class VectorType>
template<typename TAIL_ITERATOR, typename HEAD_ITERATOR, typename COST_ITERATOR>
Graph<VectorType>::Graph(TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
                          HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end,
                          COST_ITERATOR cost_begin, COST_ITERATOR cost_end,
                          const bool is_sorted, const bool is_symmetric)
    : tails_(tail_begin, tail_end),
      heads_(head_begin, head_end),
      costs_(cost_begin, cost_end)
{
    init(is_sorted, is_symmetric);
}

template<template<typename> class VectorType>
void Graph<VectorType>::coo_sort(VectorType<int>& i, VectorType<int>& j, VectorType<float>& costs)
{
    assert(i.size() == j.size());
    assert(i.size() == costs.size());

    // Keys are unique here up to self-loops stored twice with the same cost, so stability does not matter.
    // The tail and head vectors are released while the keys are sorted, to keep the peak memory low.
    const size_t n = i.size();
    VectorType<long long> keys(n);
    thrust::transform(thrust::make_zip_iterator(thrust::make_tuple(i.begin(), j.begin())),
                      thrust::make_zip_iterator(thrust::make_tuple(i.end(), j.end())),
                      keys.begin(), graph_detail::pack_edge_func());
    VectorType<int>().swap(i);
    VectorType<int>().swap(j);
    thrust::stable_sort_by_key(keys.begin(), keys.end(), costs.begin());
    i.resize(n);
    j.resize(n);
    thrust::transform(keys.begin(), keys.end(),
                      thrust::make_zip_iterator(thrust::make_tuple(i.begin(), j.begin())),
                      graph_detail::unpack_edge_func());
}

// Functor that normalizes an edge (i,j) to (min(i,j), max(i,j))
struct normalize_edge_func {
    GRAPH_HOST_DEVICE
    thrust::tuple<int,int> operator()(const thrust::tuple<int,int>& t) const {
        const int a = thrust::get<0>(t);
        const int b = thrust::get<1>(t);
        return (a <= b) ? thrust::make_tuple(a, b) : thrust::make_tuple(b, a);
    }
};

template<template<typename> class VectorType>
template<typename TAIL_ITERATOR, typename HEAD_ITERATOR>
bool Graph<VectorType>::is_single_orientation(
    TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
    HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end)
{
    const size_t n = std::distance(tail_begin, tail_end);
    assert(n == (size_t)std::distance(head_begin, head_end));
    if (n <= 1)
        return true;

    // Normalize each edge to (min, max) so (i,j) and (j,i) map to the same pair
    VectorType<int> lo(n), hi(n);
    auto edge_begin = thrust::make_zip_iterator(thrust::make_tuple(tail_begin, head_begin));
    auto edge_end   = thrust::make_zip_iterator(thrust::make_tuple(tail_end,   head_end));
    auto norm_begin = thrust::make_zip_iterator(thrust::make_tuple(lo.begin(), hi.begin()));

    thrust::transform(edge_begin, edge_end, norm_begin, normalize_edge_func());

    // Sort the normalized pairs
    auto sort_begin = thrust::make_zip_iterator(thrust::make_tuple(lo.begin(), hi.begin()));
    auto sort_end   = thrust::make_zip_iterator(thrust::make_tuple(lo.end(),   hi.end()));
    thrust::sort(sort_begin, sort_end);

    // If all normalized edges are unique, no edge was provided in both orientations
    auto unique_end = thrust::unique(sort_begin, sort_end);
    size_t num_unique = std::distance(sort_begin, unique_end);

    return num_unique == n;
}

template<template<typename> class VectorType>
template<typename TAIL_ITERATOR, typename HEAD_ITERATOR>
bool Graph<VectorType>::has_duplicate_edges(
    TAIL_ITERATOR tail_begin, TAIL_ITERATOR tail_end,
    HEAD_ITERATOR head_begin, HEAD_ITERATOR head_end)
{
    const size_t n = std::distance(tail_begin, tail_end);
    assert(n == (size_t)std::distance(head_begin, head_end));
    if (n <= 1)
        return false;

    VectorType<int> t(tail_begin, tail_end);
    VectorType<int> h(head_begin, head_end);

    auto sort_begin = thrust::make_zip_iterator(thrust::make_tuple(t.begin(), h.begin()));
    auto sort_end   = thrust::make_zip_iterator(thrust::make_tuple(t.end(),   h.end()));
    thrust::sort(sort_begin, sort_end);

    auto unique_end = thrust::unique(sort_begin, sort_end);
    size_t num_unique = std::distance(sort_begin, unique_end);

    return num_unique != n;
}

template<template<typename> class VectorType>
void Graph<VectorType>::ensure_symmetric()
{
    const size_t nr_edges = costs_.size();

    // Both directions as packed keys, one radix sort. Equal keys are self-loops (stored twice with the same
    // cost), so the result does not depend on the order within equal keys.
    VectorType<long long> keys(2 * nr_edges);
    VectorType<float> costs_symm(2 * nr_edges);
    thrust::transform(thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin())),
                      thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end())),
                      keys.begin(), graph_detail::pack_edge_func());
    thrust::transform(thrust::make_zip_iterator(thrust::make_tuple(heads_.begin(), tails_.begin())),
                      thrust::make_zip_iterator(thrust::make_tuple(heads_.end(), tails_.end())),
                      keys.begin() + nr_edges, graph_detail::pack_edge_func());
    thrust::copy(costs_.begin(), costs_.end(), costs_symm.begin());
    thrust::copy(costs_.begin(), costs_.end(), costs_symm.begin() + nr_edges);
    VectorType<int>().swap(tails_);
    VectorType<int>().swap(heads_);
    costs_ = std::move(costs_symm);

    thrust::stable_sort_by_key(keys.begin(), keys.end(), costs_.begin());
    auto new_end = thrust::unique_by_key(keys.begin(), keys.end(), costs_.begin());
    const size_t new_size = std::distance(keys.begin(), new_end.first);
    costs_.resize(new_size);
    tails_.resize(new_size);
    heads_.resize(new_size);
    thrust::transform(keys.begin(), keys.begin() + new_size,
                      thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin())),
                      graph_detail::unpack_edge_func());
}

template<template<typename> class VectorType>
Graph<VectorType> Graph<VectorType>::from_sorted_forward_keys(const int num_nodes, VectorType<long long>&& keys_in,
                                                              VectorType<float>&& costs_in)
{
    VectorType<long long> keys(std::move(keys_in));
    VectorType<float> costs(std::move(costs_in));
    assert(keys.size() == costs.size());
    // strictly increasing: sorted and unique
    assert(thrust::is_sorted(keys.begin(), keys.end(), thrust::less_equal<long long>()));
    const size_t n = keys.size();

    Graph<VectorType> result;
    result.num_nodes_ = num_nodes;
    if (n == 0)
        return result;

    // Reverse edges, without the self-loops (which are their own reverse). Their keys are distinct, any sort will do.
    VectorType<long long> rev_keys(n);
    VectorType<float> rev_costs(n);
    auto fwd_begin = thrust::make_zip_iterator(thrust::make_tuple(keys.begin(), costs.begin()));
    auto rev_begin = thrust::make_zip_iterator(thrust::make_tuple(rev_keys.begin(), rev_costs.begin()));
    auto mirrored = thrust::make_transform_iterator(fwd_begin, graph_detail::mirror_edge_func());
    auto rev_end = thrust::copy_if(mirrored, mirrored + n, fwd_begin, rev_begin, graph_detail::is_not_packed_self_loop());
    const size_t n_rev = std::distance(rev_begin, rev_end);
    thrust::sort_by_key(rev_keys.begin(), rev_keys.begin() + n_rev, rev_costs.begin());

    // Forward and reverse keys are disjoint: the merge is the sorted symmetric edge list.
    VectorType<long long> all_keys(n + n_rev);
    result.costs_.resize(n + n_rev);
    thrust::merge_by_key(keys.begin(), keys.end(), rev_keys.begin(), rev_keys.begin() + n_rev,
                         costs.begin(), rev_costs.begin(), all_keys.begin(), result.costs_.begin());
    VectorType<long long>().swap(keys);
    VectorType<long long>().swap(rev_keys);
    VectorType<float>().swap(costs);
    VectorType<float>().swap(rev_costs);

    result.tails_.resize(n + n_rev);
    result.heads_.resize(n + n_rev);
    thrust::transform(all_keys.begin(), all_keys.end(),
                      thrust::make_zip_iterator(thrust::make_tuple(result.tails_.begin(), result.heads_.begin())),
                      graph_detail::unpack_edge_func());

    assert(thrust::is_sorted(thrust::make_zip_iterator(thrust::make_tuple(result.tails_.begin(), result.heads_.begin())),
                             thrust::make_zip_iterator(thrust::make_tuple(result.tails_.end(), result.heads_.end()))));
    if (result.num_nodes_ == 0) {
        // tails <= heads in the forward keys, and the keys are sorted by tail first
        result.num_nodes_ = *thrust::max_element(result.heads_.begin(), result.heads_.end()) + 1;
    }
    assert(result.num_nodes_ > *thrust::max_element(result.tails_.begin(), result.tails_.end()));
    assert(result.num_nodes_ > *thrust::max_element(result.heads_.begin(), result.heads_.end()));
    return result;
}

template<template<typename> class VectorType>
void Graph<VectorType>::init(const bool is_sorted, const bool is_symmetric)
{
    assert(tails_.size() == costs_.size());
    assert(heads_.size() == costs_.size());

    assert(!has_duplicate_edges(tails_.begin(), tails_.end(), heads_.begin(), heads_.end()));
    if (!is_symmetric) {
        assert(is_single_orientation(tails_.begin(), tails_.end(), heads_.begin(), heads_.end()));
        ensure_symmetric();   // sorts
    } else if (!is_sorted) {
        coo_sort(tails_, heads_, costs_);
    }
    assert(thrust::is_sorted(thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin())),
                             thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end()))));

    // Compute num_nodes from data if not provided
    if (num_nodes_ == 0) {
        int max_tail = *thrust::max_element(tails_.begin(), tails_.end());
        int max_head = *thrust::max_element(heads_.begin(), heads_.end());
        num_nodes_ = std::max(max_tail, max_head) + 1;
    }
    assert(num_nodes_ > *thrust::max_element(tails_.begin(), tails_.end()));
    assert(num_nodes_ > *thrust::max_element(heads_.begin(), heads_.end()));
}

template<template<typename> class VectorType>
float Graph<VectorType>::sum() const
{
    return thrust::reduce(costs_.begin(), costs_.end(), (float)0.0, thrust::plus<float>());
}

template<template<typename> class VectorType>
float Graph<VectorType>::min() const
{
    return *thrust::min_element(costs_.begin(), costs_.end());
}

template<template<typename> class VectorType>
float Graph<VectorType>::max() const
{
    return *thrust::max_element(costs_.begin(), costs_.end());
}

// Functor for self-loop check
struct is_self_loop {
    GRAPH_HOST_DEVICE
    bool operator()(const thrust::tuple<int, int, float>& t) const {
        return thrust::get<0>(t) == thrust::get<1>(t);
    }
};

template<template<typename> class VectorType>
void Graph<VectorType>::remove_self_loops()
{
    auto begin = thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin(), costs_.begin()));
    auto end = thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end(), costs_.end()));

    auto new_last = thrust::remove_if(begin, end, is_self_loop());
    size_t new_size = std::distance(begin, new_last);
    tails_.resize(new_size);
    heads_.resize(new_size);
    costs_.resize(new_size);
}

// Functor for extracting self-loop costs
struct extract_self_loop_costs {
    float* d;

    GRAPH_HOST_DEVICE
    void operator()(const thrust::tuple<int, int, float>& t) {
        if (thrust::get<0>(t) == thrust::get<1>(t)) {
            const int idx = thrust::get<0>(t);
            d[idx] = thrust::get<2>(t);
        }
    }
};

template<template<typename> class VectorType>
VectorType<float> Graph<VectorType>::self_loop_costs() const
{
    VectorType<float> d(num_nodes_, 0.0);

    auto begin = thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin(), costs_.begin()));
    auto end = thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end(), costs_.end()));

    extract_self_loop_costs func{thrust::raw_pointer_cast(d.data())};
    thrust::for_each(begin, end, func);

    return d;
}

template<template<typename> class VectorType>
VectorType<int> Graph<VectorType>::compute_node_offsets() const
{
    // tails_ is sorted: offsets[v] = number of directed edges with tail < v
    VectorType<int> offsets(num_nodes_ + 1);
    thrust::lower_bound(tails_.begin(), tails_.end(), thrust::make_counting_iterator(0),
                        thrust::make_counting_iterator(num_nodes_ + 1), offsets.begin());
    return offsets;
}

// Functor for range filtering
struct is_in_range_func {
    const float lb;
    const float ub;

    GRAPH_HOST_DEVICE
    bool operator()(const float x) const {
        return x >= lb && x <= ub;
    }

    GRAPH_HOST_DEVICE
    bool operator()(const thrust::tuple<int, int, float>& t) const {
        return operator()(thrust::get<2>(t));
    }
};

template<template<typename> class VectorType>
Graph<VectorType> Graph<VectorType>::filter(const float lb, const float ub) const
{
    assert(lb <= ub || (std::cerr << "filter: lb=" << lb << " > ub=" << ub << "\n", false));

    const size_t new_count = thrust::count_if(costs_.begin(), costs_.end(), is_in_range_func{lb, ub});
    VectorType<int> tails_f(new_count), heads_f(new_count);
    VectorType<float> costs_f(new_count);

    auto first = thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin(), costs_.begin()));
    auto last = thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end(), costs_.end()));
    auto first_f = thrust::make_zip_iterator(thrust::make_tuple(tails_f.begin(), heads_f.begin(), costs_f.begin()));

    thrust::copy_if(first, last, first_f, is_in_range_func{lb, ub});

    Graph<VectorType> result;
    result.num_nodes_ = num_nodes_;
    result.tails_ = std::move(tails_f);
    result.heads_ = std::move(heads_f);
    result.costs_ = std::move(costs_f);
    result.init(true, true);
    return result;
}

template<template<typename> class VectorType>
Graph<VectorType> Graph<VectorType>::contract(const VectorType<int>& node_mapping) const
{
    assert(node_mapping.size() >= num_nodes_);

    // One orientation (tail < head) per undirected edge.
    auto all_begin = thrust::make_zip_iterator(thrust::make_tuple(tails_.begin(), heads_.begin(), costs_.begin()));
    auto all_end = thrust::make_zip_iterator(thrust::make_tuple(tails_.end(), heads_.end(), costs_.end()));

    const size_t num_forward = thrust::count_if(all_begin, all_end, graph_detail::is_forward_edge());
    const int new_num_nodes = *thrust::max_element(node_mapping.begin(), node_mapping.end()) + 1;

    if (num_forward == 0) {
        Graph<VectorType> result;
        result.num_nodes_ = new_num_nodes;
        return result;
    }

    // Packed key of the mapped edge with the smaller endpoint first; some edges become self-loops. The sort is
    // stable, so the costs of one contracted edge are added in their order in this graph.
    VectorType<long long> keys(num_forward);
    VectorType<float> key_costs(num_forward);
    auto mapped = thrust::make_transform_iterator(all_begin,
        graph_detail::map_and_pack_edge_func{thrust::raw_pointer_cast(node_mapping.data())});
    thrust::copy_if(mapped, mapped + tails_.size(), all_begin,
                    thrust::make_zip_iterator(thrust::make_tuple(keys.begin(), key_costs.begin())),
                    graph_detail::is_forward_edge());
    thrust::stable_sort_by_key(keys.begin(), keys.end(), key_costs.begin());

    // Sum the costs of edges with the same mapped endpoints.
    VectorType<long long> out_keys(num_forward);
    VectorType<float> out_costs(num_forward);
    auto new_end = thrust::reduce_by_key(keys.begin(), keys.end(), key_costs.begin(), out_keys.begin(), out_costs.begin());
    const size_t new_size = std::distance(out_costs.begin(), new_end.second);
    out_keys.resize(new_size);
    out_costs.resize(new_size);
    VectorType<long long>().swap(keys);
    VectorType<float>().swap(key_costs);

    // The keys are sorted and unique with tail <= head: add the reverse edges by sort + merge.
    return from_sorted_forward_keys(new_num_nodes, std::move(out_keys), std::move(out_costs));
}

// Explicit instantiation declarations — suppress implicit instantiation of
// non-template member functions. Definitions in src/graph_cpu.cpp and src/graph_gpu.cu.
extern template class Graph<thrust::host_vector>;
extern template class Graph<thrust::device_vector>;

// Type aliases for convenience
using DeviceGraph = Graph<thrust::device_vector>;
using HostGraph = Graph<thrust::host_vector>;
