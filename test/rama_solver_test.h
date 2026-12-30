#pragma once

#include "rama_solver.h"
#include "random_graph.h"
#include "test.h"
#include <algorithm>
#include <chrono>
#include <type_traits>
#include <vector>
#include <set>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

template<template<typename> class VectorType>
void test_solver_conflicted_triangle()
{
    //       +2
    //   +-----------------------+
    //   v                       |
    // +---+  +3   +---+  -10  +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // Strong repulsive edge (1,2,-10) dominates: cutting it gives obj -8.
    // Expected partition: {0,1}, {2}
    std::vector<int> tails = {0, 0, 1};
    std::vector<int> heads = {1, 2, 2};
    std::vector<float> costs = {3.0f, 2.0f, -10.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());

    multicut_solver_options opts("P");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(G, opts);

    test(node_mapping.size() == 3, "mapping size should be 3");
    // Repulsive edge endpoints must be separated
    test(node_mapping[1] != node_mapping[2],
         "repulsive edge (1,2): nodes 1 and 2 should be in different clusters");
}

template<template<typename> class VectorType>
void test_solver_all_positive()
{
    //       +3
    //   +-----------------------+
    //   v                       |
    // +---+  +1   +---+  +2   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // No repulsive edges => everything contracts to 1 cluster
    std::vector<int> tails = {0, 1, 0};
    std::vector<int> heads = {1, 2, 2};
    std::vector<float> costs = {1.0f, 2.0f, 3.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());

    multicut_solver_options opts("P");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(G, opts);

    test(node_mapping.size() == 3, "mapping size should be 3");
    test(node_mapping[0] == node_mapping[1] && node_mapping[1] == node_mapping[2],
         "all-positive: all nodes should be in same cluster");
}

template<template<typename> class VectorType>
void test_solver_random_graph()
{
    RandomGraph rg = generate_random_graph(30, 0.3, 42);
    if (rg.tails.empty())
        return;

    Graph<VectorType> G(rg.num_nodes,
                        rg.tails.begin(), rg.tails.end(),
                        rg.heads.begin(), rg.heads.end(),
                        rg.costs.begin(), rg.costs.end());

    multicut_solver_options opts("PD");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(G, opts);

    const int n = rg.num_nodes;
    std::vector<int> m(n);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    test(m.size() == (size_t)n, "mapping size should equal num_nodes");

    // Labels should be contiguous [0, num_components)
    int max_label = *std::max_element(m.begin(), m.end());
    int min_label = *std::min_element(m.begin(), m.end());
    test(min_label == 0, "min label should be 0");

    std::set<int> unique_labels(m.begin(), m.end());
    int num_components = unique_labels.size();
    test(max_label == num_components - 1, "labels should be contiguous");

    // Compute objective value
    double obj = 0;
    for (size_t e = 0; e < rg.tails.size(); e++)
    {
        if (m[rg.tails[e]] != m[rg.heads[e]])
            obj += rg.costs[e];
    }

    // Lower bound should be <= objective
    test(lb <= obj + 1e-4,
         "lower bound should be <= objective");
}

template<template<typename> class VectorType>
void test_solver_dual_only()
{
    RandomGraph rg = generate_random_graph(20, 0.3, 123);
    if (rg.tails.empty())
        return;

    Graph<VectorType> G(rg.num_nodes,
                        rg.tails.begin(), rg.tails.end(),
                        rg.heads.begin(), rg.heads.end(),
                        rg.costs.begin(), rg.costs.end());

    multicut_solver_options opts("D");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(G, opts);

    // D mode returns empty node_mapping
    test(node_mapping.size() == 0, "dual-only mode should return empty mapping");
    // LB should be finite
    test(std::isfinite(lb), "lower bound should be finite");
}

template<template<typename> class VectorType>
void test_solver_pdhg()
{
    // Lower bound on plain multicut: valid against the solution, not below the trivial bound.
    for (unsigned seed = 0; seed < 5; ++seed)
    {
        RandomGraph rg = generate_random_graph(30, 0.3, 100 + seed);
        if (rg.tails.empty())
            continue;
        auto objective = [&](const VectorType<int>& mapping) {
            std::vector<int> m(rg.num_nodes);
            thrust::copy(mapping.begin(), mapping.end(), m.begin());
            double obj = 0;
            for (size_t e = 0; e < rg.tails.size(); e++)
                if (m[rg.tails[e]] != m[rg.heads[e]])
                    obj += rg.costs[e];
            return obj;
        };
        double trivial = 0;
        for (const float c : rg.costs) trivial += std::min(c, 0.0f);

        Graph<VectorType> G(rg.num_nodes, rg.tails.begin(), rg.tails.end(),
                            rg.heads.begin(), rg.heads.end(), rg.costs.begin(), rg.costs.end());
        multicut_solver_options opts("PD");
        opts.verbose = false;
        auto [node_mapping, lb, timeline] = rama_solver<VectorType>(G, opts);
        test(lb <= objective(node_mapping) + 1e-4, "pdhg lower bound should be <= objective");
        test(lb >= trivial - 1e-4, "pdhg lower bound should be >= the trivial bound");
    }
}

template<template<typename> class VectorType>
void test_solver_pdhg_primal_cycles()
{
    // Ring of 8 nodes, seven attractive edges (+1) and one repulsive edge (-5): optimum -4. The cycle
    // is longer than the cycle search goes, so only the primal cycle separation finds its inequality.
    std::vector<int> i, j;
    std::vector<float> c;
    for (int k = 0; k < 8; ++k)
    {
        i.push_back(k);
        j.push_back((k + 1) % 8);
        c.push_back(k < 7 ? 1.0f : -5.0f);
    }
    for (const int len : {0, 16})
    {
        Graph<VectorType> G(8, i.begin(), i.end(), j.begin(), j.end(), c.begin(), c.end());
        multicut_solver_options opts("D");
        opts.verbose = false;
        opts.pdhg_primal_cycles = len;
        opts.num_dual_itr_lb = 1000;   // converged on this LP
        auto [node_mapping, lb, timeline] = rama_solver<VectorType>(G, opts);
        test(lb <= -4.0 + 1e-3, "pdhg primal cycles: lower bound must not exceed the optimum");
        if (len == 0)
            test(lb <= -5.0 + 1e-3, "pdhg without primal cycles: the 8-cycle is not separated");
        else
            test(lb >= -4.0 - 1e-2, "pdhg primal cycles: the bound should reach the optimum");
    }
    for (const int max_dist : {0, 7, 6})
    {   // band stars alone: the star from an endpoint of the repulsive edge over the ring implies its cycle inequality
        // (the path has 7 hops: not found with max_dist 6)
        Graph<VectorType> G(8, i.begin(), i.end(), j.begin(), j.end(), c.begin(), c.end());
        multicut_solver_options opts("D");
        opts.verbose = false;
        opts.pdhg_primal_cycles = 0;
        opts.pdhg_band_slack = 0;
        opts.pdhg_band_max_dist = max_dist;
        opts.num_dual_itr_lb = 1000;
        auto [node_mapping, lb, timeline] = rama_solver<VectorType>(G, opts);
        test(lb <= -4.0 + 1e-3, "pdhg band stars: lower bound must not exceed the optimum");
        if (max_dist == 6)
            test(lb <= -5.0 + 1e-3, "pdhg band stars: the 8-cycle is longer than max_dist");
        else
            test(lb >= -4.0 - 1e-2, "pdhg band stars: the bound should reach the optimum");
    }
}

// The contraction mapping computed through the host interface is the one of the host backend.
template<template<typename> class VectorType>
void test_host_contraction_mapping()
{
    RandomGraph rg = generate_random_graph(60, 0.15, 7);
    Graph<VectorType> G(rg.num_nodes,
                        rg.tails.begin(), rg.tails.end(),
                        rg.heads.begin(), rg.heads.end(),
                        rg.costs.begin(), rg.costs.end());

    for (const int bisect_after : {0, 1, 20})
    {
        std::vector<int> host_mapping;
        int host_remaining;
        std::tie(host_mapping, host_remaining) = host_find_contraction_mapping(
            rama_solver_detail::to_host_arrays(G), host_graph_arrays(), bisect_after, 0);
        test(host_mapping.size() == (size_t)rg.num_nodes, "host mapping size should equal num_nodes");

        // Bitwise agreement is only promised on the same backend.
        if (!std::is_same<VectorType<int>, thrust::host_vector<int>>::value)
            continue;
        VectorType<int> mapping;
        int remaining;
        std::tie(mapping, remaining) = find_contraction_mapping<VectorType>(G, Graph<VectorType>(), false, bisect_after);
        test(remaining == host_remaining, "host interface: number of remaining MST edges differs");
        test(std::equal(host_mapping.begin(), host_mapping.end(), mapping.begin()),
             "host interface: contraction mapping differs");
    }
}

// A contraction loop whose last levels are handed over to the host gives the mapping of the loop that runs through.
template<template<typename> class VectorType>
void test_contraction_loop_host_tail(const RandomGraph& rg, const bool with_dual)
{
    const bool is_lifted = !rg.lifted_tails.empty();
    multicut_solver_options opts("PD");
    opts.verbose = false;
    const auto run = [&](const bool hand_over) {
        Graph<VectorType> base_G(rg.num_nodes,
                                 rg.tails.begin(), rg.tails.end(),
                                 rg.heads.begin(), rg.heads.end(),
                                 rg.costs.begin(), rg.costs.end());
        Graph<VectorType> lifted_G;
        if (is_lifted)
            lifted_G = Graph<VectorType>(rg.num_nodes,
                                         rg.lifted_tails.begin(), rg.lifted_tails.end(),
                                         rg.lifted_heads.begin(), rg.lifted_heads.end(),
                                         rg.lifted_costs.begin(), rg.lifted_costs.end());
        // The size of the input as limit: the hand-over happens after the first contraction.
        const long long limit = hand_over
            ? (long long)(base_G.num_directed_edges() + lifted_G.num_directed_edges()) : 0;
        std::vector<std::vector<int>> timeline;
        const VectorType<int> mapping = rama_solver_detail::contraction_loop<VectorType>(
            base_G, lifted_G, opts, with_dual, is_lifted, timeline, std::chrono::steady_clock::now(), nullptr,
            false, -1, limit);
        // The loop leaves empty graphs behind when it hands over.
        test(!hand_over || base_G.num_nodes() == 0, "host tail: the hand-over should happen");
        return std::vector<int>(mapping.begin(), mapping.end());
    };
    const std::vector<int> through = run(false);
    const std::vector<int> handed_over = run(true);
    test(through.size() == (size_t)rg.num_nodes && handed_over.size() == through.size(),
         "host tail: mapping size should equal num_nodes");
    test(*std::max_element(through.begin(), through.end()) + 1 < rg.num_nodes,
         "host tail: the loop should contract");
    // Bitwise agreement is only promised on the same backend.
    if (std::is_same<VectorType<int>, thrust::host_vector<int>>::value)
        test(through == handed_over, "host tail: mapping differs from the loop that runs through");
}

template<template<typename> class VectorType>
void run_all_rama_solver_tests()
{
    test_host_contraction_mapping<VectorType>();
    std::cout << "test_host_contraction_mapping passed\n";

    for (const bool with_dual : {false, true})
        for (const unsigned seed : {3u, 11u, 42u})
            test_contraction_loop_host_tail<VectorType>(generate_random_graph(80, 0.1, seed), with_dual);
    std::cout << "test_contraction_loop_host_tail passed\n";

    test_solver_conflicted_triangle<VectorType>();
    std::cout << "test_solver_conflicted_triangle passed\n";

    test_solver_all_positive<VectorType>();
    std::cout << "test_solver_all_positive passed\n";

    test_solver_random_graph<VectorType>();
    std::cout << "test_solver_random_graph passed\n";

    test_solver_dual_only<VectorType>();
    std::cout << "test_solver_dual_only passed\n";

    test_solver_pdhg<VectorType>();
    std::cout << "test_solver_pdhg passed\n";

    test_solver_pdhg_primal_cycles<VectorType>();
    std::cout << "test_solver_pdhg_primal_cycles passed\n";

    std::cout << "All rama_solver tests passed!\n";
}