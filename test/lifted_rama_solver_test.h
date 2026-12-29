#pragma once

#include "rama_solver.h"
#include "random_graph.h"
#include "test.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <type_traits>
#include <vector>
#include <set>
#include <cmath>
#include <iostream>

// Lower bound of the D preset (several rounds of separation).
template<template<typename> class VectorType>
double lifted_dual_bound(const std::vector<int>& base_tails, const std::vector<int>& base_heads,
                         const std::vector<float>& base_costs,
                         const std::vector<int>& lifted_tails, const std::vector<int>& lifted_heads,
                         const std::vector<float>& lifted_costs)
{
    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());
    Graph<VectorType> lifted_G(lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());
    multicut_solver_options opts("D");
    opts.verbose = false;
    return std::get<1>(rama_solver<VectorType>(base_G, lifted_G, opts));
}

template<template<typename> class VectorType>
void test_lifted_path_with_repulsive_lifted_edge()
{
    //       -10 (lifted)
    //   .........................
    //   :                       v
    // +---+  +3   +---+  +3   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // Strong repulsive lifted edge wants 0 and 2 separated.
    // Cutting one base edge costs +3, cutting lifted gains -10.
    // Optimal: cut one base edge, obj = -7.
    std::vector<int> base_tails = {0, 1};
    std::vector<int> base_heads = {1, 2};
    std::vector<float> base_costs = {3.0f, 3.0f};

    std::vector<int> lifted_tails = {0};
    std::vector<int> lifted_heads = {2};
    std::vector<float> lifted_costs = {-10.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());
    Graph<VectorType> lifted_G(lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    multicut_solver_options opts("PD");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(base_G, lifted_G, opts);

    test(node_mapping.size() == 3, "mapping size should be 3");

    std::vector<int> m(3);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    // No cut factors should fire (lifted edge is repulsive, all base edges positive).
    // Verify by comparing LB against standard solver on the union graph.
    {
        std::vector<int> ut = {0, 0, 1}, uh = {1, 2, 2};
        std::vector<float> uc = {3.0f, -10.0f, 3.0f};
        Graph<VectorType> union_G(ut.begin(), ut.end(), uh.begin(), uh.end(), uc.begin(), uc.end());
        auto [std_mapping, std_lb, std_tl] = rama_solver<VectorType>(union_G, opts);
        test(std::abs(lb - std_lb) < 1e-4,
             "no cut factors: lifted LB should equal standard LB");
    }

    // Nodes 0 and 2 must be separated (repulsive lifted edge dominates)
    test(m[0] != m[2], "repulsive lifted edge (0,2): nodes 0 and 2 should be in different clusters");

    // Compute objective
    double obj = 0;
    for (size_t e = 0; e < base_tails.size(); ++e)
        if (m[base_tails[e]] != m[base_heads[e]])
            obj += base_costs[e];
    for (size_t e = 0; e < lifted_tails.size(); ++e)
        if (m[lifted_tails[e]] != m[lifted_heads[e]])
            obj += lifted_costs[e];

    test(std::abs(obj - (-7.0)) < 1e-4, "optimal objective should be -7");
}

template<template<typename> class VectorType>
void test_lifted_attractive_prevents_cuts()
{
    //       +20 (lifted)
    //   .........................
    //   :                       v
    // +---+  -5   +---+  -5   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // Repulsive base edges want to separate, but cutting any base edge
    // always separates 0 and 2 (path graph), incurring +20 lifted cost.
    // Optimal: no cuts, obj = 0.
    //
    // The cut factor (1 base edge + lifted edge) tightens the LP bound
    // from -10 to -5. The solver may not reach the true optimum because
    // each Karger min-cut involves only one of the two base edges, so the
    // primal heuristic can only make one base edge positive at a time.
    std::vector<int> base_tails = {0, 1};
    std::vector<int> base_heads = {1, 2};
    std::vector<float> base_costs = {-5.0f, -5.0f};

    std::vector<int> lifted_tails = {0};
    std::vector<int> lifted_heads = {2};
    std::vector<float> lifted_costs = {20.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());
    Graph<VectorType> lifted_G(lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    multicut_solver_options opts("PD");
    opts.num_outer_itr_dual = 5;
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(base_G, lifted_G, opts);

    test(node_mapping.size() == 3, "mapping size should be 3");

    std::vector<int> m(3);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    // Cut factors make one base edge positive, contraction merges those nodes.
    // The remaining base+lifted edges sum to +15, so the second contraction
    // merges everything. Optimal: all nodes together, obj = 0.
    test(m[0] == m[1] && m[1] == m[2],
         "attractive lifted edge should keep all nodes together");

    double obj = 0;
    for (size_t e = 0; e < base_tails.size(); ++e)
        if (m[base_tails[e]] != m[base_heads[e]])
            obj += base_costs[e];
    for (size_t e = 0; e < lifted_tails.size(); ++e)
        if (m[lifted_tails[e]] != m[lifted_heads[e]])
            obj += lifted_costs[e];

    test(std::abs(obj) < 1e-4, "optimal objective should be 0");
    test(std::abs(lb) < 1e-4, "lower bound should be 0");
}

template<template<typename> class VectorType>
void test_lifted_4node_attractive_prevents_cuts()
{
    //       +25 (lifted)
    //   .........................
    //   :                       v
    // +---+  -5   +---+  -5   +---+  -5   +---+
    // | 0 | ----> | 1 | ----> | 2 | ----> | 3 |
    // +---+       +---+       +---+       +---+
    //   ^   -5                              |
    //   +-----------------------------------+
    //
    // Base: 4-cycle (0,1), (1,2), (2,3), (0,3), all costs -5.
    // Lifted: diagonal (0,2) = +25.
    // Two triangles in the union graph: (0,1,2) and (0,2,3).
    //
    // Without lifted: optimal separates all nodes, obj = -20.
    // With lifted: separating 0 from 2 costs +25, so the solver
    // keeps 0 and 2 together. Optimal: {0,1,2}|{3} or {0,2,3}|{1},
    // obj = -10.
    std::vector<int> base_tails = {0, 1, 2, 0};
    std::vector<int> base_heads = {1, 2, 3, 3};
    std::vector<float> base_costs = {-5.0f, -5.0f, -5.0f, -5.0f};

    std::vector<int> lifted_tails = {0};
    std::vector<int> lifted_heads = {2};
    std::vector<float> lifted_costs = {25.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());
    Graph<VectorType> lifted_G(lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    multicut_solver_options opts("PD");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(base_G, lifted_G, opts);

    test(node_mapping.size() == 4, "4node: mapping size should be 4");

    std::vector<int> m(4);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    // Attractive lifted edge should keep 0 and 2 in the same cluster
    test(m[0] == m[2],
         "4node: attractive lifted edge (0,2) should keep nodes 0 and 2 together");

    // The mapping must correspond to one of the two optimal partitions:
    //   {0,1,2}|{3}: m[0]==m[1]==m[2], m[3] different
    //   {0,2,3}|{1}: m[0]==m[2]==m[3], m[1] different
    const bool is_opt1 = (m[0] == m[1]) && (m[1] == m[2]) && (m[2] != m[3]);
    const bool is_opt2 = (m[0] == m[2]) && (m[2] == m[3]) && (m[0] != m[1]);
    test(is_opt1 || is_opt2, "4node: mapping should be {0,1,2}|{3} or {0,2,3}|{1}");

    double obj = 0;
    for (size_t e = 0; e < base_tails.size(); ++e)
        if (m[base_tails[e]] != m[base_heads[e]])
            obj += base_costs[e];
    for (size_t e = 0; e < lifted_tails.size(); ++e)
        if (m[lifted_tails[e]] != m[lifted_heads[e]])
            obj += lifted_costs[e];

    test(std::abs(obj - (-10.0)) < 1e-4, "4node: optimal objective should be -10 but is " + std::to_string(obj));
    test(lb <= -10.0 + 1e-2, "4node: lower bound above the optimum: " + std::to_string(lb));
    // One round leaves the bound of PD between the cycle bound (-20) and the optimum; several rounds reach it.
    const double d_lb = lifted_dual_bound<VectorType>(base_tails, base_heads, base_costs,
                                                      lifted_tails, lifted_heads, lifted_costs);
    test(std::abs(d_lb - (-10.0)) < 1e-2, "4node: D lower bound should be -10 but is " + std::to_string(d_lb));
}

template<template<typename> class VectorType>
void test_lifted_6node_two_lifted_edges()
{
    //   0 .............. +50 (lifted) .............. 4
    //   :                   +---+                   :
    //   :             -5  / | 2 | \  -5             :
    //   :               /   +---+   \               :
    // +---+  -5   +---+                 +---+  -5   +---+
    // | 0 | ----> | 1 |                 | 4 | ----> | 5 |
    // +---+       +---+                 +---+       +---+
    //               :     \   +---+   /                :
    //               :   -5  \ | 3 | /  -5              :
    //               :         +---+                    :
    //               :......... +50 (lifted) ...........:
    //
    // Base: (0,1), (1,2), (1,3), (2,4), (3,4), (4,5), all costs -5.
    // Lifted: (0,4) = +50, (1,5) = +50.
    //
    // Strong lifted edges keep 0 with 4 and 1 with 5.
    // Nodes 2 and 3 can each be isolated (2 edges each) without
    // separating any lifted pair. Optimal: isolate one of {2} or {3},
    // e.g. {0,1,3,4,5}|{2} or {0,1,2,4,5}|{3}, obj = -10.
    std::vector<int> base_tails = {0, 1, 1, 2, 3, 4};
    std::vector<int> base_heads = {1, 2, 3, 4, 4, 5};
    std::vector<float> base_costs = {-5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f};

    std::vector<int> lifted_tails = {0, 1};
    std::vector<int> lifted_heads = {4, 5};
    std::vector<float> lifted_costs = {50.0f, 50.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());
    Graph<VectorType> lifted_G(lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    multicut_solver_options opts("PD");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(base_G, lifted_G, opts);

    test(node_mapping.size() == 6, "6node: mapping size should be 6");

    std::vector<int> m(6);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    // Lifted edges should keep their endpoints together
    test(m[0] == m[4],
         "6node: lifted edge (0,4) should keep nodes 0 and 4 together");
    test(m[1] == m[5],
         "6node: lifted edge (1,5) should keep nodes 1 and 5 together");

    double obj = 0;
    for (size_t e = 0; e < base_tails.size(); ++e)
        if (m[base_tails[e]] != m[base_heads[e]])
            obj += base_costs[e];
    for (size_t e = 0; e < lifted_tails.size(); ++e)
        if (m[lifted_tails[e]] != m[lifted_heads[e]])
            obj += lifted_costs[e];

    test(std::abs(obj - (-10.0)) < 1e-4, "6node: optimal objective should be -10");
    test(lb <= -10.0 + 1e-2, "6node: lower bound above the optimum: " + std::to_string(lb));
    const double d_lb = lifted_dual_bound<VectorType>(base_tails, base_heads, base_costs,
                                                      lifted_tails, lifted_heads, lifted_costs);
    test(std::abs(d_lb - (-10.0)) < 1e-2, "6node: D lower bound should be -10 but is " + std::to_string(d_lb));
}

template<template<typename> class VectorType>
void test_lifted_random_graph()
{
    const int n = 30;
    RandomGraph rg = generate_random_graph(n, 0.3, 42);
    if (rg.tails.empty())
        return;

    // Build a set of base edges for fast lookup
    std::set<std::pair<int,int>> base_edge_set;
    for (size_t e = 0; e < rg.tails.size(); ++e)
        base_edge_set.insert({rg.tails[e], rg.heads[e]});

    // Generate lifted edges between non-adjacent node pairs
    std::mt19937 lift_rng(99);
    std::uniform_real_distribution<float> cost_dist(-1.0f, 1.0f);
    std::vector<int> lifted_tails, lifted_heads;
    std::vector<float> lifted_costs;
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            if (base_edge_set.count({i, j}) == 0)
            {
                if (std::uniform_real_distribution<double>(0.0, 1.0)(lift_rng) < 0.1)
                {
                    lifted_tails.push_back(i);
                    lifted_heads.push_back(j);
                    lifted_costs.push_back(cost_dist(lift_rng));
                }
            }
        }
    }

    Graph<VectorType> base_G(rg.num_nodes,
                             rg.tails.begin(), rg.tails.end(),
                             rg.heads.begin(), rg.heads.end(),
                             rg.costs.begin(), rg.costs.end());

    Graph<VectorType> lifted_G;
    if (!lifted_tails.empty())
        lifted_G = Graph<VectorType>(n,
                                     lifted_tails.begin(), lifted_tails.end(),
                                     lifted_heads.begin(), lifted_heads.end(),
                                     lifted_costs.begin(), lifted_costs.end());

    multicut_solver_options opts("PD");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(base_G, lifted_G, opts);

    std::vector<int> m(n);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    test(m.size() == (size_t)n, "mapping size should equal num_nodes");

    // Compute objective
    double obj = 0;
    for (size_t e = 0; e < rg.tails.size(); ++e)
        if (m[rg.tails[e]] != m[rg.heads[e]])
            obj += rg.costs[e];
    for (size_t e = 0; e < lifted_tails.size(); ++e)
        if (m[lifted_tails[e]] != m[lifted_heads[e]])
            obj += lifted_costs[e];

    test(lb <= obj + 1e-4, "lower bound should be <= objective");
}

template<template<typename> class VectorType>
void test_lifted_empty_equals_standard()
{
    //       +2
    //   +------------------------+
    //   v                        |
    // +---+  +3   +---+  -10   +---+
    // | 0 | ----> | 1 | -----> | 2 |
    // +---+       +---+        +---+
    //
    // Same graph as the standard conflicted triangle test.
    // With empty lifted graph, should produce the same partition.
    std::vector<int> tails = {0, 0, 1};
    std::vector<int> heads = {1, 2, 2};
    std::vector<float> costs = {3.0f, 2.0f, -10.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());
    Graph<VectorType> empty_lifted;

    multicut_solver_options opts("P");
    opts.verbose = false;

    VectorType<int> node_mapping;
    double lb;
    std::vector<std::vector<int>> timeline;
    std::tie(node_mapping, lb, timeline) = rama_solver<VectorType>(G, empty_lifted, opts);

    test(node_mapping.size() == 3, "mapping size should be 3");

    std::vector<int> m(3);
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());

    // Repulsive edge endpoints must be separated (same as standard test)
    test(m[1] != m[2],
         "empty lifted: repulsive edge (1,2) should separate nodes 1 and 2");
}

template<template<typename> class VectorType>
double lifted_objective(const VectorType<int>& node_mapping, const RandomGraph& g)
{
    std::vector<int> m(node_mapping.size());
    thrust::copy(node_mapping.begin(), node_mapping.end(), m.begin());
    double obj = 0;
    for (size_t e = 0; e < g.tails.size(); ++e)
        if (m[g.tails[e]] != m[g.heads[e]])
            obj += g.costs[e];
    for (size_t e = 0; e < g.lifted_tails.size(); ++e)
        if (m[g.lifted_tails[e]] != m[g.lifted_heads[e]])
            obj += g.lifted_costs[e];
    return obj;
}

template<template<typename> class VectorType>
void test_lifted_local_search()
{
    // Path 0 - 1 - 2 with a strong repulsive lifted edge (0,2), see
    // test_lifted_path_with_repulsive_lifted_edge. PD alone may stop at
    // -4 (all separate); local search must reach the optimum -7.
    RandomGraph path;
    path.num_nodes = 3;
    path.tails = {0, 1}; path.heads = {1, 2}; path.costs = {3.0f, 3.0f};
    path.lifted_tails = {0}; path.lifted_heads = {2}; path.lifted_costs = {-10.0f};
    {
        Graph<VectorType> base_G(path.tails.begin(), path.tails.end(), path.heads.begin(),
                                 path.heads.end(), path.costs.begin(), path.costs.end());
        Graph<VectorType> lifted_G(path.lifted_tails.begin(), path.lifted_tails.end(),
                                   path.lifted_heads.begin(), path.lifted_heads.end(),
                                   path.lifted_costs.begin(), path.lifted_costs.end());
        multicut_solver_options opts("PD");
        opts.verbose = false;
        opts.local_search_cycles = 5;
        auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
        test(std::abs(lifted_objective<VectorType>(node_mapping, path) - (-7.0)) < 1e-4,
             "local search should reach the optimum -7");
    }

    // Random lifted instances: local search never increases the energy and
    // keeps the bound below the energy (connectivity is validated by the solver).
    for (unsigned seed = 0; seed < 5; ++seed)
    {
        RandomGraph g = generate_random_graph(40, 0.15, 0.2, seed);
        std::set<std::pair<int,int>> base_edges;
        for (size_t e = 0; e < g.tails.size(); ++e)
            base_edges.insert({g.tails[e], g.heads[e]});
        RandomGraph h = g;
        h.lifted_tails.clear(); h.lifted_heads.clear(); h.lifted_costs.clear();
        for (size_t e = 0; e < g.lifted_tails.size(); ++e)
            if (!base_edges.count({g.lifted_tails[e], g.lifted_heads[e]}))
            {
                h.lifted_tails.push_back(g.lifted_tails[e]);
                h.lifted_heads.push_back(g.lifted_heads[e]);
                h.lifted_costs.push_back(g.lifted_costs[e]);
            }
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;

        double objs[2], lbs[2];
        for (int variant = 0; variant < 2; ++variant)
        {
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("PD");
            opts.verbose = false;
            if (variant == 1)
            {
                opts.local_search_cycles = 5;
                opts.local_search_multilevel = true;
            }
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            objs[variant] = lifted_objective<VectorType>(node_mapping, h);
            lbs[variant] = lb;
        }
        test(objs[1] <= objs[0] + 1e-4, "local search must not increase the energy");
        test(lbs[1] <= objs[1] + 1e-4, "lower bound should be <= objective after refinement");
    }
}

// Optimum of a small lifted instance by enumerating all partitions into clusters that are
// connected in the base graph.
inline double brute_force_lifted_optimum(const RandomGraph& g)
{
    const int n = g.num_nodes;
    std::vector<std::vector<int>> adj(n);
    for (size_t e = 0; e < g.tails.size(); ++e)
    {
        adj[g.tails[e]].push_back(g.heads[e]);
        adj[g.heads[e]].push_back(g.tails[e]);
    }
    std::vector<int> label(n, 0);
    double best = 1e30;
    std::function<void(int, int)> rec = [&](int v, int num_labels) {
        if (v == n)
        {
            // every cluster must be connected in the base graph
            std::vector<int> seen(n, 0);
            int components = 0;
            for (int s = 0; s < n; ++s)
            {
                if (seen[s]) continue;
                ++components;
                std::vector<int> stack = {s};
                seen[s] = 1;
                while (!stack.empty())
                {
                    const int a = stack.back(); stack.pop_back();
                    for (int b : adj[a])
                        if (!seen[b] && label[b] == label[a]) { seen[b] = 1; stack.push_back(b); }
                }
            }
            if (components != num_labels)
                return;
            double obj = 0;
            for (size_t e = 0; e < g.tails.size(); ++e)
                if (label[g.tails[e]] != label[g.heads[e]]) obj += g.costs[e];
            for (size_t e = 0; e < g.lifted_tails.size(); ++e)
                if (label[g.lifted_tails[e]] != label[g.lifted_heads[e]]) obj += g.lifted_costs[e];
            best = std::min(best, obj);
            return;
        }
        for (int l = 0; l <= num_labels; ++l)
        {
            label[v] = l;
            rec(v + 1, std::max(num_labels, l + 1));
        }
    };
    rec(0, 0);
    return best;
}

template<template<typename> class VectorType>
void test_lifted_separators()
{
    // Lifted separator inequalities must keep the bound valid (lb <= optimum) and not loosen it.
    for (unsigned seed = 0; seed < 8; ++seed)
    {
        RandomGraph g = generate_random_graph(8, 0.35, 0.5, seed);
        std::set<std::pair<int,int>> base_edges;
        for (size_t e = 0; e < g.tails.size(); ++e)
            base_edges.insert({g.tails[e], g.heads[e]});
        RandomGraph h = g;
        h.lifted_tails.clear(); h.lifted_heads.clear(); h.lifted_costs.clear();
        for (size_t e = 0; e < g.lifted_tails.size(); ++e)
            if (!base_edges.count({g.lifted_tails[e], g.lifted_heads[e]}))
            {
                h.lifted_tails.push_back(g.lifted_tails[e]);
                h.lifted_heads.push_back(g.lifted_heads[e]);
                h.lifted_costs.push_back(g.lifted_costs[e]);
            }
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;
        const double opt = brute_force_lifted_optimum(h);

        double lb_plain = 0.0;
        for (const int separators : {0, 1, 2, 3})
        {
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("D");
            opts.verbose = false;
            opts.pdhg_separators = separators;
            opts.pdhg_separator_radius = 3;
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            test(lb <= opt + 1e-3, "separators: lower bound must not exceed the optimum");
            if (separators == 0)
                lb_plain = lb;
            else
                test(lb >= lb_plain - 1e-2 * (1.0 + std::abs(lb_plain)), "separators: bound looser than without them");
        }
    }
}

template<template<typename> class VectorType>
void test_lifted_two_partitions()
{
    // Lifted 2-partition inequalities must keep the bound valid (lb <= optimum) and not loosen it, alone and with
    // the separators.
    for (unsigned seed = 0; seed < 8; ++seed)
    {
        RandomGraph g = generate_random_graph(8, 0.35, 0.6, seed + 100);
        std::set<std::pair<int,int>> base_edges;
        for (size_t e = 0; e < g.tails.size(); ++e)
            base_edges.insert({g.tails[e], g.heads[e]});
        RandomGraph h = g;
        h.lifted_tails.clear(); h.lifted_heads.clear(); h.lifted_costs.clear();
        for (size_t e = 0; e < g.lifted_tails.size(); ++e)
            if (!base_edges.count({g.lifted_tails[e], g.lifted_heads[e]}))
            {
                h.lifted_tails.push_back(g.lifted_tails[e]);
                h.lifted_heads.push_back(g.lifted_heads[e]);
                h.lifted_costs.push_back(g.lifted_costs[e]);
            }
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;
        const double opt = brute_force_lifted_optimum(h);

        double lb_plain = 0.0;
        for (const auto [separators, two_partitions] : {std::pair<int,int>{0, 0}, {0, 3}, {0, 4}, {0, 5}, {3, 5}})
        {
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("D");
            opts.verbose = false;
            opts.pdhg_separators = separators;
            opts.pdhg_separator_radius = 3;
            opts.pdhg_two_partitions = two_partitions;
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            test(lb <= opt + 1e-3, "2-partitions: lower bound must not exceed the optimum");
            if (two_partitions == 0)
                lb_plain = lb;
            else
                test(lb >= lb_plain - 1e-2 * (1.0 + std::abs(lb_plain)), "2-partitions: bound looser than without them");
        }
    }
}

template<template<typename> class VectorType>
void test_pdhg_dual()
{
    // The PDHG lower bound must be valid (lb <= optimum <= obj) and must not be worse than the trivial bound
    // (sum of negative costs).
    for (unsigned seed = 0; seed < 8; ++seed)
    {
        RandomGraph g = generate_random_graph(8, 0.35, 0.5, seed);
        std::set<std::pair<int,int>> base_edges;
        for (size_t e = 0; e < g.tails.size(); ++e)
            base_edges.insert({g.tails[e], g.heads[e]});
        RandomGraph h = g;
        h.lifted_tails.clear(); h.lifted_heads.clear(); h.lifted_costs.clear();
        for (size_t e = 0; e < g.lifted_tails.size(); ++e)
            if (!base_edges.count({g.lifted_tails[e], g.lifted_heads[e]}))
            {
                h.lifted_tails.push_back(g.lifted_tails[e]);
                h.lifted_heads.push_back(g.lifted_heads[e]);
                h.lifted_costs.push_back(g.lifted_costs[e]);
            }
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;
        const double opt = brute_force_lifted_optimum(h);
        double trivial = 0.0;
        for (const float c : h.costs) trivial += std::min(c, 0.0f);
        for (const float c : h.lifted_costs) trivial += std::min(c, 0.0f);

        {   // PD
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("PD");
            opts.verbose = false;
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            const double obj = lifted_objective<VectorType>(node_mapping, h);
            test(lb <= opt + 1e-3, "pdhg: lower bound must not exceed the optimum");
            test(lb >= trivial - 1e-3, "pdhg: lower bound below the trivial bound");
            test(obj >= opt - 1e-3, "pdhg: objective below the optimum");
        }
        {   // several separation rounds with primal cycles
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("D");
            opts.verbose = false;
            opts.pdhg_primal_cycles = 8;
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            test(lb <= opt + 1e-3, "pdhg primal cycles: lower bound must not exceed the optimum");
            test(lb >= trivial - 1e-3, "pdhg primal cycles: lower bound below the trivial bound");
        }
        for (const int variant : {0, 1, 2, 3})
        {   // band stars (with pruning of inactive hidden triangles): slack 0, slack 2, max dist, sparse
            Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                     h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
            Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                       h.lifted_heads.begin(), h.lifted_heads.end(),
                                       h.lifted_costs.begin(), h.lifted_costs.end());
            multicut_solver_options opts("D");
            opts.verbose = false;
            opts.pdhg_primal_cycles = 8;
            opts.pdhg_band_slack = variant == 0 ? 0 : 2;
            if (variant == 2)
                opts.pdhg_band_max_dist = 3;
            if (variant == 3)
                opts.pdhg_band_sparse = 2;
            auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
            test(lb <= opt + 1e-3, "pdhg band stars: lower bound must not exceed the optimum");
            test(lb >= trivial - 1e-3, "pdhg band stars: lower bound below the trivial bound");
        }
    }
}

template<template<typename> class VectorType>
void test_pdhg_factor_rows_dedup()
{
    // Path 0 - 1 - 2 (base) with lifted edge (0, 2): one cut factor B = {01, 12}, L = {02}. Adding the
    // same factor again (as the separation does when the dual did not change) must not add rows.
    std::vector<int> bi = {0, 1}, bj = {1, 2}, li = {0}, lj = {2};
    std::vector<float> bc = {-1.0f, -1.0f}, lc = {2.0f};
    Graph<VectorType> base_G(3, bi.begin(), bi.end(), bj.begin(), bj.end(), bc.begin(), bc.end());
    Graph<VectorType> lifted_G(3, li.begin(), li.end(), lj.begin(), lj.end(), lc.begin(), lc.end());
    Graph<VectorType> union_G = create_union_graph(base_G, lifted_G);
    auto edge_index = [](const Graph<VectorType>& G, const int a, const int b) {
        std::vector<int> t(G.get_tails().size()), h(G.get_heads().size());
        thrust::copy(G.get_tails().begin(), G.get_tails().end(), t.begin());
        thrust::copy(G.get_heads().begin(), G.get_heads().end(), h.begin());
        for (size_t e = 0; e < t.size(); ++e)
            if (t[e] == a && h[e] == b) return (int)e;
        return -1;
    };
    std::vector<int> bo = {0, 2}, be = {edge_index(base_G, 0, 1), edge_index(base_G, 1, 2)};
    std::vector<int> lo = {0, 1}, le = {edge_index(lifted_G, 0, 2)};
    test(be[0] >= 0 && be[1] >= 0 && le[0] >= 0, "pdhg dedup test: edges not found");
    LiftedCutFactors<VectorType> f;
    f.num_factors = 1;
    f.base_offsets = VectorType<int>(bo.begin(), bo.end());
    f.base_edge_idx = VectorType<int>(be.begin(), be.end());
    f.lifted_offsets = VectorType<int>(lo.begin(), lo.end());
    f.lifted_edge_idx = VectorType<int>(le.begin(), le.end());
    pdhg_lp<VectorType> lp;
    lp.init(union_G, 0.03f);
    test(lp.add_factor_rows(f, base_G, lifted_G) == 1, "pdhg: the first factor row must be added");
    test(lp.add_factor_rows(f, base_G, lifted_G) == 0, "pdhg: a known factor row must not be added again");
    test(lp.num_rows() == 1, "pdhg: one row expected");
}

template<template<typename> class VectorType>
void test_pdhg_sleeping_rows()
{
    // Triangle 0 1 2 with a repulsive edge 01 and attractive edges 02, 12: the initial x = (1, 0, 0) violates
    // x_01 <= x_02 + x_12 and satisfies the other two triangle inequalities strictly, which sleep. The LP of the one
    // awake row has the optimum 0 (= the multicut optimum). A sleeping row wakes when x violates it.
    std::vector<int> ti = {0, 0, 1}, tj = {1, 2, 2};
    std::vector<float> tc = {-1.0f, 1.0f, 1.0f};
    Graph<VectorType> G(3, ti.begin(), ti.end(), tj.begin(), tj.end(), tc.begin(), tc.end());
    pdhg_lp<VectorType> lp;
    lp.init(G, 0.03f);
    VectorType<int> v1(1, 0), v2(1, 1), v3(1, 2);
    test(lp.add_triangles(v1, v2, v3) == 1 && lp.num_rows() == 3, "pdhg sleep test: one triangle with three rows expected");
    test(lp.update_sleep() == 2, "pdhg: the two satisfied rows must sleep");
    lp.rebuild();
    test((int)lp.awake.size() == 1 && (int)lp.col_row.size() == 3, "pdhg: one awake row with three entries expected");
    lp.restart();
    double lb = lp.bound_of(lp.y);
    test(std::abs(lb + 1.0) < 1e-6, "pdhg: the trivial bound of the triangle is -1");
    for (int it = 0; it < 200; ++it)
        lp.iterate(it, &lb);
    test(lb <= 1e-4 && lb > -0.05, "pdhg: the bound of the awake row must reach the optimum 0");
    std::vector<float> y(3);
    thrust::copy(lp.y.begin(), lp.y.end(), y.begin());
    test((y[0] > 0.0f) + (y[1] > 0.0f) + (y[2] > 0.0f) == 1, "pdhg: sleeping rows keep y = 0");
    // x = (0, 1, 0) in key order 01, 02, 12 violates x_02 <= x_01 + x_12
    std::vector<float> x = {0.0f, 1.0f, 0.0f};
    thrust::copy(x.begin(), x.end(), lp.x.begin());
    test(lp.update_sleep() == 1, "pdhg: a violated row must wake, the active row must stay awake");
}

template<template<typename> class VectorType>
void test_lifted_fusion()
{
    // Fusion keeps the decomposition of PD among its proposals and returns the best one: on random
    // instances it is never worse than PD, and on small ones never better than the optimum.
    auto without_parallel_lifted = [](const RandomGraph& g) {
        std::set<std::pair<int,int>> base_edges;
        for (size_t e = 0; e < g.tails.size(); ++e)
            base_edges.insert({g.tails[e], g.heads[e]});
        RandomGraph h = g;
        h.lifted_tails.clear(); h.lifted_heads.clear(); h.lifted_costs.clear();
        for (size_t e = 0; e < g.lifted_tails.size(); ++e)
            if (!base_edges.count({g.lifted_tails[e], g.lifted_heads[e]}))
            {
                h.lifted_tails.push_back(g.lifted_tails[e]);
                h.lifted_heads.push_back(g.lifted_heads[e]);
                h.lifted_costs.push_back(g.lifted_costs[e]);
            }
        return h;
    };
    auto solve = [](const RandomGraph& h, const bool fusion, const bool ls, const int field = 0, const int mbo = 0) {
        Graph<VectorType> base_G(h.num_nodes, h.tails.begin(), h.tails.end(),
                                 h.heads.begin(), h.heads.end(), h.costs.begin(), h.costs.end());
        Graph<VectorType> lifted_G(h.num_nodes, h.lifted_tails.begin(), h.lifted_tails.end(),
                                   h.lifted_heads.begin(), h.lifted_heads.end(),
                                   h.lifted_costs.begin(), h.lifted_costs.end());
        multicut_solver_options opts("PD");
        opts.verbose = false;
        if (ls)
            opts.local_search_cycles = 5;
        opts.fusion = fusion;
        opts.fusion_random = 3;
        opts.fusion_field = field;
        opts.fusion_mbo = mbo;
        auto [node_mapping, lb, timeline] = rama_solver<VectorType>(base_G, lifted_G, opts);
        return std::make_pair(lifted_objective<VectorType>(node_mapping, h), lb);
    };
    for (unsigned seed = 0; seed < 6; ++seed)
    {
        RandomGraph h = without_parallel_lifted(generate_random_graph(9, 0.35, 0.5, seed));
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;
        const double opt = brute_force_lifted_optimum(h);
        const double pd = solve(h, false, false).first;
        const auto [seq, lb] = solve(h, true, false);
        test(seq >= opt - 1e-3, "fusion: objective below the optimum");
        test(seq <= pd + 1e-4, "fusion: worse than PD");
        test(lb <= seq + 1e-3, "fusion: lower bound above the objective");
        // the chain of region-perturbed proposals is fused with the main one: never worse than without
        const double field = solve(h, true, false, 3).first;
        test(field >= opt - 1e-3, "fusion field: objective below the optimum");
        test(field <= seq + 1e-4, "fusion field: worse than without the field chain");
        // threshold dynamics proposals are fused with the result: never worse than without
        const double mbo = solve(h, true, false, 0, 3).first;
        test(mbo >= opt - 1e-3, "fusion mbo: objective below the optimum");
        test(mbo <= seq + 1e-4, "fusion mbo: worse than without the threshold dynamics proposals");
    }
    for (unsigned seed = 0; seed < 3; ++seed)
    {
        RandomGraph h = without_parallel_lifted(generate_random_graph(40, 0.15, 0.2, seed));
        if (h.tails.empty() || h.lifted_tails.empty())
            continue;
        const double pd = solve(h, false, true).first;
        test(solve(h, true, true).first <= pd + 1e-4, "fusion: worse than PD with local search");
    }
}

// As test_contraction_loop_host_tail of rama_solver_test.h, with lifted edges.
template<template<typename> class VectorType>
void test_lifted_contraction_loop_host_tail()
{
    multicut_solver_options opts("PD");
    opts.verbose = false;
    for (const bool with_dual : {false, true})
        for (const unsigned seed : {3u, 11u, 42u})
        {
            const RandomGraph rg = generate_random_graph(80, 0.1, 0.05, seed);
            const auto run = [&](const bool hand_over) {
                Graph<VectorType> base_G(rg.num_nodes,
                                         rg.tails.begin(), rg.tails.end(),
                                         rg.heads.begin(), rg.heads.end(),
                                         rg.costs.begin(), rg.costs.end());
                Graph<VectorType> lifted_G(rg.num_nodes,
                                           rg.lifted_tails.begin(), rg.lifted_tails.end(),
                                           rg.lifted_heads.begin(), rg.lifted_heads.end(),
                                           rg.lifted_costs.begin(), rg.lifted_costs.end());
                // The size of the input as limit: the hand-over happens after the first contraction.
                const long long limit = hand_over
                    ? (long long)(base_G.num_directed_edges() + lifted_G.num_directed_edges()) : 0;
                std::vector<std::vector<int>> timeline;
                const VectorType<int> mapping = rama_solver_detail::contraction_loop<VectorType>(
                    base_G, lifted_G, opts, with_dual, true, timeline, std::chrono::steady_clock::now(), nullptr,
                    false, -1, limit);
                // The loop leaves empty graphs behind when it hands over.
                test(!hand_over || base_G.num_nodes() == 0, "host tail: the hand-over should happen");
                return std::vector<int>(mapping.begin(), mapping.end());
            };
            const std::vector<int> through = run(false);
            const std::vector<int> handed_over = run(true);
            test(through.size() == (size_t)rg.num_nodes && handed_over.size() == through.size(),
                 "lifted host tail: mapping size should equal num_nodes");
            test(*std::max_element(through.begin(), through.end()) + 1 < rg.num_nodes,
                 "lifted host tail: the loop should contract");
            // Bitwise agreement is only promised on the same backend.
            if (std::is_same<VectorType<int>, thrust::host_vector<int>>::value)
                test(through == handed_over, "lifted host tail: mapping differs from the loop that runs through");
        }
}

template<template<typename> class VectorType>
void run_all_lifted_rama_solver_tests()
{
    test_lifted_contraction_loop_host_tail<VectorType>();
    std::cout << "test_lifted_contraction_loop_host_tail passed\n";

    test_lifted_fusion<VectorType>();
    std::cout << "test_lifted_fusion passed\n";

    test_lifted_local_search<VectorType>();
    std::cout << "test_lifted_local_search passed\n";

    test_lifted_separators<VectorType>();
    std::cout << "test_lifted_separators passed\n";

    test_lifted_two_partitions<VectorType>();
    std::cout << "test_lifted_two_partitions passed\n";

    test_pdhg_dual<VectorType>();
    std::cout << "test_pdhg_dual passed\n";

    test_pdhg_factor_rows_dedup<VectorType>();
    std::cout << "test_pdhg_factor_rows_dedup passed\n";

    test_pdhg_sleeping_rows<VectorType>();
    std::cout << "test_pdhg_sleeping_rows passed\n";

    test_lifted_path_with_repulsive_lifted_edge<VectorType>();
    std::cout << "test_lifted_path_with_repulsive_lifted_edge passed\n";

    test_lifted_attractive_prevents_cuts<VectorType>();
    std::cout << "test_lifted_attractive_prevents_cuts passed\n";

    test_lifted_4node_attractive_prevents_cuts<VectorType>();
    std::cout << "test_lifted_4node_attractive_prevents_cuts passed\n";

    test_lifted_6node_two_lifted_edges<VectorType>();
    std::cout << "test_lifted_6node_two_lifted_edges passed\n";

    test_lifted_random_graph<VectorType>();
    std::cout << "test_lifted_random_graph passed\n";

    test_lifted_empty_equals_standard<VectorType>();
    std::cout << "test_lifted_empty_equals_standard passed\n";

    std::cout << "All lifted_rama_solver tests passed!\n";
}
