#pragma once

#include "edge_contractions.h"
#include "test.h"
#include "random_graph.h"
#include <vector>
#include <set>
#include <map>
#include <numeric>
#include <algorithm>

template<template<typename> class VectorType>
void test_conflicted_triangle()
{
    //       +2
    //   +-----------------------+
    //   v                       |
    // +---+  +3   +---+  -1   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // MST of positive = {(0,1,3), (0,2,2)}
    // Repulsive edge (1,2) creates a conflicted cycle
    // Expected: nodes 0,1 stay together; node 2 separates
    //
    // +-----+  -1   +---+
    // | 0,1 | ----> | 2 |
    // +-----+       +---+
    std::vector<int> tails = {0, 0, 1};
    std::vector<int> heads = {1, 2, 2};
    std::vector<float> costs = {3.0f, 2.0f, -1.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, false);

    test(mapping.size() == 3, "mapping size should be 3");
    // Nodes 0 and 1 should be in same component
    test(mapping[0] == mapping[1], "nodes 0 and 1 should be in same component");
    // Node 2 should be separate
    test(mapping[2] != mapping[0], "node 2 should be in different component");
}

template<template<typename> class VectorType>
void test_disconnected_positive_components()
{
    // +---+  +3   +---+  -1   +---+  +2   +---+
    // | 0 | ----> | 1 | ----> | 2 | ----> | 3 |
    // +---+       +---+       +---+       +---+
    //
    // Positive MST: {(0,1,3), (2,3,2)} -- two disconnected trees
    // Repulsive edge (1,2) has endpoints in different CCs, removed immediately
    //
    // +-----+     +-----+
    // | 0,1 |     | 2,3 |
    // +-----+     +-----+
    std::vector<int> tails = {0, 2, 1};
    std::vector<int> heads = {1, 3, 2};
    std::vector<float> costs = {3.0f, 2.0f, -1.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, false);

    test(mapping.size() == 4, "mapping size should be 4");
    test(mapping[0] == mapping[1], "nodes 0,1 in same component");
    test(mapping[2] == mapping[3], "nodes 2,3 in same component");
    test(mapping[0] != mapping[2], "components {0,1} and {2,3} should differ");
}

template<template<typename> class VectorType>
void test_all_positive()
{
    //       +3
    //   +-----------------------+
    //   v                       |
    // +---+  +1   +---+  +2   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // No repulsive edges, everything contracts to 1 node
    //
    // +-------+
    // | 0,1,2 |
    // +-------+
    std::vector<int> tails = {0, 1, 0};
    std::vector<int> heads = {1, 2, 2};
    std::vector<float> costs = {1.0f, 2.0f, 3.0f};

    Graph<VectorType> G(tails.begin(), tails.end(),
                        heads.begin(), heads.end(),
                        costs.begin(), costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, false);

    test(mapping.size() == 3, "mapping size should be 3");
    test(mapping[0] == mapping[1] && mapping[1] == mapping[2],
         "all nodes should be in same component");
    test(mst_size > 0, "MST should have edges remaining");
}

// bisect_after < 0: single-argument overload (default), otherwise the BFS stops after bisect_after iterations
// (0 = never) and the bisection cuts the remaining conflicts. frontier_cap > 0: the BFS also stops when a frontier
// would grow beyond frontier_cap entries, followed by overflow_rounds thresholding rounds and the bisection.
template<template<typename> class VectorType>
void check_random_graph(const int num_nodes, const double edge_prob, const unsigned seed, const int bisect_after,
                        const int overflow_rounds = 0, const size_t frontier_cap = 0)
{
    RandomGraph rg = generate_random_graph(num_nodes, edge_prob, seed);
    if (rg.tails.empty())
        return; // degenerate graph

    Graph<VectorType> G(rg.num_nodes,
                        rg.tails.begin(), rg.tails.end(),
                        rg.heads.begin(), rg.heads.end(),
                        rg.costs.begin(), rg.costs.end());

    VectorType<int> mapping;
    int mst_size;
    if (bisect_after < 0)
        std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, false);
    else if (frontier_cap > 0)
        std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, Graph<VectorType>(), false, bisect_after,
                                                                           overflow_rounds, frontier_cap);
    else
        std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, Graph<VectorType>(), false, bisect_after);

    if (mapping.size() == 0)
        return; // no positive edges

    // Copy mapping to host for inspection
    const int n = rg.num_nodes;
    std::vector<int> m(n);
    thrust::copy(mapping.begin(), mapping.end(), m.begin());

    test(m.size() == (size_t)n, "mapping size should equal num_nodes");

    // Labels should be contiguous [0, num_components)
    int max_label = *std::max_element(m.begin(), m.end());
    int min_label = *std::min_element(m.begin(), m.end());
    test(min_label == 0, "min label should be 0");

    std::set<int> unique_labels(m.begin(), m.end());
    int num_components = unique_labels.size();
    test(max_label == num_components - 1, "labels should be contiguous");

    // mst_size is the number of directed (symmetric) surviving MST edges,
    // so single-direction count = mst_size / 2.
    // A forest on n nodes with k edges has n - k components.
    test(mst_size % 2 == 0, "surviving MST edges should be symmetric");
    test(num_components == n - mst_size / 2,
         "num components should equal num_nodes - surviving MST edges");

    // Every repulsive edge must separate its endpoints:
    // the algorithm removes bottleneck MST edges for every conflicted cycle
    for (size_t e = 0; e < rg.tails.size(); e++)
    {
        if (rg.costs[e] < 0)
            test(m[rg.tails[e]] != m[rg.heads[e]],
                 "repulsive edge endpoints should be in different components");
    }

    // Every component must be connected through positive edges.
    // Union-find: only union nodes that share a positive edge AND the same label.
    std::vector<int> uf(n);
    std::iota(uf.begin(), uf.end(), 0);
    auto find = [&uf](int x) {
        while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
        return x;
    };
    for (size_t e = 0; e < rg.tails.size(); e++)
    {
        if (rg.costs[e] > 0 && m[rg.tails[e]] == m[rg.heads[e]])
        {
            int fu = find(rg.tails[e]), fv = find(rg.heads[e]);
            if (fu != fv) uf[fu] = fv;
        }
    }
    // Each mapping label must correspond to exactly one union-find root
    std::map<int, int> label_to_root;
    for (int i = 0; i < n; i++)
    {
        int root = find(i);
        if (label_to_root.count(m[i]) == 0)
            label_to_root[m[i]] = root;
        else
            test(label_to_root[m[i]] == root,
                 "nodes in same component should be connected by positive edges");
    }
}

template<template<typename> class VectorType>
void test_random_graph()
{
    check_random_graph<VectorType>(30, 0.3, 42, -1);
}

// The invariants of the mapping must hold wherever the BFS stops.
template<template<typename> class VectorType>
void test_random_graphs_bisection()
{
    for (const int n : {30, 100, 300})
        for (const double p : {0.02, 0.05, 0.3})
            for (unsigned seed = 0; seed < 3; ++seed)
                for (const int bisect_after : {0, 1, 2, 20})
                    check_random_graph<VectorType>(n, p, 100 * seed + n, bisect_after);
}

// The same invariants when the frontier overflows (tiny caps, so that it happens on the row side in the first
// iteration as well as later on either side), for every number of thresholding rounds after the overflow.
template<template<typename> class VectorType>
void test_random_graphs_frontier_overflow()
{
    for (const int n : {30, 100, 300})
        for (const double p : {0.02, 0.05, 0.3})
            for (unsigned seed = 0; seed < 3; ++seed)
                for (const size_t cap : {1, 3, 8, 32, 200})
                    for (const int rounds : {-1, 0, 1, 3})
                        check_random_graph<VectorType>(n, p, 100 * seed + n + 7, 20, rounds, cap);
}

template<template<typename> class VectorType>
void test_bisection_on_long_path()
{
    // Path 0 - 1 - ... - 63 with cost 10, except (20,21) with 9.5 and (40,41) with 9.6, and the repulsive edges
    // (0,63) and (30,63). No edge is below the threshold of 0.9 * mean, and no two frontiers meet in the first
    // iteration, so with bisect_after = 1 the bisection cuts the cheapest edge on the path of each conflict:
    // (20,21) for (0,63) and (40,41) for (30,63).
    const int n = 64;
    std::vector<int> tails, heads;
    std::vector<float> costs;
    for (int i = 0; i + 1 < n; ++i)
    {
        tails.push_back(i);
        heads.push_back(i + 1);
        costs.push_back(i == 20 ? 9.5f : (i == 40 ? 9.6f : 10.0f));
    }
    tails.push_back(0);  heads.push_back(63); costs.push_back(-1.0f);
    tails.push_back(30); heads.push_back(63); costs.push_back(-1.0f);

    Graph<VectorType> G(tails.begin(), tails.end(), heads.begin(), heads.end(), costs.begin(), costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, Graph<VectorType>(), false, 1);
    std::vector<int> m(n);
    thrust::copy(mapping.begin(), mapping.end(), m.begin());

    test(mst_size == 2 * (n - 3), "two path edges should be cut");
    for (int i = 0; i + 1 < n; ++i)
        test((m[i] != m[i + 1]) == (i == 20 || i == 40), "the path should be cut exactly at the two bottleneck edges");

    // Without a bound the BFS meets on the short conflict first; cutting (40,41) also resolves (0,63).
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(G, Graph<VectorType>(), false, 0);
    thrust::copy(mapping.begin(), mapping.end(), m.begin());
    test(mst_size == 2 * (n - 2), "one path edge should be cut");
    for (int i = 0; i + 1 < n; ++i)
        test((m[i] != m[i + 1]) == (i == 40), "the path should be cut exactly at (40,41)");
}

template<template<typename> class VectorType>
void test_negative_lifted_edge_prevents_merge()
{
    // All-positive base triangle: nodes 0,1,2 would normally all merge.
    //
    //       +2
    //   +-----------------------+
    //   v                       |
    // +---+  +3   +---+  +1   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // Add a negative lifted edge (0,2) with cost -5.
    // This should prevent nodes 0 and 2 from being merged.
    //
    //   0 ......................... 2    (lifted, -5)
    //
    // Expected: node 0 and 2 in different components.
    std::vector<int> base_tails = {0, 1, 0};
    std::vector<int> base_heads = {1, 2, 2};
    std::vector<float> base_costs = {3.0f, 1.0f, 2.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());

    std::vector<int> lifted_tails = {0};
    std::vector<int> lifted_heads = {2};
    std::vector<float> lifted_costs = {-5.0f};

    Graph<VectorType> lifted_G(3,
                               lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(base_G, lifted_G, false);

    test(mapping.size() == 3, "mapping size should be 3");
    test(mapping[0] != mapping[2], "nodes 0 and 2 should be in different components (negative lifted edge)");
}

template<template<typename> class VectorType>
void test_positive_lifted_edge_ignored()
{
    // Conflicted base triangle: repulsive edge (1,2).
    //
    //       +2
    //   +-----------------------+
    //   v                       |
    // +---+  +3   +---+  -1   +---+
    // | 0 | ----> | 1 | ----> | 2 |
    // +---+       +---+       +---+
    //
    // Add a positive lifted edge (0,2) with cost +10.
    // Positive lifted edges should be ignored — same result as without lifted graph.
    //
    // Expected: nodes 0,1 in same component; node 2 separate.
    std::vector<int> base_tails = {0, 0, 1};
    std::vector<int> base_heads = {1, 2, 2};
    std::vector<float> base_costs = {3.0f, 2.0f, -1.0f};

    Graph<VectorType> base_G(base_tails.begin(), base_tails.end(),
                             base_heads.begin(), base_heads.end(),
                             base_costs.begin(), base_costs.end());

    std::vector<int> lifted_tails = {0};
    std::vector<int> lifted_heads = {2};
    std::vector<float> lifted_costs = {10.0f};

    Graph<VectorType> lifted_G(3,
                               lifted_tails.begin(), lifted_tails.end(),
                               lifted_heads.begin(), lifted_heads.end(),
                               lifted_costs.begin(), lifted_costs.end());

    VectorType<int> mapping;
    int mst_size;
    std::tie(mapping, mst_size) = find_contraction_mapping<VectorType>(base_G, lifted_G, false);

    test(mapping.size() == 3, "mapping size should be 3");
    test(mapping[0] == mapping[1], "nodes 0 and 1 should be in same component");
    test(mapping[2] != mapping[0], "node 2 should be in different component");
}

template<template<typename> class VectorType>
void run_all_edge_contractions_tests()
{
    test_conflicted_triangle<VectorType>();
    std::cout << "test_conflicted_triangle passed\n";

    test_disconnected_positive_components<VectorType>();
    std::cout << "test_disconnected_positive_components passed\n";

    test_all_positive<VectorType>();
    std::cout << "test_all_positive passed\n";

    test_random_graph<VectorType>();
    std::cout << "test_random_graph passed\n";

    test_random_graphs_bisection<VectorType>();
    std::cout << "test_random_graphs_bisection passed\n";

    test_random_graphs_frontier_overflow<VectorType>();
    std::cout << "test_random_graphs_frontier_overflow passed\n";

    test_bisection_on_long_path<VectorType>();
    std::cout << "test_bisection_on_long_path passed\n";

    test_negative_lifted_edge_prevents_merge<VectorType>();
    std::cout << "test_negative_lifted_edge_prevents_merge passed\n";

    test_positive_lifted_edge_ignored<VectorType>();
    std::cout << "test_positive_lifted_edge_ignored passed\n";

    std::cout << "All edge_contractions tests passed!\n";
}
