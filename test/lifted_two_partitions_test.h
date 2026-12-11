#pragma once

#include "test.h"
#include "graph.h"
#include "lifted_two_partitions.h"
#include "random_graph.h"

#include <thrust/host_vector.h>

#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace two_partitions_test {

template<template<typename> class VectorType>
Graph<VectorType> make_graph(const int n, const std::vector<int>& i, const std::vector<int>& j, const std::vector<float>& c)
{
    return Graph<VectorType>(n, VectorType<int>(i.begin(), i.end()), VectorType<int>(j.begin(), j.end()),
                             VectorType<float>(c.begin(), c.end()));
}

struct host_row { std::vector<std::pair<long long, float>> entries; float rhs; };

template<template<typename> class VectorType>
std::vector<host_row> to_host(const LpRows<VectorType>& rows)
{
    thrust::host_vector<long long> keys(rows.keys);
    thrust::host_vector<float> coefs(rows.coefs), rhs(rows.rhs);
    thrust::host_vector<int> sizes(rows.sizes);
    std::vector<host_row> out;
    size_t o = 0;
    for (size_t r = 0; r < sizes.size(); ++r)
    {
        host_row hr{{}, rhs[r]};
        for (int q = 0; q < sizes[r]; ++q, ++o)
            hr.entries.push_back({keys[o], coefs[o]});
        out.push_back(hr);
    }
    test(o == keys.size(), "row sizes must add up to the number of entries");
    return out;
}

inline long long key(const int a, const int b)
{
    return a < b ? ((long long)a << 32) | b : ((long long)b << 32) | a;
}

// left side minus right side of a row at the pair values x (key -> x)
inline float excess(const host_row& r, const std::map<long long, float>& x)
{
    float s = -r.rhs;
    for (auto [k, c] : r.entries) s += c * x.at(k);
    return s;
}

} // namespace two_partitions_test

// Hub 0 with base edges to 1, 2, 3 and the lifted pairs 12, 13, 23: spokes at 1/2 and the rim cut violate the K4
// inequality x12 + x13 + x23 - x01 - x02 - x03 <= 1 by 1/2 (no layer below distance 1).
template<template<typename> class VectorType>
void test_k4_row()
{
    using namespace two_partitions_test;
    const std::vector<int> t{0, 0, 0, 1, 1, 2}, h{1, 2, 3, 2, 3, 3};
    const std::vector<float> x{0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f};
    const auto X = make_graph<VectorType>(4, t, h, x);
    const auto B = make_graph<VectorType>(4, {0, 0, 0}, {1, 2, 3}, {1.0f, 1.0f, 1.0f});
    const auto hop = compute_hop_pairs(B, 3);
    for (const bool rings : {false, true})
    {
        const auto rows = to_host(find_lifted_two_partition_rows(X, rings ? &hop : nullptr, 3, 4, 0.05f, 0.02f, 100, false));
        test(rows.size() == 1, "one K4 row for the hub of the star");
        test(rows[0].entries.size() == 6 && rows[0].rhs == 1.0f, "K4 row: 6 entries, right side 1");
        for (auto [k, c] : rows[0].entries)
            test(c == ((k >> 32) == 0 ? -1.0f : 1.0f), "K4 row: spokes -1, rim +1");
    }
    test(find_lifted_two_partition_rows(X, &hop, 3, 3, 0.05f, 0.02f, 100, false).sizes.size() == 0, "no rows with two rim nodes");
}

// Base tree 0 - 1, 1 - 2, 1 - 3 with the lifted pairs 02, 03, 23: node 1 separates the hub 0 from {2, 3}. With 01 cut,
// 02 and 03 at 1/2 and 23 cut, the row x23 - x02 - x03 + x01 <= 0 is violated by 1.
template<template<typename> class VectorType>
void test_lifted_row()
{
    using namespace two_partitions_test;
    const std::vector<int> t{0, 1, 1, 0, 0, 2}, h{1, 2, 3, 2, 3, 3};
    const std::vector<float> x{1.0f, 0.0f, 0.0f, 0.5f, 0.5f, 1.0f};
    const auto X = make_graph<VectorType>(4, t, h, x);
    const auto B = make_graph<VectorType>(4, {0, 1, 1}, {1, 2, 3}, {1.0f, 1.0f, 1.0f});
    const auto hop = compute_hop_pairs(B, 3);
    const auto rows = to_host(find_lifted_two_partition_rows(X, &hop, 3, 5, 0.05f, 0.02f, 100, false));
    test(rows.size() == 1, "one lifted row");
    std::map<long long, float> expected{{key(2, 3), 1.0f}, {key(0, 2), -1.0f}, {key(0, 3), -1.0f}, {key(0, 1), 1.0f}};
    test(rows[0].entries.size() == 4 && rows[0].rhs == 0.0f, "lifted row: 4 entries, right side 0");
    for (auto [k, c] : rows[0].entries)
        test(expected.count(k) && expected[k] == c, "lifted row: x23 - x02 - x03 + x01");
    test(find_lifted_two_partition_rows<VectorType>(X, nullptr, 3, 5, 0.05f, 0.02f, 100, false).sizes.size() == 0, "no row without layers");
}

// K5 with S = {0, 1}, T = {2, 3, 4}: the six pairs between S and T at 1/2 and all others cut violate the K5 inequality
// x01 + x23 + x24 + x34 - sum_{s in S, t in T} x_st <= 0 by 1 (and the K4 inequalities of both hubs by 1/2).
template<template<typename> class VectorType>
void test_k5_row()
{
    using namespace two_partitions_test;
    std::vector<int> t, h;
    std::vector<float> x;
    for (int a = 0; a < 5; ++a)
        for (int b = a + 1; b < 5; ++b) { t.push_back(a); h.push_back(b); x.push_back(a < 2 && b >= 2 ? 0.5f : 1.0f); }
    const auto X = make_graph<VectorType>(5, t, h, x);
    const auto rows = to_host(find_lifted_two_partition_rows<VectorType>(X, nullptr, 3, 5, 0.05f, 0.02f, 100, false));
    test(rows.size() == 3, "two K4 rows and one K5 row");
    int k5 = 0;
    for (const auto& r : rows)
        if (r.entries.size() == 10)
        {
            ++k5;
            test(r.rhs == 0.0f, "K5 row: right side 0");
            for (auto [k, c] : r.entries)
                test(c == (((k >> 32) < 2 && (k & 0xffffffffLL) >= 2) ? -1.0f : 1.0f), "K5 row: pairs between S and T -1, others +1");
        }
    test(k5 == 1, "one K5 row");
    test(find_lifted_two_partition_rows<VectorType>(X, nullptr, 3, 4, 0.05f, 0.02f, 100, false).sizes.size() == 2, "no K5 row up to K4");
}

// Random base graphs with random extra pairs: every row found at a random fractional point is violated there and
// holds at random decompositions (components of random subsets of the base edges).
template<template<typename> class VectorType>
void test_random_points(const unsigned seed)
{
    using namespace two_partitions_test;
    const RandomGraph g = generate_random_graph(16, 0.15, 0.5, seed);
    const int n = g.num_nodes;
    std::map<long long, float> x;
    std::vector<int> t, h;
    std::vector<float> xv;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);
    auto add = [&](const int a, const int b) {
        if (x.count(key(a, b))) return;
        const float v = unif(rng) < 0.3f ? std::round(unif(rng)) : unif(rng);
        x[key(a, b)] = v; t.push_back(a); h.push_back(b); xv.push_back(v);
    };
    for (size_t e = 0; e < g.tails.size(); ++e) add(g.tails[e], g.heads[e]);
    for (size_t e = 0; e < g.lifted_tails.size(); ++e) add(g.lifted_tails[e], g.lifted_heads[e]);
    if (g.tails.empty()) return;
    const auto X = make_graph<VectorType>(n, t, h, xv);
    const auto B = make_graph<VectorType>(n, g.tails, g.heads, std::vector<float>(g.tails.size(), 1.0f));
    const auto hop = compute_hop_pairs(B, 4);
    std::vector<std::map<long long, float>> decompositions;
    for (int trial = 0; trial < 200; ++trial)
    {
        std::vector<int> label(n);
        for (int a = 0; a < n; ++a) label[a] = a;
        auto find = [&](int a) { while (label[a] != a) a = label[a] = label[label[a]]; return a; };
        const float p = unif(rng);
        for (size_t e = 0; e < g.tails.size(); ++e)
            if (unif(rng) < p) label[find(g.tails[e])] = find(g.heads[e]);
        std::map<long long, float> xd;
        for (const auto& kv : x)
            xd[kv.first] = find((int)(kv.first >> 32)) == find((int)(kv.first & 0xffffffffLL)) ? 0.0f : 1.0f;
        decompositions.push_back(xd);
    }
    for (const int max_clique : {3, 4, 5})
        for (const bool rings : {false, true})
        {
            const auto rows = to_host(find_lifted_two_partition_rows(X, rings ? &hop : nullptr, 4, max_clique, 0.05f, 0.02f, 100000, false));
            for (const auto& r : rows)
            {
                test(excess(r, x) >= 0.02f - 1e-4f, "2-partition row is violated at the point it was separated on");
                for (const auto& xd : decompositions)
                    test(excess(r, xd) <= 1e-4f, "2-partition row holds at a decomposition");
            }
            if (!rings && max_clique == 3)
                test(rows.empty(), "rows with two rim nodes need a layer");
        }
}

template<template<typename> class VectorType>
void run_all_lifted_two_partitions_tests()
{
    test_k4_row<VectorType>();
    test_lifted_row<VectorType>();
    test_k5_row<VectorType>();
    for (unsigned seed = 1; seed <= 30; ++seed)
        test_random_points<VectorType>(seed);
}
