#pragma once

#include "test.h"
#include "graph.h"
#include "lifted_separators.h"
#include "random_graph.h"

#include <thrust/host_vector.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

namespace separators_test {

template<template<typename> class VectorType>
Graph<VectorType> make_graph(const int n, const std::vector<int>& i, const std::vector<int>& j, const std::vector<float>& c)
{
    return Graph<VectorType>(n, VectorType<int>(i.begin(), i.end()), VectorType<int>(j.begin(), j.end()),
                             VectorType<float>(c.begin(), c.end()));
}

// Factors as (lifted pair, charged pairs) on the host.
struct host_factor { int u, v; std::vector<std::pair<int, int>> pairs; };

template<template<typename> class VectorType>
std::vector<host_factor> to_host(const LiftedCutFactors<VectorType>& f, const Graph<VectorType>& X)
{
    thrust::host_vector<int> t(X.get_tails()), h(X.get_heads());
    thrust::host_vector<int> bo(f.base_offsets), bi(f.base_edge_idx), lo(f.lifted_offsets), li(f.lifted_edge_idx);
    std::vector<host_factor> out;
    for (int k = 0; k < f.num_factors; ++k)
    {
        test(lo[k + 1] - lo[k] == 1, "one lifted pair per separator factor");
        host_factor hf{t[li[lo[k]]], h[li[lo[k]]], {}};
        for (int q = bo[k]; q < bo[k + 1]; ++q)
            hf.pairs.push_back({t[bi[q]], h[bi[q]]});
        out.push_back(hf);
    }
    return out;
}

// The charged pairs of a factor must separate u from v in the base graph: a pair with u or v charges its other end
// node (blocks it), any other pair is a base edge (blocks the edge).
inline bool separates(const int n, const std::vector<int>& bi, const std::vector<int>& bj, const host_factor& f)
{
    std::vector<char> node_blocked(n, 0);
    std::vector<std::pair<int, int>> edges_blocked;
    for (auto [a, b] : f.pairs)
    {
        if (a == f.u || a == f.v) node_blocked[b] = 1;
        else if (b == f.u || b == f.v) node_blocked[a] = 1;
        else edges_blocked.push_back({std::min(a, b), std::max(a, b)});
    }
    std::vector<std::vector<int>> adj(n);
    for (size_t e = 0; e < bi.size(); ++e)
    {
        const std::pair<int, int> key{std::min(bi[e], bj[e]), std::max(bi[e], bj[e])};
        if (std::find(edges_blocked.begin(), edges_blocked.end(), key) != edges_blocked.end()) continue;
        adj[bi[e]].push_back(bj[e]);
        adj[bj[e]].push_back(bi[e]);
    }
    std::vector<char> seen(n, 0);
    std::vector<int> stack{f.u};
    seen[f.u] = 1;
    while (!stack.empty())
    {
        const int a = stack.back(); stack.pop_back();
        for (int b : adj[a])
            if (!seen[b] && !node_blocked[b]) { seen[b] = 1; stack.push_back(b); }
    }
    return !seen[f.v];
}

} // namespace separators_test

// Path 3 - 0 - 1 - 2 - 4 with the lifted pair 02 joined and the base edge 01 cut: the rings around 0 ({1, 3}) and 2
// ({1, 4}) contain the joined nodes 3 resp. 4 and are not violated, the window cut {1} (charged with 01) is.
template<template<typename> class VectorType>
void test_window_finds_what_rings_miss()
{
    using namespace separators_test;
    const std::vector<int> bt{0, 1, 0, 2}, bh{1, 2, 3, 4}, lt{0, 1, 2, 0, 1}, lh{2, 3, 3, 4, 4};
    const std::vector<float> bx{1, 0, 0, 0}, lx{0, 1, 0, 0, 1};
    std::vector<int> t(bt), h(bh);
    t.insert(t.end(), lt.begin(), lt.end());
    h.insert(h.end(), lh.begin(), lh.end());
    std::vector<float> x(bx);
    x.insert(x.end(), lx.begin(), lx.end());
    const auto X = make_graph<VectorType>(5, t, h, x);
    const auto B = make_graph<VectorType>(5, bt, bh, std::vector<float>(4, 1.0f));
    const auto L = make_graph<VectorType>(5, lt, lh, std::vector<float>(5, 1.0f));
    const auto hop = compute_hop_pairs(B, 4);
    const auto rings = to_host(find_primal_ring_factors(X, hop, 4, 0.01f, 100, false), X);
    const auto win = to_host(find_window_separator_factors(X, B, L, 0.01f, 100, false), X);
    bool ring02 = false, win02 = false;
    for (const auto& f : rings)
        ring02 |= (f.u == 0 && f.v == 2) || (f.u == 2 && f.v == 0);
    for (const auto& f : win)
        if ((f.u == 0 && f.v == 2) || (f.u == 2 && f.v == 0))
        {
            win02 = true;
            test(f.pairs.size() == 1 && f.pairs[0].first == 0 && f.pairs[0].second == 1, "window cut of 02 is {1} charged with 01");
        }
    test(!ring02, "no violated ring for 02");
    test(win02, "window separator for 02");
    test(!rings.empty(), "violated rings for 23 and 04");
}

// Random base graphs, lifted pairs at hop distance 2 and 3. At a decomposition (x from the clusters) nothing is violated;
// at a random point every returned factor separates its pair and is violated.
template<template<typename> class VectorType>
void test_random_points(const unsigned seed)
{
    using namespace separators_test;
    const RandomGraph g = generate_random_graph(40, 0.08, seed);
    const int n = g.num_nodes;
    const auto B = make_graph<VectorType>(n, g.tails, g.heads, std::vector<float>(g.tails.size(), 1.0f));
    const auto hop = compute_hop_pairs(B, 3);
    thrust::host_vector<long long> hk(hop.keys);
    thrust::host_vector<int> hd(hop.dist);
    std::vector<int> lt, lh;
    for (size_t k = 0; k < hk.size(); ++k)
    {
        const int a = (int)(hk[k] >> 32), b = (int)(hk[k] & 0xffffffffLL);
        if (a < b && hd[k] >= 2) { lt.push_back(a); lh.push_back(b); }
    }
    if (lt.empty()) return;
    const auto L = make_graph<VectorType>(n, lt, lh, std::vector<float>(lt.size(), 1.0f));
    std::vector<int> t(g.tails), h(g.heads);
    t.insert(t.end(), lt.begin(), lt.end());
    h.insert(h.end(), lh.begin(), lh.end());
    std::mt19937 rng(seed);
    // decomposition: components of a random half of the base edges
    std::vector<int> label(n);
    for (int a = 0; a < n; ++a) label[a] = a;
    auto find = [&](int a) { while (label[a] != a) a = label[a] = label[label[a]]; return a; };
    for (size_t e = 0; e < g.tails.size(); ++e)
        if (rng() % 2) label[find(g.tails[e])] = find(g.heads[e]);
    std::vector<float> xd, xr;
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);
    for (size_t e = 0; e < t.size(); ++e)
    {
        xd.push_back(find(t[e]) == find(h[e]) ? 0.0f : 1.0f);
        xr.push_back(unif(rng) < 0.5f ? 0.0f : unif(rng));
    }
    const auto Xd = make_graph<VectorType>(n, t, h, xd);
    test(find_primal_ring_factors(Xd, hop, 3, 1e-3f, 1000, false).num_factors == 0, "no violated ring at a decomposition");
    test(find_window_separator_factors(Xd, B, L, 1e-3f, 1000, false).num_factors == 0, "no violated window separator at a decomposition");
    const auto Xr = make_graph<VectorType>(n, t, h, xr);
    thrust::host_vector<int> xt(Xr.get_tails()), xh(Xr.get_heads());
    thrust::host_vector<float> xc(Xr.get_costs());
    auto xof = [&](int a, int b) {
        for (size_t e = 0; e < xt.size(); ++e) if (xt[e] == a && xh[e] == b) return xc[e];
        return -1.0f;
    };
    for (int kind = 0; kind < 2; ++kind)
    {
        const auto f = kind == 0 ? to_host(find_primal_ring_factors(Xr, hop, 3, 0.01f, 1000, false), Xr)
                                 : to_host(find_window_separator_factors(Xr, B, L, 0.01f, 1000, false), Xr);
        for (const auto& hf : f)
        {
            test(separates(n, g.tails, g.heads, hf), std::string(kind ? "window" : "ring") + " factor separates its pair");
            float rhs = 0.0f;
            for (auto [a, b] : hf.pairs) rhs += 1.0f - xof(a, b);
            test(1.0f - xof(hf.u, hf.v) - rhs >= 0.01f - 1e-4f, std::string(kind ? "window" : "ring") + " factor is violated");
        }
    }
}

template<template<typename> class VectorType>
void run_all_lifted_separators_tests()
{
    test_window_finds_what_rings_miss<VectorType>();
    for (unsigned seed = 1; seed <= 20; ++seed)
        test_random_points<VectorType>(seed);
}
