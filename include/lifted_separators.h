#pragma once

#include "graph.h"
#include "lifted_cut_constraints.h"
#include "lifted_ring_factors.h"

#include <iostream>

#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>

// Lifted separator inequalities (off by default, `--pdhg-separators`): if u and v are in the same cluster, the path of
// uncut base edges joining them meets every u-v separator of the base graph inside their cluster. In y = 1 - x
// (joined), for a lifted pair uv, a set A of nodes and a set C of base edges meeting every u-v path,
//     y_uv <= sum_{a in A} min(y_ua, y_av) + sum_{ab in C} y_ab
// (only pairs of the input graph are charged; charging an edge ab with ua, ub, av or bv is never better than charging
// its end node). A = BFS layer of u (ring) and C empty gives the ring factors of lifted_ring_factors.h, A empty the
// lifted cut inequalities. Both functions separate on an LP point: X is the union graph with the costs x (both
// orientations); the returned factors are cut factors whose cut side holds union graph edges (indices into X), i.e.
// rows sum_P x - x_uv <= |P| - 1 (pass X as both graphs to add_factor_rows).

// Rings A = {a : d(u,a) = rho}, 1 <= rho < d(u,v), violated by x: the best rho per orientation of every lifted pair uv
// (rings around u and around v), hop = hop pairs of the base graph up to max_radius. Returns at most max_factors of the
// most violated ones (violation >= min_violation).
template<template<typename> class VectorType>
LiftedCutFactors<VectorType> find_primal_ring_factors(const Graph<VectorType>& X,
                                                           const HopPairs<VectorType>& hop,
                                                           const int max_radius,
                                                           const float min_violation,
                                                           const int max_factors, const bool verbose)
{
    using namespace ring_detail;
    const long long R1 = max_radius + 1;
    const int m = X.num_directed_edges();
    const int* t_ptr = X.get_tails_ptr();
    const int* h_ptr = X.get_heads_ptr();
    const float* x_ptr = X.get_costs_ptr();

    VectorType<long long> gkeys(m);
    VectorType<int> gidx(m);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
        gkeys.begin(), [t_ptr, h_ptr] RING_HOST_DEVICE (int e) { return pair_key(t_ptr[e], h_ptr[e]); });
    thrust::sequence(gidx.begin(), gidx.end());
    thrust::sort_by_key(gkeys.begin(), gkeys.end(), gidx.begin());
    const long long* gk_ptr = thrust::raw_pointer_cast(gkeys.data());
    const int* gi_ptr = thrust::raw_pointer_cast(gidx.data());

    const int P = hop.keys.size();
    const long long* hk_ptr = thrust::raw_pointer_cast(hop.keys.data());
    const int* hd_ptr = thrust::raw_pointer_cast(hop.dist.data());
    VectorType<long long> ring_key(P);
    VectorType<int> ring_node(P);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(P),
        thrust::make_zip_iterator(thrust::make_tuple(ring_key.begin(), ring_node.begin())),
        [hk_ptr, hd_ptr, R1] RING_HOST_DEVICE (int i) {
            return thrust::make_tuple((hk_ptr[i] >> 32) * R1 + hd_ptr[i], (int)(hk_ptr[i] & 0xffffffffLL));
        });
    thrust::sort_by_key(ring_key.begin(), ring_key.end(), ring_node.begin());
    const long long* rk_ptr = thrust::raw_pointer_cast(ring_key.data());
    const int* rn_ptr = thrust::raw_pointer_cast(ring_node.data());

    // best ring per directed edge: violation and rho (0 = none)
    VectorType<float> viol(m);
    VectorType<int> best_rho(m), best_size(m);
    {
        float* vi = thrust::raw_pointer_cast(viol.data());
        int* br = thrust::raw_pointer_cast(best_rho.data());
        int* bs = thrust::raw_pointer_cast(best_size.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [=] RING_HOST_DEVICE (int e) {
                vi[e] = 0.0f; br[e] = 0; bs[e] = 0;
                const float yuv = 1.0f - x_ptr[e];
                if (yuv < min_violation) return;
                const int u = t_ptr[e], v = h_ptr[e];
                const int pos = find_key(hk_ptr, P, pair_key(u, v));
                if (pos < 0 || hd_ptr[pos] < 2) return;
                const int D = hd_ptr[pos];
                int lo = 0, hi = P;
                const long long rkey0 = (long long)u * R1 + 1;
                while (lo < hi) { const int mid = (lo + hi) / 2; if (rk_ptr[mid] < rkey0) lo = mid + 1; else hi = mid; }
                float best = 1e30f;
                int i = lo;
                for (int rho = 1; rho < D; ++rho) {
                    const long long rkey = (long long)u * R1 + rho;
                    float w = 0.0f;
                    int n = 0;
                    for (; i < P && rk_ptr[i] == rkey; ++i, ++n) {
                        const int a = rn_ptr[i];
                        const int p1 = find_key(gk_ptr, m, pair_key(u, a));
                        const int p2 = find_key(gk_ptr, m, pair_key(a, v));
                        float wa = 1.0f;
                        if (p1 >= 0) wa = fminf(wa, 1.0f - x_ptr[gi_ptr[p1]]);
                        if (p2 >= 0) wa = fminf(wa, 1.0f - x_ptr[gi_ptr[p2]]);
                        w += fmaxf(wa, 0.0f);
                    }
                    if (n > 0 && w < best) { best = w; br[e] = rho; bs[e] = n; }
                }
                vi[e] = yuv - best;
            });
    }
    // most violated first
    VectorType<int> sel(m);
    const float* vi_ptr = thrust::raw_pointer_cast(viol.data());
    sel.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), sel.begin(),
        [vi_ptr, min_violation] RING_HOST_DEVICE (int e) { return vi_ptr[e] >= min_violation; }), sel.end());
    const int num_violated = sel.size();
    {
        VectorType<float> sv(sel.size());
        thrust::gather(sel.begin(), sel.end(), viol.begin(), sv.begin());
        thrust::sort_by_key(sv.begin(), sv.end(), sel.begin(), thrust::greater<float>());
    }
    if ((int)sel.size() > max_factors) sel.resize(max_factors);
    const int nf = sel.size();

    LiftedCutFactors<VectorType> factors;
    factors.num_factors = nf;
    if (verbose)
        std::cout << "primal separators: " << num_violated << " violated rings, " << nf << " added\n";
    if (nf == 0)
        return factors;
    factors.base_offsets.resize(nf + 1);
    thrust::gather(sel.begin(), sel.end(), best_size.begin(), factors.base_offsets.begin());
    factors.base_offsets[nf] = 0;
    thrust::exclusive_scan(factors.base_offsets.begin(), factors.base_offsets.end(), factors.base_offsets.begin());
    const int total = factors.base_offsets[nf];
    factors.base_edge_idx.resize(total);
    factors.lifted_offsets.resize(nf + 1);
    thrust::sequence(factors.lifted_offsets.begin(), factors.lifted_offsets.end());
    factors.lifted_edge_idx = sel;
    {
        const int* sl = thrust::raw_pointer_cast(sel.data());
        const int* br = thrust::raw_pointer_cast(best_rho.data());
        const int* bo = thrust::raw_pointer_cast(factors.base_offsets.data());
        int* bi = thrust::raw_pointer_cast(factors.base_edge_idx.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [=] RING_HOST_DEVICE (int f) {
                const int e = sl[f], u = t_ptr[e], v = h_ptr[e];
                const long long rkey = (long long)u * R1 + br[e];
                int lo = 0, hi = P;
                while (lo < hi) { const int mid = (lo + hi) / 2; if (rk_ptr[mid] < rkey) lo = mid + 1; else hi = mid; }
                int out = bo[f];
                for (int i = lo; i < P && rk_ptr[i] == rkey; ++i) {
                    const int a = rn_ptr[i];
                    const int p1 = find_key(gk_ptr, m, pair_key(u, a));
                    const int p2 = find_key(gk_ptr, m, pair_key(a, v));
                    const int e1 = p1 >= 0 ? gi_ptr[p1] : -1, e2 = p2 >= 0 ? gi_ptr[p2] : -1;
                    // the pair with the larger x (smaller y); a node without pairs has charge 1 and is never selected
                    bi[out++] = (e2 >= 0 && (e1 < 0 || x_ptr[e2] > x_ptr[e1])) ? e2 : e1;
                }
            });
    }
    return factors;
}

namespace separator_detail {

using ring_detail::pair_key;
using ring_detail::find_key;

// Scratch memory and graphs of the window max-flows (find_window_separator_factors).
struct window_flow_data {
    const int* xt; const int* xh; const int* xoff; const float* x;  // X: tails, heads (sorted by tail, head), CSR offsets, x
    const int* xin;                                                  // 1 for the pairs of the input (base or lifted edges)
    const int* boff; const int* bh; const int* bx;                   // base graph CSR, X index of every base edge
    const long long* noff; const long long* aoff;                    // scratch offsets per candidate (window nodes, arcs)
    int* wl; int* wch; float* wcap;                                  // window nodes, charged pair, capacity
    int* dist; int* head; int* it; int* q;                           // per split node (2 per window node)
    int* at; int* an; int* ar; float* ac;                            // arcs (pairs: arc k ^ 1 is the reverse of k)
};

// Max flow from u to v (X edge e) in the node-split window graph of candidate c: window = the input neighbours of u and
// v (sorted), plus one node for the rest of the base graph; node capacities min(y_ua, y_av) (u, v, outside: infinite),
// edge capacities y_ab of the base edges. Dinic (BFS levels, blocking flows by depth-first search with current arcs),
// stopped once the flow reaches stop. If out is given, the min cut is written to it (X indices: the charged pair of
// every cut node, every cut base edge).
RING_HOST_DEVICE inline float window_flow(const window_flow_data& d, const int c, const int e, const float stop,
                                          int* out, int* nout, int* out2, int* nout2)
{
    const float eps = 1e-7f;
    const int u = d.xt[e], v = d.xh[e];
    int* wl = d.wl + d.noff[c];
    int* wch = d.wch + d.noff[c];
    float* wcap = d.wcap + d.noff[c];
    int i = d.xoff[u], iend = d.xoff[u + 1], j = d.xoff[v], jend = d.xoff[v + 1], M = 0;
    while (true) {
        while (i < iend && !d.xin[i]) ++i;
        while (j < jend && !d.xin[j]) ++j;
        if (i >= iend && j >= jend) break;
        const int a = i < iend ? d.xh[i] : 0x7fffffff, b = j < jend ? d.xh[j] : 0x7fffffff;
        const int w = a < b ? a : b;
        float cap = 1e30f;
        int ch = -1;
        if (a == w) { const float yy = 1.0f - d.x[i]; if (yy < cap) { cap = yy; ch = i; } ++i; }
        if (b == w) { const float yy = 1.0f - d.x[j]; if (yy < cap) { cap = yy; ch = j; } ++j; }
        if (w == u || w == v) { cap = 1e30f; ch = -1; }
        wl[M] = w; wch[M] = ch; wcap[M] = cap > 0.0f ? cap : 0.0f; ++M;
    }
    const int N1 = M + 1, NN = 2 * N1;
    int* dist = d.dist + 2 * d.noff[c];
    int* head = d.head + 2 * d.noff[c];
    int* it = d.it + 2 * d.noff[c];
    int* q = d.q + 2 * d.noff[c];
    int* at = d.at + d.aoff[c];
    int* an = d.an + d.aoff[c];
    int* ar = d.ar + d.aoff[c];
    float* ac = d.ac + d.aoff[c];
    for (int k = 0; k < NN; ++k) head[k] = -1;
    int A = 0;
    auto add = [&](const int p, const int r, const float cp, const int ref) {
        at[A] = r; ac[A] = cp; ar[A] = ref; an[A] = head[p]; head[p] = A; ++A;
        at[A] = p; ac[A] = 0.0f; ar[A] = ref; an[A] = head[r]; head[r] = A; ++A;
    };
    int lu = -1, lv = -1;
    for (int k = 0; k < M; ++k) {
        if (wl[k] == u) lu = k;
        if (wl[k] == v) lv = k;
        add(k, k + N1, wcap[k], wch[k]);
    }
    add(M, M + N1, 1e30f, -1);
    for (int k = 0; k < M; ++k) {
        const int a = wl[k];
        for (int r = d.boff[a]; r < d.boff[a + 1]; ++r) {
            const int b = d.bh[r];
            int lo = 0, hi = M;
            while (lo < hi) { const int mid = (lo + hi) / 2; if (wl[mid] < b) lo = mid + 1; else hi = mid; }
            const int kb = (lo < M && wl[lo] == b) ? lo : M;
            if (kb < M && kb < k) continue;
            const float yb = fmaxf(0.0f, 1.0f - d.x[d.bx[r]]);
            add(k + N1, kb, yb, d.bx[r]);
            add(kb + N1, k, yb, d.bx[r]);
        }
    }
    if (out) { *nout = 0; *nout2 = 0; }
    if (lu < 0 || lv < 0) return 1e30f;
    const int s = lu + N1, t = lv;
    auto bfs = [&]() {
        for (int k = 0; k < NN; ++k) dist[k] = -1;
        dist[s] = 0; q[0] = s;
        for (int qh = 0, qt = 1; qh < qt; ++qh)
            for (int k = head[q[qh]]; k >= 0; k = an[k])
                if (ac[k] > eps && dist[at[k]] < 0) { dist[at[k]] = dist[q[qh]] + 1; q[qt++] = at[k]; }
    };
    float flow = 0.0f;
    for (int phase = 0; phase < NN && flow < stop; ++phase) {
        bfs();
        if (dist[t] < 0) break;
        for (int k = 0; k < NN; ++k) it[k] = head[k];
        while (flow < stop) {
            // depth-first search along the level graph, arcs of the current path in q[0, top)
            int top = 0, w = s;
            while (w != t) {
                int k = it[w];
                while (k >= 0 && !(ac[k] > eps && dist[at[k]] == dist[w] + 1)) k = an[k];
                it[w] = k;
                if (k >= 0) { q[top++] = k; w = at[k]; continue; }
                dist[w] = -1;   // dead end
                if (top == 0) break;
                w = at[q[--top] ^ 1];
                it[w] = an[it[w]];
            }
            if (w != t) break;
            float f = 1e30f;
            for (int r = 0; r < top; ++r) f = fminf(f, ac[q[r]]);
            for (int r = 0; r < top; ++r) { ac[q[r]] -= f; ac[q[r] ^ 1] += f; }
            flow += f;
        }
    }
    if (out && flow < stop) {
        // the min cut closest to u: arcs leaving the nodes reachable from s in the residual graph
        bfs();
        int n = 0;
        for (int k = 0; k < A; k += 2)
            if (dist[at[k ^ 1]] >= 0 && dist[at[k]] < 0 && ar[k] >= 0)
                out[n++] = ar[k];
        *nout = n;
        // the min cut closest to v: arcs entering the nodes that reach t in the residual graph
        for (int k = 0; k < NN; ++k) dist[k] = -1;
        dist[t] = 0; q[0] = t;
        for (int qh = 0, qt = 1; qh < qt; ++qh)
            for (int k = head[q[qh]]; k >= 0; k = an[k])
                if (ac[k ^ 1] > eps && dist[at[k]] < 0) { dist[at[k]] = dist[q[qh]] + 1; q[qt++] = at[k]; }
        n = 0;
        for (int k = 0; k < A; k += 2)
            if (dist[at[k ^ 1]] < 0 && dist[at[k]] >= 0 && ar[k] >= 0)
                out2[n++] = ar[k];
        *nout2 = n;
    }
    return flow;
}

} // namespace separator_detail

// General separators violated by x: for every lifted pair uv
// (an edge of lifted_G) with y_uv >= min_violation, the most violated one whose separator lies in the window
// W = input neighbours of u and v (the nodes with a pair to u or v; the rest of the base graph is contracted into one node,
// which only restricts the separators): a min cut of the node-split window graph with node capacities min(y_ua, y_av)
// and edge capacities y_ab, by Dinic, one thread per candidate, candidates in chunks of at most max_scratch_arcs arcs.
// At most max_factors of the most violated ones; indices refer to X (costs x).
template<template<typename> class VectorType>
LiftedCutFactors<VectorType> find_window_separator_factors(const Graph<VectorType>& X,
                                                           const Graph<VectorType>& base_G,
                                                           const Graph<VectorType>& lifted_G,
                                                           const float min_violation,
                                                           const int max_factors, const bool verbose,
                                                           const long long max_scratch_arcs = 1LL << 25)
{
    using namespace separator_detail;
    LiftedCutFactors<VectorType> factors;
    const int m = X.num_directed_edges();
    if (m == 0 || base_G.num_directed_edges() == 0 || lifted_G.num_directed_edges() == 0)
        return factors;
    const int* xt = X.get_tails_ptr();
    const int* xh = X.get_heads_ptr();
    const float* x = X.get_costs_ptr();
    const VectorType<int> xoff = X.compute_node_offsets();
    // X keys are sorted (edges sorted by tail, head)
    VectorType<long long> gkeys(m);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), gkeys.begin(),
        [xt, xh] RING_HOST_DEVICE (int e) { return pair_key(xt[e], xh[e]); });
    const long long* gk = thrust::raw_pointer_cast(gkeys.data());
    const int mb = base_G.num_directed_edges();
    const int ml = lifted_G.num_directed_edges();
    const int* bt_ptr = base_G.get_tails_ptr();
    const int* bh_ptr = base_G.get_heads_ptr();
    const int* lt_ptr = lifted_G.get_tails_ptr();
    const int* lh_ptr = lifted_G.get_heads_ptr();
    // input pairs of X (base and lifted graphs are sorted by tail, head: their keys are sorted)
    VectorType<long long> bkeys(mb), lkeys(ml);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(mb), bkeys.begin(),
        [bt_ptr, bh_ptr] RING_HOST_DEVICE (int k) { return pair_key(bt_ptr[k], bh_ptr[k]); });
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ml), lkeys.begin(),
        [lt_ptr, lh_ptr] RING_HOST_DEVICE (int k) { return pair_key(lt_ptr[k], lh_ptr[k]); });
    VectorType<int> xin(m);
    {
        const long long* bk = thrust::raw_pointer_cast(bkeys.data());
        const long long* lk = thrust::raw_pointer_cast(lkeys.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), xin.begin(),
            [=] RING_HOST_DEVICE (int e) { return (find_key(bk, mb, gk[e]) >= 0 || find_key(lk, ml, gk[e]) >= 0) ? 1 : 0; });
    }
    const int* xi_ptr = thrust::raw_pointer_cast(xin.data());
    // base graph CSR with X indices
    const VectorType<int> boff = base_G.compute_node_offsets();
    VectorType<int> bx(mb);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(mb), bx.begin(),
        [=] RING_HOST_DEVICE (int k) { return find_key(gk, m, pair_key(bt_ptr[k], bh_ptr[k])); });
    const int* bo_ptr = thrust::raw_pointer_cast(boff.data());
    // candidates: lifted edges (u < v) of X with y >= min_violation
    VectorType<int> cand(ml);
    {
        VectorType<int> pos(ml);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ml), pos.begin(),
            [=] RING_HOST_DEVICE (int k) {
                if (lt_ptr[k] >= lh_ptr[k]) return -1;
                const int e = find_key(gk, m, pair_key(lt_ptr[k], lh_ptr[k]));
                return (e >= 0 && 1.0f - x[e] >= min_violation) ? e : -1;
            });
        cand.erase(thrust::copy_if(pos.begin(), pos.end(), cand.begin(), [] RING_HOST_DEVICE (int e) { return e >= 0; }), cand.end());
    }
    const int C = cand.size();
    const int* xo_ptr = thrust::raw_pointer_cast(xoff.data());
    const int* ca_ptr = thrust::raw_pointer_cast(cand.data());
    // scratch sizes per candidate: window nodes (+ outside) and arcs (4 per base edge at a window node)
    VectorType<long long> nsz(C + 1, 0), asz(C + 1, 0);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(C),
        thrust::make_zip_iterator(thrust::make_tuple(nsz.begin(), asz.begin())),
        [=] RING_HOST_DEVICE (int c) {
            const int e = ca_ptr[c], u = xt[e], v = xh[e];
            long long nw = 1, deg = 0;
            for (int r = xo_ptr[u]; r < xo_ptr[u + 1]; ++r) if (xi_ptr[r]) { ++nw; deg += bo_ptr[xh[r] + 1] - bo_ptr[xh[r]]; }
            for (int r = xo_ptr[v]; r < xo_ptr[v + 1]; ++r) if (xi_ptr[r]) { ++nw; deg += bo_ptr[xh[r] + 1] - bo_ptr[xh[r]]; }
            return thrust::make_tuple(nw, 2 * nw + 4 * deg);
        });
    thrust::exclusive_scan(nsz.begin(), nsz.end(), nsz.begin());
    thrust::exclusive_scan(asz.begin(), asz.end(), asz.begin());

    auto run_chunks = [&](const VectorType<int>& which, VectorType<float>* flows, VectorType<int>* cut_cnt,
                          VectorType<int>* cut_items, VectorType<long long>* cut_off) {
        const int K = which.size();
        const int* wh_ptr = thrust::raw_pointer_cast(which.data());
        VectorType<long long> nofs(K + 1, 0), aofs(K + 1, 0);
        const long long* ns_ptr = thrust::raw_pointer_cast(nsz.data());
        const long long* as_ptr = thrust::raw_pointer_cast(asz.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(K),
            thrust::make_zip_iterator(thrust::make_tuple(nofs.begin(), aofs.begin())),
            [=] RING_HOST_DEVICE (int k) {
                const int c = wh_ptr[k];
                return thrust::make_tuple(ns_ptr[c + 1] - ns_ptr[c], as_ptr[c + 1] - as_ptr[c]);
            });
        thrust::exclusive_scan(nofs.begin(), nofs.end(), nofs.begin());
        thrust::exclusive_scan(aofs.begin(), aofs.end(), aofs.begin());
        if (cut_off) {
            // two cuts per candidate, each at most window nodes + arcs / 4 items
            cut_off->resize(2 * K + 1);
            const long long* no = thrust::raw_pointer_cast(nofs.data());
            const long long* ao = thrust::raw_pointer_cast(aofs.data());
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(2 * K + 1), cut_off->begin(),
                [no, ao] RING_HOST_DEVICE (int k) {
                    const int c = k / 2;
                    const long long base = 2 * (no[c] + ao[c] / 4);
                    return (k & 1) ? base + (no[c + 1] - no[c]) + (ao[c + 1] - ao[c]) / 4 : base;
                });
            cut_items->resize((*cut_off)[2 * K]);
            cut_cnt->resize(2 * K);
        }
        thrust::host_vector<long long> aofs_h(aofs);
        int k0 = 0;
        while (k0 < K) {
            int k1 = k0 + 1;
            while (k1 < K && aofs_h[k1 + 1] - aofs_h[k0] <= max_scratch_arcs) ++k1;
            const long long n0 = nofs[k0], n1 = nofs[k1], a0 = aofs_h[k0], a1 = aofs_h[k1];
            VectorType<int> wl(n1 - n0), wch(n1 - n0), dist(2 * (n1 - n0)), head(2 * (n1 - n0)), it(2 * (n1 - n0)), q(2 * (n1 - n0));
            VectorType<float> wcap(n1 - n0), ac(a1 - a0);
            VectorType<int> at(a1 - a0), an(a1 - a0), ar(a1 - a0);
            VectorType<long long> nl(k1 - k0), al(k1 - k0);
            thrust::transform(nofs.begin() + k0, nofs.begin() + k1, nl.begin(), [n0] RING_HOST_DEVICE (long long o) { return o - n0; });
            thrust::transform(aofs.begin() + k0, aofs.begin() + k1, al.begin(), [a0] RING_HOST_DEVICE (long long o) { return o - a0; });
            window_flow_data d;
            d.xt = xt; d.xh = xh; d.xoff = xo_ptr; d.x = x; d.xin = xi_ptr;
            d.boff = bo_ptr; d.bh = bh_ptr; d.bx = thrust::raw_pointer_cast(bx.data());
            d.noff = thrust::raw_pointer_cast(nl.data()); d.aoff = thrust::raw_pointer_cast(al.data());
            d.wl = thrust::raw_pointer_cast(wl.data()); d.wch = thrust::raw_pointer_cast(wch.data());
            d.wcap = thrust::raw_pointer_cast(wcap.data()); d.dist = thrust::raw_pointer_cast(dist.data());
            d.head = thrust::raw_pointer_cast(head.data()); d.it = thrust::raw_pointer_cast(it.data());
            d.q = thrust::raw_pointer_cast(q.data()); d.at = thrust::raw_pointer_cast(at.data());
            d.an = thrust::raw_pointer_cast(an.data()); d.ar = thrust::raw_pointer_cast(ar.data());
            d.ac = thrust::raw_pointer_cast(ac.data());
            float* fl = flows ? thrust::raw_pointer_cast(flows->data()) : nullptr;
            int* cc = cut_cnt ? thrust::raw_pointer_cast(cut_cnt->data()) : nullptr;
            int* ci = cut_items ? thrust::raw_pointer_cast(cut_items->data()) : nullptr;
            const long long* co = cut_off ? thrust::raw_pointer_cast(cut_off->data()) : nullptr;
            thrust::for_each(thrust::make_counting_iterator(k0), thrust::make_counting_iterator(k1),
                [=] RING_HOST_DEVICE (int k) {
                    const int e = ca_ptr[wh_ptr[k]];
                    const float stop = 1.0f - x[e] - min_violation;
                    int n = 0, n2 = 0;
                    const float f = window_flow(d, k - k0, e, stop, ci ? ci + co[2 * k] : nullptr, &n,
                                                ci ? ci + co[2 * k + 1] : nullptr, &n2);
                    if (fl) fl[k] = f;
                    if (cc) { cc[2 * k] = n; cc[2 * k + 1] = n2; }
                });
            k0 = k1;
        }
    };

    // phase 1: flows of all candidates
    VectorType<int> all(C);
    thrust::sequence(all.begin(), all.end());
    VectorType<float> flows(C);
    run_chunks(all, &flows, nullptr, nullptr, nullptr);
    VectorType<float> viol(C);
    {
        const float* fl = thrust::raw_pointer_cast(flows.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(C), viol.begin(),
            [=] RING_HOST_DEVICE (int c) { return 1.0f - x[ca_ptr[c]] - fl[c]; });
    }
    VectorType<int> sel(C);
    const float* vi_ptr = thrust::raw_pointer_cast(viol.data());
    sel.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(C), sel.begin(),
        [vi_ptr, min_violation] RING_HOST_DEVICE (int c) { return vi_ptr[c] >= min_violation; }), sel.end());
    const int num_violated = sel.size();
    {
        VectorType<float> sv(sel.size());
        thrust::gather(sel.begin(), sel.end(), viol.begin(), sv.begin());
        thrust::sort_by_key(sv.begin(), sv.end(), sel.begin(), thrust::greater<float>());
    }
    if ((int)sel.size() > max_factors) sel.resize(max_factors);
    const int nf = sel.size();
    if (verbose)
        std::cout << "window separators: " << C << " candidates, " << num_violated << " violated, " << nf << " added\n";
    if (nf == 0)
        return factors;
    // phase 2: the min cuts closest to u and to v of the selected candidates (the same cut twice is removed by the
    // deduplication of the rows), in blocks with cut buffers of at most max_scratch_arcs / 4 entries
    const int nf2 = 2 * nf;
    factors.num_factors = nf2;
    VectorType<int> counts(nf2), all_items;
    {
        const thrust::host_vector<long long> ns_h(nsz), as_h(asz);
        const thrust::host_vector<int> sel_h(sel);
        int b0 = 0;
        while (b0 < nf) {
            long long cap = 0;
            int b1 = b0;
            while (b1 < nf) {
                const int c = sel_h[b1];
                const long long need = 2 * ((ns_h[c + 1] - ns_h[c]) + (as_h[c + 1] - as_h[c]) / 4);
                if (b1 > b0 && cap + need > max_scratch_arcs / 4) break;
                cap += need;
                ++b1;
            }
            VectorType<int> block(sel.begin() + b0, sel.begin() + b1);
            VectorType<int> cnt, items;
            VectorType<long long> coff;
            run_chunks(block, nullptr, &cnt, &items, &coff);
            const int nb2 = 2 * (b1 - b0);
            VectorType<int> off(nb2 + 1);
            thrust::copy(cnt.begin(), cnt.end(), off.begin());
            off[nb2] = 0;
            thrust::exclusive_scan(off.begin(), off.end(), off.begin());
            const int nitems = off[nb2];
            const size_t old = all_items.size();
            all_items.resize(old + nitems);
            {
                const int* o = thrust::raw_pointer_cast(off.data());
                const long long* co = thrust::raw_pointer_cast(coff.data());
                const int* itm = thrust::raw_pointer_cast(items.data());
                int* dst = thrust::raw_pointer_cast(all_items.data()) + old;
                thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nb2),
                    [=] RING_HOST_DEVICE (int f) { for (int r = o[f]; r < o[f + 1]; ++r) dst[r] = itm[co[f] + r - o[f]]; });
            }
            thrust::copy(cnt.begin(), cnt.end(), counts.begin() + 2 * b0);
            b0 = b1;
        }
    }
    factors.base_offsets.resize(nf2 + 1);
    thrust::copy(counts.begin(), counts.end(), factors.base_offsets.begin());
    factors.base_offsets[nf2] = 0;
    thrust::exclusive_scan(factors.base_offsets.begin(), factors.base_offsets.end(), factors.base_offsets.begin());
    factors.base_edge_idx = std::move(all_items);
    factors.lifted_offsets.resize(nf2 + 1);
    thrust::sequence(factors.lifted_offsets.begin(), factors.lifted_offsets.end());
    factors.lifted_edge_idx.resize(nf2);
    {
        const int* sl = thrust::raw_pointer_cast(sel.data());
        int* li = thrust::raw_pointer_cast(factors.lifted_edge_idx.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf2),
            [=] RING_HOST_DEVICE (int f) { li[f] = ca_ptr[sl[f / 2]]; });
    }
    return factors;
}

extern template LiftedCutFactors<thrust::host_vector>
find_primal_ring_factors<thrust::host_vector>(const Graph<thrust::host_vector>&,
    const HopPairs<thrust::host_vector>&, const int, const float, const int, const bool);
extern template LiftedCutFactors<thrust::device_vector>
find_primal_ring_factors<thrust::device_vector>(const Graph<thrust::device_vector>&,
    const HopPairs<thrust::device_vector>&, const int, const float, const int, const bool);
extern template LiftedCutFactors<thrust::host_vector>
find_window_separator_factors<thrust::host_vector>(const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    const Graph<thrust::host_vector>&, const float, const int, const bool, const long long);
extern template LiftedCutFactors<thrust::device_vector>
find_window_separator_factors<thrust::device_vector>(const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    const Graph<thrust::device_vector>&, const float, const int, const bool, const long long);
