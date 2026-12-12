#pragma once

#include "graph.h"
#include "lifted_ring_factors.h"

#include <iostream>

#include <thrust/binary_search.h>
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

// Lifted 2-partition inequalities (off by default, `--pdhg-two-partitions`). In y = 1 - x (joined): for disjoint
// node sets S and T with all pairs of S + T in the union graph, and for every s in S a set C_s of nodes meeting
// every base path from s to T,
//     y(S:T) - y(S) - y(T) <= sum_{s in S} min(1, sum_{c in C_s} y_sc)
// (y(S:T): pairs between S and T, y(S), y(T): pairs inside). A cluster with a nodes of S and b nodes of T adds
// ab - a(a-1)/2 - b(b-1)/2 <= min(a, b) to the left side, so the left side is at most the number of nodes of S that
// are joined with some node of T; and if s is joined with t, the path of uncut base edges joining them meets C_s
// inside the cluster of s. With the right side |S| <= |T| this is the 2-partition inequality of the clique
// partitioning polytope (Groetschel, Wakabayashi), valid for plain multicut as well: |S| = 1, |T| = 2 a triangle
// inequality, |T| = 3 the facet of K4 that is not a triangle inequality, |S| = 2, |T| = 3 the most frequent facet
// class of K5. With |S| = |T| = 1 and the separator it would be the one-sided lifted separator inequality
// (lifted_separators.h has the stronger mixed form).
// Separation on an LP point x, for |S| = 1 (hub w, |T| = 2 or 3) and |S| = 2, |T| = 3: only fractional spokes st
// matter (an integral one reduces T, given the triangle inequalities), so the candidates of a hub are the pairs and
// triples of its fractional spokes whose rim pairs exist, and the candidates of two hubs (a pair ww' that is not
// joined) the triples of their common fractional spokes. C_s = a BFS layer {c : d(s,c) = rho} of the hub,
// rho < min_t d(s,t); the sums over the layers do not depend on T, so every hub has one table of the best layer up
// to every radius and a candidate costs a few lookups.

// Rows sum_k coefs_k x_{keys_k} <= rhs in key form (keys: i << 32 | j with i < j).
template<template<typename> class VectorType>
struct LpRows {
    VectorType<long long> keys;
    VectorType<float> coefs;
    VectorType<int> sizes;
    VectorType<float> rhs;
};

namespace two_partition_detail {

using ring_detail::pair_key;
using ring_detail::find_key;

constexpr int max_radius_limit = 8;
constexpr int max_spokes = 64;    // fractional spokes considered per hub
constexpr int max_common = 16;    // common fractional spokes considered per pair of hubs
constexpr int max_per_hub = 32;   // rows per hub and call
constexpr int max_per_pair = 4;   // rows per pair of hubs and call

RING_HOST_DEVICE inline long long sorted_key(const int a, const int b) { return a < b ? pair_key(a, b) : pair_key(b, a); }

struct tables {
    const int* xt; const int* xh; const float* x;   // X (sorted by tail, head)
    const long long* gk; int m;                     // its keys tail << 32 | head
    const int* fs; const int* foff;                 // fractional spokes (X edge indices) per hub
    const long long* hk; const int* hd; int P;      // hop pairs of the base graph (null: no layers)
    const float* ring_min; const int* ring_rho;     // per hub and radius r: best layer sum up to r and its radius
    int R;
    float frac_tol, min_violation;
};

// y of the pair ab, -1 if it is missing
RING_HOST_DEVICE inline float joined(const tables& d, const int a, const int b)
{
    const int e = find_key(d.gk, d.m, pair_key(a, b));
    return e >= 0 ? 1.0f - d.x[e] : -1.0f;
}

// min(1, best layer of w below hop distance D); rho = its radius, 0 without a layer
RING_HOST_DEVICE inline float hub_bound(const tables& d, const int w, const int D, int& rho)
{
    rho = 0;
    if (!d.hk || D < 2) return 1.0f;
    const int r = (D - 1 < d.R ? D - 1 : d.R) - 1;
    if (d.ring_min[(long long)w * d.R + r] >= 1.0f) return 1.0f;
    rho = d.ring_rho[(long long)w * d.R + r];
    return d.ring_min[(long long)w * d.R + r];
}

RING_HOST_DEVICE inline int hop_distance(const tables& d, const int w, const int t)
{
    if (!d.hk) return 1;
    const int pos = find_key(d.hk, d.P, pair_key(w, t));
    return pos >= 0 ? d.hd[pos] : d.R + 1;
}

// A violated inequality: S = s[0] (and s[1], else -1), T = t[0], t[1] (and t[2], else -1), radius of the layer of
// every node of S (0: none, right side 1).
struct candidate {
    float violation;
    int s[2], t[3], rho[2];
};

// The cap most violated candidates of one item, written to out if given (otherwise only counted up to cap).
struct best_candidates {
    candidate* out;
    int cap, n = 0, worst = 0;

    RING_HOST_DEVICE best_candidates(candidate* out_, const int cap_) : out(out_), cap(cap_) {}

    // counting only, and the cap is reached
    RING_HOST_DEVICE bool full() const { return !out && n == cap; }

    // a candidate below this violation is not kept
    RING_HOST_DEVICE float threshold(const float min_violation) const
    {
        return (out && n == cap && out[worst].violation > min_violation) ? out[worst].violation : min_violation;
    }

    RING_HOST_DEVICE void add(const candidate& c)
    {
        if (n < cap) {
            if (out) { out[n] = c; if (c.violation < out[worst].violation) worst = n; }
            ++n;
        }
        else if (out && c.violation > out[worst].violation) {
            out[worst] = c;
            for (int q = 0; q < cap; ++q) if (out[q].violation < out[worst].violation) worst = q;
        }
    }
};

// The most violated candidates of hub w with two and (max_rim = 3) three rim nodes. Returns their number.
RING_HOST_DEVICE inline int hub_candidates(const tables& d, const int w, const int max_rim, candidate* out)
{
    const int f0 = d.foff[w], nf = d.foff[w + 1] - f0 < max_spokes ? d.foff[w + 1] - f0 : max_spokes;
    if (nf < 2) return 0;
    int t[max_spokes], D[max_spokes];
    float y[max_spokes];
    for (int i = 0; i < nf; ++i) {
        t[i] = d.xh[d.fs[f0 + i]];
        y[i] = 1.0f - d.x[d.fs[f0 + i]];
        D[i] = hop_distance(d, w, t[i]);
    }
    best_candidates best(out, max_per_hub);
    int rho;
    for (int i = 0; i < nf && !best.full(); ++i)
        for (int j = i + 1; j < nf; ++j) {
            const float yij = joined(d, t[i], t[j]);
            if (yij < 0.0f) continue;
            const float lhs2 = y[i] + y[j] - yij;
            const int D2 = D[i] < D[j] ? D[i] : D[j];
            // without a layer the pair is a triangle inequality
            const float v2 = lhs2 - hub_bound(d, w, D2, rho);
            if (rho > 0 && v2 >= d.min_violation) best.add({v2, {w, -1}, {t[i], t[j], -1}, {rho, 0}});
            for (int k = j + 1; max_rim >= 3 && k < nf; ++k) {
                const float thr = best.threshold(d.min_violation);
                if (lhs2 + y[k] < thr) continue;
                const float yik = joined(d, t[i], t[k]);
                if (yik < 0.0f || lhs2 + y[k] - yik < thr) continue;
                const float yjk = joined(d, t[j], t[k]);
                if (yjk < 0.0f) continue;
                const float v3 = lhs2 + y[k] - yik - yjk - hub_bound(d, w, D[k] < D2 ? D[k] : D2, rho);
                if (v3 >= d.min_violation) best.add({v3, {w, -1}, {t[i], t[j], t[k]}, {rho, 0}});
            }
        }
    return best.n;
}

// The most violated candidates of the two hubs of X edge e (tail < head, not joined) with three rim nodes among
// their common fractional spokes. Returns their number.
RING_HOST_DEVICE inline int pair_candidates(const tables& d, const int e, candidate* out)
{
    const int w = d.xt[e], w2 = d.xh[e];
    if (w >= w2 || d.x[e] <= d.frac_tol) return 0;
    int t[max_common], D1[max_common], D2[max_common], nc = 0;
    float y[max_common];   // y_wt + y_w't
    for (int a = d.foff[w], b = d.foff[w2]; a < d.foff[w + 1] && b < d.foff[w2 + 1] && nc < max_common; ) {
        const int ta = d.xh[d.fs[a]], tb = d.xh[d.fs[b]];
        if (ta == tb) { t[nc] = ta; y[nc++] = (1.0f - d.x[d.fs[a]]) + (1.0f - d.x[d.fs[b]]); }
        if (ta <= tb) ++a;
        if (tb <= ta) ++b;
    }
    if (nc < 3) return 0;
    for (int q = 0; q < nc; ++q) { D1[q] = hop_distance(d, w, t[q]); D2[q] = hop_distance(d, w2, t[q]); }
    const float yww = 1.0f - d.x[e];
    best_candidates best(out, max_per_pair);
    int rho1, rho2;
    for (int i = 0; i < nc && !best.full(); ++i)
        for (int j = i + 1; j < nc; ++j) {
            const float yij = joined(d, t[i], t[j]);
            if (yij < 0.0f) continue;
            for (int k = j + 1; k < nc; ++k) {
                const float lhs = y[i] + y[j] + y[k] - yww - yij;
                if (lhs < best.threshold(d.min_violation)) continue;
                const float yik = joined(d, t[i], t[k]), yjk = joined(d, t[j], t[k]);
                if (yik < 0.0f || yjk < 0.0f) continue;
                const int m1 = D1[i] < D1[j] ? (D1[i] < D1[k] ? D1[i] : D1[k]) : (D1[j] < D1[k] ? D1[j] : D1[k]);
                const int m2 = D2[i] < D2[j] ? (D2[i] < D2[k] ? D2[i] : D2[k]) : (D2[j] < D2[k] ? D2[j] : D2[k]);
                const float b1 = hub_bound(d, w, m1, rho1), b2 = hub_bound(d, w2, m2, rho2);
                const float v = lhs - yik - yjk - b1 - b2;
                if (v >= d.min_violation) best.add({v, {w, w2}, {t[i], t[j], t[k]}, {rho1, rho2}});
            }
        }
    return best.n;
}

struct hub_candidates_of {
    tables d; int max_rim;
    RING_HOST_DEVICE int operator()(const int w, candidate* out) const { return hub_candidates(d, w, max_rim, out); }
};

struct pair_candidates_of {
    tables d;
    RING_HOST_DEVICE int operator()(const int e, candidate* out) const { return pair_candidates(d, e, out); }
};

// Appends the candidates of all items 0 .. num_items - 1 to cand: f(item, out) returns the number of candidates of
// an item and writes them if out is given (count, then write).
template<template<typename> class VectorType, typename F>
void collect_candidates(const int num_items, const F f, VectorType<candidate>& cand)
{
    VectorType<int> off(num_items + 1, 0);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(num_items), off.begin(),
        [f] RING_HOST_DEVICE (int i) { return f(i, nullptr); });
    thrust::exclusive_scan(off.begin(), off.end(), off.begin());
    const int nc = off[num_items];
    if (nc == 0) return;
    const size_t old = cand.size();
    cand.resize(old + nc);
    candidate* c_ptr = thrust::raw_pointer_cast(cand.data()) + old;
    const int* o = thrust::raw_pointer_cast(off.data());
    thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(num_items),
        [f, c_ptr, o] RING_HOST_DEVICE (int i) { if (o[i + 1] > o[i]) f(i, c_ptr + o[i]); });
}

// First hop pair of node w.
RING_HOST_DEVICE inline int first_hop_pair(const tables& d, const int w)
{
    int lo = 0, hi = d.P;
    const long long key0 = pair_key(w, 0);
    while (lo < hi) { const int mid = (lo + hi) / 2; if (d.hk[mid] < key0) lo = mid + 1; else hi = mid; }
    return lo;
}

} // namespace two_partition_detail

// Lifted 2-partition inequalities violated by x by at least min_violation: X is the union graph with the costs x
// (both orientations), hop the hop pairs of the base graph up to max_radius (nullptr: no separators, i.e. the
// 2-partition inequalities of K4 and K5 only), max_clique the largest |S| + |T|: 3 (hubs with two rim nodes), 4 (and
// with three), 5 (and two hubs with three rim nodes). Spokes are fractional if frac_tol < x < 1 - frac_tol. Returns
// at most max_rows of the most violated rows.
template<template<typename> class VectorType>
LpRows<VectorType> find_lifted_two_partition_rows(const Graph<VectorType>& X,
                                                  const HopPairs<VectorType>* hop,
                                                  const int max_radius, const int max_clique,
                                                  const float frac_tol, const float min_violation,
                                                  const int max_rows, const bool verbose)
{
    using namespace two_partition_detail;
    LpRows<VectorType> rows;
    const int m = X.num_directed_edges();
    const int n = X.num_nodes();
    if (m == 0) return rows;
    tables d;
    d.xt = X.get_tails_ptr(); d.xh = X.get_heads_ptr(); d.x = X.get_costs_ptr(); d.m = m;
    d.R = max_radius < max_radius_limit ? max_radius : max_radius_limit;
    d.frac_tol = frac_tol; d.min_violation = min_violation;
    VectorType<long long> gkeys(m);
    {
        const int* xt = d.xt; const int* xh = d.xh;
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), gkeys.begin(),
            [xt, xh] RING_HOST_DEVICE (int e) { return pair_key(xt[e], xh[e]); });
    }
    d.gk = thrust::raw_pointer_cast(gkeys.data());

    // fractional spokes per hub
    VectorType<int> fs(m);
    {
        const float* x = d.x;
        fs.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), fs.begin(),
            [x, frac_tol] RING_HOST_DEVICE (int e) { return x[e] > frac_tol && x[e] < 1.0f - frac_tol; }), fs.end());
    }
    const int nfs = fs.size();
    if (nfs < 2) return rows;
    VectorType<int> foff(n + 1);
    {
        VectorType<int> ft(nfs);
        thrust::gather(fs.begin(), fs.end(), X.get_tails().begin(), ft.begin());
        thrust::lower_bound(ft.begin(), ft.end(), thrust::make_counting_iterator(0), thrust::make_counting_iterator(n + 1), foff.begin());
    }
    d.fs = thrust::raw_pointer_cast(fs.data());
    d.foff = thrust::raw_pointer_cast(foff.data());

    // per hub with at least two fractional spokes: the best layer up to every radius, and the sizes of the layers
    VectorType<float> ring_min;
    VectorType<int> ring_rho, ring_size;
    d.hk = nullptr; d.hd = nullptr; d.P = 0; d.ring_min = nullptr; d.ring_rho = nullptr;
    if (hop && hop->keys.size() > 0)
    {
        d.hk = thrust::raw_pointer_cast(hop->keys.data());
        d.hd = thrust::raw_pointer_cast(hop->dist.data());
        d.P = hop->keys.size();
        ring_min.resize((size_t)n * d.R);
        ring_rho.resize((size_t)n * d.R);
        ring_size.resize((size_t)n * d.R);
        float* rm = thrust::raw_pointer_cast(ring_min.data());
        int* rr = thrust::raw_pointer_cast(ring_rho.data());
        int* rs = thrust::raw_pointer_cast(ring_size.data());
        const tables t = d;
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
            [t, rm, rr, rs] RING_HOST_DEVICE (int w) {
                if (t.foff[w + 1] - t.foff[w] < 2) return;
                float S[max_radius_limit + 1];
                int cnt[max_radius_limit + 1];
                for (int r = 0; r <= t.R; ++r) { S[r] = 0.0f; cnt[r] = 0; }
                for (int i = first_hop_pair(t, w); i < t.P && (int)(t.hk[i] >> 32) == w; ++i) {
                    const int r = t.hd[i];
                    if (r > t.R) continue;
                    // a node without a pair to the hub has charge 1: the layer is useless
                    const int e = find_key(t.gk, t.m, pair_key(w, (int)(t.hk[i] & 0xffffffffLL)));
                    S[r] += e >= 0 ? fminf(1.0f, fmaxf(0.0f, 1.0f - t.x[e])) : 1.0f;
                    ++cnt[r];
                }
                float best = 1e30f;
                int rho = 0;
                for (int r = 1; r <= t.R; ++r) {
                    if (S[r] < best) { best = S[r]; rho = r; }
                    rm[(long long)w * t.R + r - 1] = best;
                    rr[(long long)w * t.R + r - 1] = rho;
                    rs[(long long)w * t.R + r - 1] = cnt[r];
                }
            });
        d.ring_min = rm; d.ring_rho = rr;
    }

    // the most violated candidates of every hub and of every pair of hubs
    VectorType<candidate> cand;
    {
        const tables t = d;
        const int max_rim = max_clique >= 4 ? 3 : 2;
        collect_candidates<VectorType>(n, hub_candidates_of{t, max_rim}, cand);
        if (max_clique >= 5)
            collect_candidates<VectorType>(m, pair_candidates_of{t}, cand);
    }
    const int nc = cand.size();
    if (verbose)
        std::cout << "lifted 2-partitions: " << nfs / 2 << " fractional pairs, " << nc << " violated candidates\n";
    if (nc == 0) return rows;
    // most violated first
    VectorType<float> cviol(nc);
    thrust::transform(cand.begin(), cand.end(), cviol.begin(), [] RING_HOST_DEVICE (const candidate& c) { return c.violation; });
    VectorType<int> sel(nc);
    thrust::sequence(sel.begin(), sel.end());
    thrust::sort_by_key(cviol.begin(), cviol.end(), sel.begin(), thrust::greater<float>());
    const int nr = nc < max_rows ? nc : max_rows;
    sel.resize(nr);
    // rows in x: sum_{y(S) and y(T) pairs} x - sum_{y(S:T) pairs} x + sum_{layers} x
    //            <= sum_s (|layer of s|, or 1 without a layer) - |S| |T| + |S| (|S| - 1) / 2 + |T| (|T| - 1) / 2
    rows.sizes.resize(nr);
    rows.rhs.resize(nr);
    const candidate* c_ptr = thrust::raw_pointer_cast(cand.data());
    const int* rs_ptr = thrust::raw_pointer_cast(ring_size.data());
    const tables t = d;
    thrust::transform(sel.begin(), sel.end(), thrust::make_zip_iterator(thrust::make_tuple(rows.sizes.begin(), rows.rhs.begin())),
        [=] RING_HOST_DEVICE (int q) {
            const candidate c = c_ptr[q];
            const int nS = c.s[1] >= 0 ? 2 : 1, nT = c.t[2] >= 0 ? 3 : 2;
            int layers = 0, rhs = nS * (nS - 1) / 2 + nT * (nT - 1) / 2 - nS * nT;
            for (int a = 0; a < nS; ++a) {
                const int ring = c.rho[a] > 0 ? rs_ptr[(long long)c.s[a] * t.R + c.rho[a] - 1] : 0;
                layers += ring;
                rhs += c.rho[a] > 0 ? ring : 1;
            }
            return thrust::make_tuple(nS * nT + nS * (nS - 1) / 2 + nT * (nT - 1) / 2 + layers, (float)rhs);
        });
    VectorType<int> roff(nr + 1, 0);
    thrust::copy(rows.sizes.begin(), rows.sizes.end(), roff.begin());
    thrust::exclusive_scan(roff.begin(), roff.end(), roff.begin());
    const int nnz = roff[nr];
    rows.keys.resize(nnz);
    rows.coefs.resize(nnz);
    {
        const int* sel_ptr = thrust::raw_pointer_cast(sel.data());
        const int* ro = thrust::raw_pointer_cast(roff.data());
        long long* key = thrust::raw_pointer_cast(rows.keys.data());
        float* coef = thrust::raw_pointer_cast(rows.coefs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nr),
            [=] RING_HOST_DEVICE (int r) {
                const candidate c = c_ptr[sel_ptr[r]];
                const int nS = c.s[1] >= 0 ? 2 : 1, nT = c.t[2] >= 0 ? 3 : 2;
                int o = ro[r];
                for (int a = 0; a < nT; ++a)
                    for (int b = a + 1; b < nT; ++b) { key[o] = sorted_key(c.t[a], c.t[b]); coef[o++] = 1.0f; }
                if (nS == 2) { key[o] = sorted_key(c.s[0], c.s[1]); coef[o++] = 1.0f; }
                for (int a = 0; a < nS; ++a) {
                    for (int b = 0; b < nT; ++b) { key[o] = sorted_key(c.s[a], c.t[b]); coef[o++] = -1.0f; }
                    if (c.rho[a] == 0) continue;
                    for (int i = first_hop_pair(t, c.s[a]); i < t.P && (int)(t.hk[i] >> 32) == c.s[a]; ++i)
                        if (t.hd[i] == c.rho[a]) { key[o] = sorted_key(c.s[a], (int)(t.hk[i] & 0xffffffffLL)); coef[o++] = 1.0f; }
                }
            });
    }
    return rows;
}

extern template LpRows<thrust::host_vector>
find_lifted_two_partition_rows<thrust::host_vector>(const Graph<thrust::host_vector>&, const HopPairs<thrust::host_vector>*,
    const int, const int, const float, const float, const int, const bool);
extern template LpRows<thrust::device_vector>
find_lifted_two_partition_rows<thrust::device_vector>(const Graph<thrust::device_vector>&, const HopPairs<thrust::device_vector>*,
    const int, const int, const float, const float, const int, const bool);
