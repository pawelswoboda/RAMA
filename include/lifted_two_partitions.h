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

// Lifted 2-partition inequalities (off by default, `--pdhg-two-partitions`). In y = 1 - x (joined): for a hub w,
// a set T of 2 or 3 nodes with all pairs of T + w in the union graph, and a set C of nodes meeting every base path
// from w to T,
//     sum_{t in T} y_wt - sum_{t < t' in T} y_tt' <= min(1, sum_{c in C} y_wc).
// The left side is at most 1 if w is joined with some node of T (the nodes of T joined with w are joined with each
// other) and at most 0 otherwise; if w is joined with t, the path of uncut base edges joining them meets C inside
// the cluster of w. With the right side 1 this is the [1, |T|] 2-partition inequality of the clique partitioning
// polytope (|T| = 2: a triangle inequality, |T| = 3: the facet of K4 that is not a triangle inequality), valid for
// plain multicut as well; with |T| = 1 and the separator it would be the one-sided lifted separator inequality
// (lifted_separators.h has the stronger mixed form).
// Separation on an LP point x: only fractional spokes wt matter (an integral one reduces T, given the triangle
// inequalities), so the candidates are the pairs and triples of fractional spokes of every hub whose rim pairs
// exist. C = a BFS layer {c : d(w,c) = rho} of the hub, rho < min_t d(w,t); the sums over the layers do not depend
// on T, so every hub has one table of the best layer up to every radius and a candidate costs a few lookups.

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
constexpr int max_spokes = 64;   // fractional spokes considered per hub

RING_HOST_DEVICE inline long long sorted_key(const int a, const int b) { return a < b ? pair_key(a, b) : pair_key(b, a); }

struct tables {
    const int* xt; const int* xh; const float* x;   // X (sorted by tail, head)
    const long long* gk; int m;                     // its keys tail << 32 | head
    const int* fs; const int* foff;                 // fractional spokes (X edge indices) per hub
    const long long* hk; const int* hd; int P;      // hop pairs of the base graph (null: no rings)
    const float* ring_min; const int* ring_rho;     // per hub and radius r: best layer sum up to r and its radius
    int R;
};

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

// Pair (i, j) of spokes (positions in fs) of one hub: left side, smallest hop distance; false if the rim pair is missing.
RING_HOST_DEVICE inline bool pair_lhs(const tables& d, const int i, const int j, float& lhs, int& D)
{
    const int e1 = d.fs[i], e2 = d.fs[j], w = d.xt[e1];
    const int r = find_key(d.gk, d.m, pair_key(d.xh[e1], d.xh[e2]));
    if (r < 0) return false;
    lhs = (1.0f - d.x[e1]) + (1.0f - d.x[e2]) - (1.0f - d.x[r]);
    const int D1 = hop_distance(d, w, d.xh[e1]), D2 = hop_distance(d, w, d.xh[e2]);
    D = D1 < D2 ? D1 : D2;
    return true;
}

// Violation of the triple (i, j, k) given the pair (i, j); -1 if a rim pair is missing.
RING_HOST_DEVICE inline float triple_violation(const tables& d, const int i, const int j, const int k,
                                               const float lhs2, const int D2, int& rho)
{
    const int e1 = d.fs[i], e2 = d.fs[j], e3 = d.fs[k], w = d.xt[e1];
    const int r1 = find_key(d.gk, d.m, pair_key(d.xh[e1], d.xh[e3]));
    const int r2 = find_key(d.gk, d.m, pair_key(d.xh[e2], d.xh[e3]));
    if (r1 < 0 || r2 < 0) return -1.0f;
    const float lhs = lhs2 + (1.0f - d.x[e3]) - (1.0f - d.x[r1]) - (1.0f - d.x[r2]);
    const int D3 = hop_distance(d, w, d.xh[e3]);
    return lhs - hub_bound(d, w, D3 < D2 ? D3 : D2, rho);
}

} // namespace two_partition_detail

// Lifted 2-partition inequalities violated by x by at least min_violation: X is the union graph with the costs x
// (both orientations), hop the hop pairs of the base graph up to max_radius (nullptr: no separators, right side 1,
// i.e. the K4 inequalities only), max_rim = 2 (pairs T only) or 3. Spokes are fractional if frac_tol < x < 1 -
// frac_tol. Returns at most max_rows of the most violated rows.
template<template<typename> class VectorType>
LpRows<VectorType> find_lifted_two_partition_rows(const Graph<VectorType>& X,
                                                  const HopPairs<VectorType>* hop,
                                                  const int max_radius, const int max_rim,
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
                int lo = 0, hi = t.P;
                const long long key0 = pair_key(w, 0);
                while (lo < hi) { const int mid = (lo + hi) / 2; if (t.hk[mid] < key0) lo = mid + 1; else hi = mid; }
                for (int i = lo; i < t.P && (int)(t.hk[i] >> 32) == w; ++i) {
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

    // all pairs (i < j) of fractional spokes of every hub
    VectorType<int> poff(n + 1, 0);
    {
        const int* fo = d.foff;
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), poff.begin(),
            [fo] RING_HOST_DEVICE (int w) {
                const int f = fo[w + 1] - fo[w] < max_spokes ? fo[w + 1] - fo[w] : max_spokes;
                return f * (f - 1) / 2;
            });
        thrust::exclusive_scan(poff.begin(), poff.end(), poff.begin());
    }
    const int np = poff[n];
    if (np == 0) return rows;
    VectorType<int> pi(np), pj(np);
    {
        const int* fo = d.foff;
        const int* po = thrust::raw_pointer_cast(poff.data());
        int* pi_ptr = thrust::raw_pointer_cast(pi.data());
        int* pj_ptr = thrust::raw_pointer_cast(pj.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
            [fo, po, pi_ptr, pj_ptr] RING_HOST_DEVICE (int w) {
                const int f = fo[w + 1] - fo[w] < max_spokes ? fo[w + 1] - fo[w] : max_spokes;
                int o = po[w];
                for (int i = 0; i < f; ++i)
                    for (int j = i + 1; j < f; ++j, ++o) { pi_ptr[o] = fo[w] + i; pj_ptr[o] = fo[w] + j; }
            });
    }
    // per pair: its own violation (only with a layer: without one it is a triangle inequality), its radius, and
    // the number of violated triples (i, j, k), k > j
    VectorType<float> pviol(np);
    VectorType<int> prho(np), pcnt(np + 1, 0);
    {
        const tables t = d;
        const int* pi_ptr = thrust::raw_pointer_cast(pi.data());
        const int* pj_ptr = thrust::raw_pointer_cast(pj.data());
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(np),
            thrust::make_zip_iterator(thrust::make_tuple(pviol.begin(), prho.begin(), pcnt.begin())),
            [=] RING_HOST_DEVICE (int q) {
                const int i = pi_ptr[q], j = pj_ptr[q], w = t.xt[t.fs[i]];
                float lhs; int D, rho = 0, cnt = 0;
                if (!pair_lhs(t, i, j, lhs, D)) return thrust::make_tuple(-1.0f, 0, 0);
                const float bound = hub_bound(t, w, D, rho);
                const float viol = rho > 0 ? lhs - bound : -1.0f;
                if (max_rim >= 3) {
                    const int f = t.foff[w + 1] - t.foff[w] < max_spokes ? t.foff[w + 1] - t.foff[w] : max_spokes;
                    int rho3;
                    for (int k = j + 1; k < t.foff[w] + f; ++k)
                        cnt += triple_violation(t, i, j, k, lhs, D, rho3) >= min_violation;
                }
                return thrust::make_tuple(viol, rho, cnt);
            });
        thrust::exclusive_scan(pcnt.begin(), pcnt.end(), pcnt.begin());
    }
    const int n3 = pcnt[np];
    const float* pv_ptr = thrust::raw_pointer_cast(pviol.data());
    const int n2 = thrust::count_if(pviol.begin(), pviol.end(), [min_violation] RING_HOST_DEVICE (float v) { return v >= min_violation; });
    const int nc = n2 + n3;
    if (verbose)
        std::cout << "lifted 2-partitions: " << nfs / 2 << " fractional pairs, " << np << " spoke pairs, " << n2
                  << " violated with |T| = 2, " << n3 << " with |T| = 3\n";
    if (nc == 0) return rows;
    // candidates: spokes i, j, k (k = -1: pair), radius of the layer (0: none), violation
    VectorType<int> ci(nc), cj(nc), ck(nc, -1), crho(nc);
    VectorType<float> cviol(nc);
    {
        auto in = thrust::make_zip_iterator(thrust::make_tuple(pi.begin(), pj.begin(), prho.begin(), pviol.begin()));
        auto out = thrust::make_zip_iterator(thrust::make_tuple(ci.begin(), cj.begin(), crho.begin(), cviol.begin()));
        thrust::copy_if(in, in + np, pviol.begin(), out, [min_violation] RING_HOST_DEVICE (float v) { return v >= min_violation; });
        const tables t = d;
        const int* pi_ptr = thrust::raw_pointer_cast(pi.data());
        const int* pj_ptr = thrust::raw_pointer_cast(pj.data());
        const int* pc_ptr = thrust::raw_pointer_cast(pcnt.data());
        int* ci_ptr = thrust::raw_pointer_cast(ci.data()) + n2;
        int* cj_ptr = thrust::raw_pointer_cast(cj.data()) + n2;
        int* ck_ptr = thrust::raw_pointer_cast(ck.data()) + n2;
        int* cr_ptr = thrust::raw_pointer_cast(crho.data()) + n2;
        float* cv_ptr = thrust::raw_pointer_cast(cviol.data()) + n2;
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(np),
            [=] RING_HOST_DEVICE (int q) {
                if (pc_ptr[q + 1] == pc_ptr[q]) return;
                const int i = pi_ptr[q], j = pj_ptr[q], w = t.xt[t.fs[i]];
                float lhs; int D, rho;
                pair_lhs(t, i, j, lhs, D);
                const int f = t.foff[w + 1] - t.foff[w] < max_spokes ? t.foff[w + 1] - t.foff[w] : max_spokes;
                int o = pc_ptr[q];
                for (int k = j + 1; k < t.foff[w] + f; ++k) {
                    const float v = triple_violation(t, i, j, k, lhs, D, rho);
                    if (v >= min_violation) { ci_ptr[o] = i; cj_ptr[o] = j; ck_ptr[o] = k; cr_ptr[o] = rho; cv_ptr[o] = v; ++o; }
                }
            });
    }
    // most violated first
    VectorType<int> sel(nc);
    thrust::sequence(sel.begin(), sel.end());
    thrust::sort_by_key(cviol.begin(), cviol.end(), sel.begin(), thrust::greater<float>());
    const int nr = nc < max_rows ? nc : max_rows;
    sel.resize(nr);
    rows.sizes.resize(nr);
    rows.rhs.resize(nr);
    VectorType<int> roff(nr + 1, 0);
    const int* ci_ptr = thrust::raw_pointer_cast(ci.data());
    const int* cj_ptr = thrust::raw_pointer_cast(cj.data());
    const int* ck_ptr = thrust::raw_pointer_cast(ck.data());
    const int* cr_ptr = thrust::raw_pointer_cast(crho.data());
    const int* rs_ptr = thrust::raw_pointer_cast(ring_size.data());
    const int* sel_ptr = thrust::raw_pointer_cast(sel.data());
    const tables t = d;
    thrust::transform(sel.begin(), sel.end(), thrust::make_zip_iterator(thrust::make_tuple(rows.sizes.begin(), rows.rhs.begin())),
        [=] RING_HOST_DEVICE (int c) {
            const int k = ck_ptr[c] >= 0 ? 3 : 2, w = t.xt[t.fs[ci_ptr[c]]];
            const int ring = cr_ptr[c] > 0 ? rs_ptr[(long long)w * t.R + cr_ptr[c] - 1] : 0;
            // sum_rim x - sum_spokes x + sum_layer x <= |layer| - k + k (k - 1) / 2 (without a layer: 1 instead of |layer|)
            return thrust::make_tuple(k + k * (k - 1) / 2 + ring, (float)((cr_ptr[c] > 0 ? ring : 1) - k + k * (k - 1) / 2));
        });
    thrust::copy(rows.sizes.begin(), rows.sizes.end(), roff.begin());
    roff[nr] = 0;
    thrust::exclusive_scan(roff.begin(), roff.end(), roff.begin());
    const int nnz = roff[nr];
    rows.keys.resize(nnz);
    rows.coefs.resize(nnz);
    {
        const int* ro = thrust::raw_pointer_cast(roff.data());
        long long* key = thrust::raw_pointer_cast(rows.keys.data());
        float* coef = thrust::raw_pointer_cast(rows.coefs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nr),
            [=] RING_HOST_DEVICE (int r) {
                const int c = sel_ptr[r];
                const int k = ck_ptr[c] >= 0 ? 3 : 2;
                const int e[3] = {t.fs[ci_ptr[c]], t.fs[cj_ptr[c]], k == 3 ? t.fs[ck_ptr[c]] : -1};
                const int w = t.xt[e[0]];
                int o = ro[r];
                for (int a = 0; a < k; ++a) {
                    key[o] = sorted_key(w, t.xh[e[a]]); coef[o++] = -1.0f;
                    for (int b = a + 1; b < k; ++b) { key[o] = sorted_key(t.xh[e[a]], t.xh[e[b]]); coef[o++] = 1.0f; }
                }
                if (cr_ptr[c] == 0) return;
                int lo = 0, hi = t.P;
                const long long key0 = pair_key(w, 0);
                while (lo < hi) { const int mid = (lo + hi) / 2; if (t.hk[mid] < key0) lo = mid + 1; else hi = mid; }
                for (int i = lo; i < t.P && (int)(t.hk[i] >> 32) == w; ++i)
                    if (t.hd[i] == cr_ptr[c]) { key[o] = sorted_key(w, (int)(t.hk[i] & 0xffffffffLL)); coef[o++] = 1.0f; }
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
