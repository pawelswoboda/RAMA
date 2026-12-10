#pragma once

#include "conflicted_cycles.h"
#include "connected_components.h"
#include "graph.h"
#include "lifted_cut_constraints.h"
#include "lifted_multicut_utils.h"
#include "lifted_ring_factors.h"
#include "time_measure_util.h"
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/merge.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define PDHG_HOST_DEVICE __host__ __device__
#else
#define PDHG_HOST_DEVICE
#endif

// Lower bound for (lifted) multicut by restarted PDHG (primal-dual hybrid gradient, Chambolle-Pock)
// on the LP relaxation
//     min c.x   s.t.   A x <= b,   0 <= x <= 1        (x_e = 1: edge e is cut)
// over the edges of the union graph. Rows: the three cycle inequalities of every triangle found by
// the conflicted cycle search (longer cycles come triangulated; chords are extra zero-cost
// variables), for lifted multicut lifted cut / ring inequalities sum_{p in B} x_p - x_l <= |B|-1, and
// optionally facets of the clique partitioning polytope of 4-cliques (cutting planes, add_k4_rows).
// Every y >= 0 gives the lower bound  sum_e min(0, (c + A^T y)_e) - b.y,  so the bound is valid at
// every iterate. The reduced costs c + A^T y play the role of reparametrized costs: rows are
// separated on them and they are returned in G for the primal heuristics.
// Step sizes are diagonal (Pock-Chambolle): tau_e = 1 / (omega |column e|), sigma_r = omega / |row r|,
// with primal weight omega = omega_scale * mean |c|. Iterations are restarted Halpern iterations of
// the reflected PDHG operator (as in cuPDLP+): z <- w (2 T(z) - z) + (1 - w) z0, w = (k+1)/(k+2),
// projected onto the box and y >= 0, with the anchor z0 reset every restart period.
// Optional: cycles violated by the rounded primal iterate (add_primal_cycles: long cycles around open
// boundaries, which the cycle search on reduced costs cannot find), and for the primal heuristics a
// decode of the dual into message passing's factor form (decode: edge costs carrying the factors'
// min-marginals instead of the plain reduced costs).

namespace pdhg_detail {

PDHG_HOST_DEVICE inline long long edge_key(const int a, const int b) {
    return a < b ? ((long long)a << 32) | (long long)(unsigned int)b
                 : ((long long)b << 32) | (long long)(unsigned int)a;
}

PDHG_HOST_DEVICE inline int key_first(const long long k) { return (int)(k >> 32); }
PDHG_HOST_DEVICE inline int key_second(const long long k) { return (int)(k & 0xffffffffLL); }

// splitmix64 finalizer
PDHG_HOST_DEVICE inline unsigned long long mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Triangle factor (costs x, y, z of its three edges): min over the 5 partitions with edge x cut
// minus min with edge x joined.
PDHG_HOST_DEVICE inline float triangle_min_marginal(const float x, const float y, const float z) {
    return fminf(x + y + z, fminf(x + y, x + z)) - fminf(0.0f, y + z);
}

PDHG_HOST_DEVICE inline float triangle_min(const float x, const float y, const float z) {
    return fminf(fminf(0.0f, x + y + z), fminf(x + y, fminf(x + z, y + z)));
}

// Cut factor with base costs v[0, nb) and lifted costs v[nb, n): minimum over the labelings in which
// all lifted edges are cut if all base edges are; entry fidx (-1: none) fixed to fval.
PDHG_HOST_DEVICE inline float cut_factor_min(const float* v, const int nb, const int n, const int fidx, const int fval) {
    // not all base edges cut: free entries take min(0, v), one base edge has to stay joined
    float open = 0.0f, flip = INFINITY;
    bool joined = false;
    for (int k = 0; k < nb; ++k) {
        if (k == fidx) { if (fval == 1) open += v[k]; else joined = true; }
        else if (v[k] < 0.0f) { open += v[k]; flip = fminf(flip, -v[k]); }
        else joined = true;
    }
    for (int k = nb; k < n; ++k)
        open += k == fidx ? (fval == 1 ? v[k] : 0.0f) : fminf(0.0f, v[k]);
    if (!joined) open += flip;
    // all base edges cut, hence all lifted edges cut
    float all = INFINITY;
    if (!(fidx >= 0 && fval == 0)) {
        all = 0.0f;
        for (int k = 0; k < n; ++k) all += v[k];
    }
    return fminf(open, all);
}

// The aggregates of cut_factor_min, kept up to date while the entries of a factor change one at a time,
// so that a sweep over all its min-marginals takes O(n) instead of O(n^2) (cut factors on the contracted
// graphs of large instances have thousands of entries): the sum over min(0, v), the sum over v, the number
// of non-negative base entries and the two smallest -v of the negative base entries.
struct cut_factor_sums {
    double neg = 0.0, all = 0.0;
    int nonneg_b = 0;
    float f1 = INFINITY, f2 = INFINITY;
    int i1 = -1, i2 = -1;

    PDHG_HOST_DEVICE cut_factor_sums(const float* v, const int nb, const int n) {
        for (int k = 0; k < n; ++k) {
            neg += fminf(0.0f, v[k]);
            all += v[k];
            if (k < nb && v[k] >= 0.0f) ++nonneg_b;
        }
        scan_flip(v, nb);
    }
    PDHG_HOST_DEVICE void insert_flip(const float x, const int k) {
        if (x < f1) { f2 = f1; i2 = i1; f1 = x; i1 = k; }
        else if (x < f2) { f2 = x; i2 = k; }
    }
    PDHG_HOST_DEVICE void scan_flip(const float* v, const int nb) {
        f1 = f2 = INFINITY; i1 = i2 = -1;
        for (int k = 0; k < nb; ++k)
            if (v[k] < 0.0f) insert_flip(-v[k], k);
    }
    // cut_factor_min(v, nb, n, q, fval) for an entry q >= 0
    PDHG_HOST_DEVICE float min_with(const float* v, const int nb, const int q, const int fval) const {
        const bool base = q < nb;
        double open = neg - fminf(0.0f, v[q]) + (fval == 1 ? v[q] : 0.0f);
        const bool joined = (base && fval == 0) || nonneg_b - (base && v[q] >= 0.0f ? 1 : 0) > 0;
        if (!joined) open += q == i1 ? f2 : f1;
        return fval == 1 ? (float)fmin(open, all) : (float)open;
    }
    // v[q] <- x
    PDHG_HOST_DEVICE void set(float* v, const int nb, const int q, const float x) {
        const float old = v[q];
        v[q] = x;
        neg += fminf(0.0f, x) - fminf(0.0f, old);
        all += x - old;
        if (q >= nb) return;
        nonneg_b += (x >= 0.0f ? 1 : 0) - (old >= 0.0f ? 1 : 0);
        if (q == i1 || q == i2) scan_flip(v, nb);
        else if (x < 0.0f) insert_flip(-x, q);
    }
};

// Row entries and column entries store index and coefficient (+-1) in one int: i for +1, ~i for -1.
PDHG_HOST_DEVICE inline int sidx(const int q) { return q >= 0 ? q : ~q; }
PDHG_HOST_DEVICE inline float ssign(const int q) { return q >= 0 ? 1.0f : -1.0f; }

PDHG_HOST_DEVICE inline bool sorted_contains(const long long* a, const int n, const long long key) {
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) / 2; if (a[mid] < key) lo = mid + 1; else hi = mid; }
    return lo < n && a[lo] == key;
}

// Multi-source BFS on a CSR graph (off, adj) for band stars: source src[c] for every c; nodes of c are expanded up to
// depth lim[c], which is set to d(target[c]) + slack once target[c] (>= 0) is reached. Returns the visited pairs as
// sorted keys c << 32 | w with their depths.
template<template<typename> class VectorType>
void band_bfs(const VectorType<int>& off, const VectorType<int>& adj, const VectorType<int>& src,
              const VectorType<int>& target, VectorType<int>& lim, const int slack, const float ratio,
              VectorType<long long>& vkey, VectorType<int>& vdist)
{
    const int k = src.size();
    const int* s_ptr = thrust::raw_pointer_cast(src.data());
    vkey = VectorType<long long>(k);
    vdist = VectorType<int>(k, 0);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(k), vkey.begin(),
        [=] PDHG_HOST_DEVICE (const int c) { return ((long long)c << 32) | (long long)s_ptr[c]; });
    VectorType<long long> frontier(vkey);
    const int* o_ptr = thrust::raw_pointer_cast(off.data());
    const int* a_ptr = thrust::raw_pointer_cast(adj.data());
    const int* t_ptr = thrust::raw_pointer_cast(target.data());
    int* l_ptr = thrust::raw_pointer_cast(lim.data());
    for (int level = 0; !frontier.empty(); ++level)
    {
        const int nf = frontier.size();
        const long long* f_ptr = thrust::raw_pointer_cast(frontier.data());
        VectorType<long long> pos(nf + 1, 0);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf), pos.begin(),
            [=] PDHG_HOST_DEVICE (const int i) -> long long {
                const int c = (int)(f_ptr[i] >> 32), w = (int)(f_ptr[i] & 0xffffffffLL);
                return level < l_ptr[c] ? o_ptr[w + 1] - o_ptr[w] : 0;
            });
        thrust::exclusive_scan(pos.begin(), pos.end(), pos.begin());
        const long long total = pos[nf];
        if (total == 0) break;
        VectorType<long long> nk(total);
        long long* nk_ptr = thrust::raw_pointer_cast(nk.data());
        const long long* p_ptr = thrust::raw_pointer_cast(pos.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [=] PDHG_HOST_DEVICE (const int i) {
                const long long c = f_ptr[i] >> 32;
                const int w = (int)(f_ptr[i] & 0xffffffffLL);
                if (p_ptr[i + 1] == p_ptr[i]) return;
                for (int q = o_ptr[w], o = 0; q < o_ptr[w + 1]; ++q, ++o)
                    nk_ptr[p_ptr[i] + o] = (c << 32) | (long long)a_ptr[q];
            });
        thrust::sort(nk.begin(), nk.end());
        nk.erase(thrust::unique(nk.begin(), nk.end()), nk.end());
        VectorType<long long> fresh(nk.size());
        fresh.erase(thrust::set_difference(nk.begin(), nk.end(), vkey.begin(), vkey.end(), fresh.begin()), fresh.end());
        const long long* fr_ptr = thrust::raw_pointer_cast(fresh.data());
        // a target appears at most once per source among the new pairs: no write conflicts
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator((int)fresh.size()),
            [=] PDHG_HOST_DEVICE (const int i) {
                const int c = (int)(fr_ptr[i] >> 32), w = (int)(fr_ptr[i] & 0xffffffffLL);
                if (t_ptr[c] == w)
                {
                    // slack: at least `slack`, at least ratio x the distance of the target (the target is found once;
                    // the new limit replaces the initial one, a maximum distance for the target)
                    const int sr = (int)(ratio * (float)(level + 1)), sl = slack > sr ? slack : sr;
                    l_ptr[c] = level + 1 + sl;
                }
            });
        VectorType<long long> mk(vkey.size() + fresh.size());
        VectorType<int> md(vkey.size() + fresh.size());
        thrust::merge_by_key(vkey.begin(), vkey.end(), fresh.begin(), fresh.end(), vdist.begin(),
                             thrust::make_constant_iterator(level + 1), mk.begin(), md.begin());
        thrust::swap(vkey, mk);
        thrust::swap(vdist, md);
        thrust::swap(frontier, fresh);
    }
}

} // namespace pdhg_detail

// Band stars (pdhg_lp::add_band_stars, off for slack < 0): per round, for at most `candidates` cut variables inside
// components of joined variables, all cycle inequalities of the paths in a band around the shortest one; band of a
// candidate with shortest path length D: D + max(slack, slack_ratio * D). Candidates with D > max_dist are skipped
// (max_dist = 0: none), bands of more than max_band_edges edges are skipped, at most `triangles` new triangles per
// round, none once the LP has max_rows rows. Inactive triangles with hidden chords are pruned before every round.
// With sparse = k > 0, the bands (distances and star triangles) consist of the base edges and a pseudo-random 1 / k of
// the other variables only: the short cycles through the left out ones are found by the usual separation.
struct pdhg_band_options {
    int slack = -1;
    float slack_ratio = 0.25f;
    int candidates = 1000;
    int max_dist = 0;
    int sparse = 0;
    int max_band_edges = 200000;
    long long triangles = 4000000;
    int max_rows = 60000000;
};

template<template<typename> class VectorType>
struct pdhg_lp {
    int num_nodes = 0;
    float omega = 1.0f;
    bool verbose = false;
    // Edges (variables), sorted by key (i << 32 | j, i < j).
    VectorType<long long> ekey;
    VectorType<float> c, x, x0, xt, g;           // g = c + A^T y, x0 anchor, xt = T(x)
    // 1 for the chords of primal cycles: LP variables only, left out of the separation and output graphs
    VectorType<int> hidden;
    // Rows in CSR; entries are edge indices with the coefficient (+-1) as sign (pdhg_detail::sidx / ssign), mapped
    // from edge keys in add_rows(), remapped when variables are added or removed.
    VectorType<int> row_offsets;
    VectorType<int> ent_edge;
    VectorType<float> b, y, y0, y_best;
    // Column structure: entries ordered by edge, with their rows (coefficient as sign as above).
    VectorType<int> col_offsets, col_row;
    VectorType<float> tau, sigma;
    // Triangles already present (sorted, for deduplication).
    VectorType<int> tri_a, tri_b, tri_c;
    // 4-cliques with K4 rows already present (sorted node quadruples).
    VectorType<int> k4_a, k4_b, k4_c, k4_d;
    // Factors for decode(): first of the 3 rows of every triangle, row ranges of cut / ring factors.
    VectorType<int> tri_row0, cf_row_begin, cf_row_end;
    // Band star triangles with two rows (the potential inequalities of the shortest path LP from the root u):
    // sorted (u, w, w') with w < w' for deduplication, first of the two rows.
    VectorType<int> star_u, star_w, star_w2, star_row0;
    // Hashes of the cut / ring factor rows already present (sorted, for deduplication).
    VectorType<unsigned long long> cf_hash;
    // Sorted keys of the base edges (for sparse bands).
    VectorType<long long> base_keys;

    int num_edges() const { return (int)ekey.size(); }
    int num_rows() const { return (int)row_offsets.size() - 1; }

    void init(const Graph<VectorType>& G, const float omega_scale);
    void add_edges(VectorType<long long> new_keys, const int hide = 0);
    void add_rows(const VectorType<long long>& keys, const VectorType<float>& coefs,
                  const VectorType<int>& sizes, const VectorType<float>& rhs);
    int add_triangles(VectorType<int>& v1, VectorType<int>& v2, VectorType<int>& v3, const int hide = 0);
    int add_star_triangles(VectorType<int>& u, VectorType<int>& w, VectorType<int>& w2);
    int add_factor_rows(const LiftedCutFactors<VectorType>& f, const Graph<VectorType>& base_G,
                        const Graph<VectorType>& lifted_G);
    int add_k4_rows(const int max_per_edge, const float min_violation);
    int add_primal_cycles(const int max_len, const int max_triangles, const int seed = 0);
    int add_band_stars(const pdhg_band_options& band, const int round);
    int prune_hidden_triangles();
    void rebuild();
    void compute_reduced_costs(const VectorType<float>& yv);
    double bound_of(const VectorType<float>& yv);
    double iterate(const int k);
    void restart();
    double decode(const int passes);
    Graph<VectorType> reduced_cost_graph() const;   // without hidden variables
    Graph<VectorType> rounding_cost_graph(const bool flat) const;  // costs from the primal x, without hidden variables
};

template<template<typename> class VectorType>
void pdhg_lp<VectorType>::init(const Graph<VectorType>& G, const float omega_scale)
{
    num_nodes = G.num_nodes();
    const auto& t = G.get_tails();
    const auto& h = G.get_heads();
    const auto& w = G.get_costs();
    const int n_dir = thrust::count_if(thrust::make_zip_iterator(thrust::make_tuple(t.begin(), h.begin())),
                                       thrust::make_zip_iterator(thrust::make_tuple(t.end(), h.end())),
        [] PDHG_HOST_DEVICE (const thrust::tuple<int,int>& e) { return thrust::get<0>(e) < thrust::get<1>(e); });
    ekey = VectorType<long long>(n_dir);
    c = VectorType<float>(n_dir);
    auto in = thrust::make_zip_iterator(thrust::make_tuple(t.begin(), h.begin(), w.begin()));
    VectorType<int> ti(n_dir), hi(n_dir);
    auto out = thrust::make_zip_iterator(thrust::make_tuple(ti.begin(), hi.begin(), c.begin()));
    thrust::copy_if(in, in + t.size(), out,
        [] PDHG_HOST_DEVICE (const thrust::tuple<int,int,float>& e) { return thrust::get<0>(e) < thrust::get<1>(e); });
    thrust::transform(ti.begin(), ti.end(), hi.begin(), ekey.begin(),
        [] PDHG_HOST_DEVICE (const int a, const int b2) { return pdhg_detail::edge_key(a, b2); });
    thrust::sort_by_key(ekey.begin(), ekey.end(), c.begin());
    x = VectorType<float>(n_dir);
    thrust::transform(c.begin(), c.end(), x.begin(), [] PDHG_HOST_DEVICE (const float v) { return v < 0.0f ? 1.0f : 0.0f; });
    x0 = x;
    g = c;
    hidden = VectorType<int>(n_dir, 0);
    row_offsets = VectorType<int>(1, 0);
    const double mean_abs = n_dir > 0 ? thrust::transform_reduce(c.begin(), c.end(),
        [] PDHG_HOST_DEVICE (const float v) -> double { return fabs(v); }, 0.0, thrust::plus<double>()) / n_dir : 1.0;
    omega = omega_scale * (float)std::max(mean_abs, 1e-6);
}

// Adds new variables (cost 0, x 0, hidden flag hide) for keys not present yet, keeping all arrays
// sorted by key.
template<template<typename> class VectorType>
void pdhg_lp<VectorType>::add_edges(VectorType<long long> new_keys, const int hide)
{
    thrust::sort(new_keys.begin(), new_keys.end());
    new_keys.erase(thrust::unique(new_keys.begin(), new_keys.end()), new_keys.end());
    VectorType<long long> fresh(new_keys.size());
    auto fresh_end = thrust::set_difference(new_keys.begin(), new_keys.end(), ekey.begin(), ekey.end(), fresh.begin());
    fresh.resize(std::distance(fresh.begin(), fresh_end));
    if (fresh.empty()) return;
    VectorType<long long> merged(ekey.size() + fresh.size());
    thrust::merge(ekey.begin(), ekey.end(), fresh.begin(), fresh.end(), merged.begin());
    VectorType<int> pos(ekey.size());
    thrust::lower_bound(merged.begin(), merged.end(), ekey.begin(), ekey.end(), pos.begin());
    auto remap = [&](VectorType<float>& v) {
        VectorType<float> nv(merged.size(), 0.0f);
        thrust::scatter(v.begin(), v.end(), pos.begin(), nv.begin());
        thrust::swap(v, nv);
    };
    remap(c); remap(x); remap(x0); remap(g);
    {
        VectorType<int> nh(merged.size(), hide);
        thrust::scatter(hidden.begin(), hidden.end(), pos.begin(), nh.begin());
        thrust::swap(hidden, nh);
    }
    const int* pos_ptr = thrust::raw_pointer_cast(pos.data());
    thrust::transform(ent_edge.begin(), ent_edge.end(), ent_edge.begin(),
        [pos_ptr] PDHG_HOST_DEVICE (const int q) { return q >= 0 ? pos_ptr[q] : ~pos_ptr[~q]; });
    thrust::swap(ekey, merged);
}

template<template<typename> class VectorType>
void pdhg_lp<VectorType>::add_rows(const VectorType<long long>& keys, const VectorType<float>& coefs,
                                   const VectorType<int>& sizes, const VectorType<float>& rhs)
{
    const int old_rows = num_rows(), new_rows = sizes.size();
    const int old_nnz = ent_edge.size();
    row_offsets.resize(old_rows + new_rows + 1);
    thrust::inclusive_scan(sizes.begin(), sizes.end(), row_offsets.begin() + old_rows + 1);
    const int base = old_nnz;
    thrust::transform(row_offsets.begin() + old_rows + 1, row_offsets.end(), row_offsets.begin() + old_rows + 1,
        [base] PDHG_HOST_DEVICE (const int o) { return o + base; });
    ent_edge.resize(old_nnz + keys.size());
    thrust::lower_bound(ekey.begin(), ekey.end(), keys.begin(), keys.end(), ent_edge.begin() + old_nnz);
    thrust::transform(ent_edge.begin() + old_nnz, ent_edge.end(), coefs.begin(), ent_edge.begin() + old_nnz,
        [] PDHG_HOST_DEVICE (const int e, const float cf) { return cf > 0.0f ? e : ~e; });
    b.resize(old_rows + new_rows);
    thrust::copy(rhs.begin(), rhs.end(), b.begin() + old_rows);
    y.resize(old_rows + new_rows, 0.0f);
    y0.resize(old_rows + new_rows, 0.0f);
    y_best.resize(old_rows + new_rows, 0.0f);
}

// Three cycle inequalities per new triangle. Returns the number of new triangles.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_triangles(VectorType<int>& v1, VectorType<int>& v2, VectorType<int>& v3, const int hide)
{
    const int nt0 = v1.size();
    if (nt0 == 0) return 0;
    auto first = thrust::make_zip_iterator(thrust::make_tuple(v1.begin(), v2.begin(), v3.begin()));
    thrust::for_each(first, first + nt0, [] PDHG_HOST_DEVICE (thrust::tuple<int&,int&,int&> t) {
        int a = thrust::get<0>(t), b2 = thrust::get<1>(t), c2 = thrust::get<2>(t);
        if (a > b2) { const int s = a; a = b2; b2 = s; }
        if (b2 > c2) { const int s = b2; b2 = c2; c2 = s; }
        if (a > b2) { const int s = a; a = b2; b2 = s; }
        thrust::get<0>(t) = a; thrust::get<1>(t) = b2; thrust::get<2>(t) = c2;
    });
    auto last = thrust::remove_if(first, first + nt0, [] PDHG_HOST_DEVICE (const thrust::tuple<int,int,int>& t) {
        return thrust::get<0>(t) == thrust::get<1>(t) || thrust::get<1>(t) == thrust::get<2>(t);
    });
    thrust::sort(first, last);
    last = thrust::unique(first, last);
    int nt = std::distance(first, last);
    VectorType<int> na(nt), nb(nt), nc(nt);
    auto nfirst = thrust::make_zip_iterator(thrust::make_tuple(na.begin(), nb.begin(), nc.begin()));
    auto efirst = thrust::make_zip_iterator(thrust::make_tuple(tri_a.begin(), tri_b.begin(), tri_c.begin()));
    auto nlast = thrust::set_difference(first, first + nt, efirst, efirst + tri_a.size(), nfirst);
    nt = std::distance(nfirst, nlast);
    if (nt == 0) return 0;
    na.resize(nt); nb.resize(nt); nc.resize(nt);
    {   // keep the triangle list sorted
        VectorType<int> ma(tri_a.size() + nt), mb(tri_a.size() + nt), mc(tri_a.size() + nt);
        auto mfirst = thrust::make_zip_iterator(thrust::make_tuple(ma.begin(), mb.begin(), mc.begin()));
        thrust::merge(efirst, efirst + tri_a.size(), nfirst, nfirst + nt, mfirst);
        thrust::swap(tri_a, ma); thrust::swap(tri_b, mb); thrust::swap(tri_c, mc);
    }
    // entries: row 3t+k has +1 on pair k and -1 on the other two pairs (pairs ab, ac, bc)
    VectorType<long long> keys(9 * nt);
    VectorType<float> coefs(9 * nt);
    {
        const int* a_ptr = thrust::raw_pointer_cast(na.data());
        const int* b_ptr = thrust::raw_pointer_cast(nb.data());
        const int* c_ptr = thrust::raw_pointer_cast(nc.data());
        long long* k_ptr = thrust::raw_pointer_cast(keys.data());
        float* f_ptr = thrust::raw_pointer_cast(coefs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt),
            [a_ptr, b_ptr, c_ptr, k_ptr, f_ptr] PDHG_HOST_DEVICE (const int t) {
                const long long p[3] = {pdhg_detail::edge_key(a_ptr[t], b_ptr[t]),
                                        pdhg_detail::edge_key(a_ptr[t], c_ptr[t]),
                                        pdhg_detail::edge_key(b_ptr[t], c_ptr[t])};
                for (int r = 0; r < 3; ++r)
                    for (int q = 0; q < 3; ++q) {
                        k_ptr[9 * t + 3 * r + q] = p[q];
                        f_ptr[9 * t + 3 * r + q] = (q == r) ? 1.0f : -1.0f;
                    }
            });
    }
    add_edges(keys, hide);
    const int old_rows = num_rows();
    add_rows(keys, coefs, VectorType<int>(3 * nt, 3), VectorType<float>(3 * nt, 0.0f));
    tri_row0.resize(tri_row0.size() + nt);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt), tri_row0.end() - nt,
        [old_rows] PDHG_HOST_DEVICE (const int t) { return old_rows + 3 * t; });
    return nt;
}

// Two rows per star triangle (u, w, w'): x_uw' <= x_uw + x_ww' and x_uw <= x_uw' + x_ww' (the chords uw, uw' are the
// potentials of w, w' in the shortest path LP from u; the third triangle inequality is not needed for the cycle
// inequalities through u). Chords are added as hidden variables. Returns the number of new star triangles.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_star_triangles(VectorType<int>& u, VectorType<int>& w, VectorType<int>& w2)
{
    const int n0 = u.size();
    if (n0 == 0) return 0;
    auto first = thrust::make_zip_iterator(thrust::make_tuple(u.begin(), w.begin(), w2.begin()));
    thrust::for_each(first, first + n0, [] PDHG_HOST_DEVICE (thrust::tuple<int&,int&,int&> t) {
        if (thrust::get<1>(t) > thrust::get<2>(t)) { const int q = thrust::get<1>(t); thrust::get<1>(t) = thrust::get<2>(t); thrust::get<2>(t) = q; }
    });
    auto last = thrust::remove_if(first, first + n0, [] PDHG_HOST_DEVICE (const thrust::tuple<int,int,int>& t) {
        return thrust::get<0>(t) == thrust::get<1>(t) || thrust::get<0>(t) == thrust::get<2>(t) || thrust::get<1>(t) == thrust::get<2>(t);
    });
    thrust::sort(first, last);
    last = thrust::unique(first, last);
    int ns = std::distance(first, last);
    VectorType<int> nu(ns), nw(ns), nw2(ns);
    auto nfirst = thrust::make_zip_iterator(thrust::make_tuple(nu.begin(), nw.begin(), nw2.begin()));
    auto efirst = thrust::make_zip_iterator(thrust::make_tuple(star_u.begin(), star_w.begin(), star_w2.begin()));
    ns = std::distance(nfirst, thrust::set_difference(first, first + ns, efirst, efirst + star_u.size(), nfirst));
    if (ns == 0) return 0;
    nu.resize(ns); nw.resize(ns); nw2.resize(ns);
    {
        VectorType<int> mu(star_u.size() + ns), mw(star_u.size() + ns), mw2(star_u.size() + ns);
        auto mfirst = thrust::make_zip_iterator(thrust::make_tuple(mu.begin(), mw.begin(), mw2.begin()));
        thrust::merge(efirst, efirst + star_u.size(), nfirst, nfirst + ns, mfirst);
        thrust::swap(star_u, mu); thrust::swap(star_w, mw); thrust::swap(star_w2, mw2);
    }
    // row 2s: +uw' -uw -ww', row 2s + 1: +uw -uw' -ww'
    VectorType<long long> keys(6 * ns);
    VectorType<float> coefs(6 * ns);
    {
        const int* a_ptr = thrust::raw_pointer_cast(nu.data());
        const int* b_ptr = thrust::raw_pointer_cast(nw.data());
        const int* c_ptr = thrust::raw_pointer_cast(nw2.data());
        long long* k_ptr = thrust::raw_pointer_cast(keys.data());
        float* f_ptr = thrust::raw_pointer_cast(coefs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ns),
            [=] PDHG_HOST_DEVICE (const int t) {
                const long long uw = pdhg_detail::edge_key(a_ptr[t], b_ptr[t]), uw2 = pdhg_detail::edge_key(a_ptr[t], c_ptr[t]),
                                ww2 = pdhg_detail::edge_key(b_ptr[t], c_ptr[t]);
                k_ptr[6 * t] = uw2; k_ptr[6 * t + 1] = uw; k_ptr[6 * t + 2] = ww2;
                k_ptr[6 * t + 3] = uw; k_ptr[6 * t + 4] = uw2; k_ptr[6 * t + 5] = ww2;
                for (int q = 0; q < 6; ++q) f_ptr[6 * t + q] = (q % 3 == 0) ? 1.0f : -1.0f;
            });
    }
    add_edges(keys, 1);
    const int old_rows = num_rows();
    add_rows(keys, coefs, VectorType<int>(2 * ns, 3), VectorType<float>(2 * ns, 0.0f));
    star_row0.resize(star_row0.size() + ns);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ns), star_row0.end() - ns,
        [old_rows] PDHG_HOST_DEVICE (const int t) { return old_rows + 2 * t; });
    return ns;
}

// Rows sum_{p in B} x_p - x_l <= |B| - 1 for every lifted edge l of every factor. Edge indices of
// the factors refer to the directed edges of base_G (B) and lifted_G (L).
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_factor_rows(const LiftedCutFactors<VectorType>& f,
                                         const Graph<VectorType>& base_G, const Graph<VectorType>& lifted_G)
{
    if (f.num_factors == 0) return 0;
    const int nl = f.lifted_edge_idx.size();
    // factor of every lifted entry
    VectorType<int> lfac(nl);
    {
        const int* lo_ptr = thrust::raw_pointer_cast(f.lifted_offsets.data());
        int* lf_ptr = thrust::raw_pointer_cast(lfac.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(f.num_factors),
            [lo_ptr, lf_ptr] PDHG_HOST_DEVICE (const int k) { for (int q = lo_ptr[k]; q < lo_ptr[k + 1]; ++q) lf_ptr[q] = k; });
    }
    const int* bo_ptr = thrust::raw_pointer_cast(f.base_offsets.data());
    const int* lf_ptr = thrust::raw_pointer_cast(lfac.data());
    const int* bi_ptr = thrust::raw_pointer_cast(f.base_edge_idx.data());
    const int* li_ptr = thrust::raw_pointer_cast(f.lifted_edge_idx.data());
    const int* bt = thrust::raw_pointer_cast(base_G.get_tails().data());
    const int* bh = thrust::raw_pointer_cast(base_G.get_heads().data());
    const int* lt = thrust::raw_pointer_cast(lifted_G.get_tails().data());
    const int* lh = thrust::raw_pointer_cast(lifted_G.get_heads().data());
    // The separation finds the same factors again in later rounds (always when y_best did not change):
    // keep only rows not present yet, identified by a hash of the lifted edge and the set of base edges.
    VectorType<unsigned long long> h(nl);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nl), h.begin(),
        [=] PDHG_HOST_DEVICE (const int q) {
            const int k = lf_ptr[q];
            unsigned long long s = pdhg_detail::mix64((unsigned long long)pdhg_detail::edge_key(lt[li_ptr[q]], lh[li_ptr[q]]) ^ 0x5bd1e995ULL);
            for (int p = bo_ptr[k]; p < bo_ptr[k + 1]; ++p)
                s += pdhg_detail::mix64((unsigned long long)pdhg_detail::edge_key(bt[bi_ptr[p]], bh[bi_ptr[p]]));
            return s;
        });
    VectorType<int> kq(nl);   // kept rows (lifted entries), ascending
    int nk = 0;
    {
        VectorType<unsigned long long> hs(h);
        VectorType<int> idx(nl);
        thrust::sequence(idx.begin(), idx.end());
        thrust::stable_sort_by_key(hs.begin(), hs.end(), idx.begin());
        auto uend = thrust::unique_by_key(hs.begin(), hs.end(), idx.begin());
        const int nu = std::distance(hs.begin(), uend.first);
        VectorType<int> fresh(nu);
        thrust::binary_search(cf_hash.begin(), cf_hash.end(), hs.begin(), hs.begin() + nu, fresh.begin());
        auto first = thrust::make_zip_iterator(thrust::make_tuple(hs.begin(), idx.begin()));
        auto last = thrust::remove_if(first, first + nu, fresh.begin(), [] PDHG_HOST_DEVICE (const int present) { return present != 0; });
        nk = std::distance(first, last);
        if (nk == 0) return 0;
        VectorType<unsigned long long> merged(cf_hash.size() + nk);
        thrust::merge(cf_hash.begin(), cf_hash.end(), hs.begin(), hs.begin() + nk, merged.begin());
        thrust::swap(cf_hash, merged);
        thrust::copy(idx.begin(), idx.begin() + nk, kq.begin());
        kq.resize(nk);
        thrust::sort(kq.begin(), kq.end());
    }
    const int* kq_ptr = thrust::raw_pointer_cast(kq.data());
    VectorType<int> sizes(nk), offs(nk);
    thrust::transform(kq.begin(), kq.end(), sizes.begin(),
        [bo_ptr, lf_ptr] PDHG_HOST_DEVICE (const int q) { const int k = lf_ptr[q]; return bo_ptr[k + 1] - bo_ptr[k] + 1; });
    thrust::exclusive_scan(sizes.begin(), sizes.end(), offs.begin());
    const int nnz = (int)offs[nk - 1] + (int)sizes[nk - 1];
    VectorType<long long> keys(nnz);
    VectorType<float> coefs(nnz);
    VectorType<float> rhs(nk);
    {
        const int* of_ptr = thrust::raw_pointer_cast(offs.data());
        long long* k_ptr = thrust::raw_pointer_cast(keys.data());
        float* c_ptr = thrust::raw_pointer_cast(coefs.data());
        float* r_ptr = thrust::raw_pointer_cast(rhs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nk),
            [=] PDHG_HOST_DEVICE (const int i) {
                const int q = kq_ptr[i], k = lf_ptr[q];
                int o = of_ptr[i];
                for (int p = bo_ptr[k]; p < bo_ptr[k + 1]; ++p, ++o) {
                    k_ptr[o] = pdhg_detail::edge_key(bt[bi_ptr[p]], bh[bi_ptr[p]]); c_ptr[o] = 1.0f;
                }
                k_ptr[o] = pdhg_detail::edge_key(lt[li_ptr[q]], lh[li_ptr[q]]); c_ptr[o] = -1.0f;
                r_ptr[i] = (float)(bo_ptr[k + 1] - bo_ptr[k] - 1);
            });
    }
    add_edges(keys);
    const int old_rows = num_rows();
    add_rows(keys, coefs, sizes, rhs);
    {   // row ranges of the factors with kept rows (the kept rows of a factor are consecutive)
        VectorType<int> rb(f.num_factors), re(f.num_factors);
        thrust::lower_bound(kq.begin(), kq.end(), f.lifted_offsets.begin(), f.lifted_offsets.end() - 1, rb.begin());
        thrust::lower_bound(kq.begin(), kq.end(), f.lifted_offsets.begin() + 1, f.lifted_offsets.end(), re.begin());
        auto shift = [old_rows] PDHG_HOST_DEVICE (const int r) { return old_rows + r; };
        thrust::transform(rb.begin(), rb.end(), rb.begin(), shift);
        thrust::transform(re.begin(), re.end(), re.begin(), shift);
        auto src = thrust::make_zip_iterator(thrust::make_tuple(rb.begin(), re.begin()));
        const int old_f = cf_row_begin.size();
        cf_row_begin.resize(old_f + f.num_factors);
        cf_row_end.resize(old_f + f.num_factors);
        auto dst = thrust::make_zip_iterator(thrust::make_tuple(cf_row_begin.begin() + old_f, cf_row_end.begin() + old_f));
        auto dend = thrust::copy_if(src, src + f.num_factors, dst,
            [] PDHG_HOST_DEVICE (const thrust::tuple<int,int>& r) { return thrust::get<0>(r) < thrust::get<1>(r); });
        const int nf = std::distance(dst, dend);
        cf_row_begin.resize(old_f + nf);
        cf_row_end.resize(old_f + nf);
    }
    return nk;
}

// Facets of the clique partitioning polytope CP(K4) beyond triangles: for a 4-clique with hub h,
// sum of the 3 rim pairs - sum of the 3 spokes <= 1 (h joined with two rim nodes joins them).
// Candidates are 4-cliques of two triangles with rows that share an edge (at most max_per_edge
// triangles per edge); rows are added for the hubs whose inequality the current x violates by more
// than min_violation (cutting planes). Returns the number of new rows.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_k4_rows(const int max_per_edge, const float min_violation)
{
    const int nt = tri_a.size();
    if (nt < 2 || max_per_edge < 2) return 0;
    const int* ta = thrust::raw_pointer_cast(tri_a.data());
    const int* tb = thrust::raw_pointer_cast(tri_b.data());
    const int* tc = thrust::raw_pointer_cast(tri_c.data());
    // (edge, third node) records of all triangles, grouped by edge
    VectorType<long long> pkey(3 * nt);
    VectorType<int> third(3 * nt);
    {
        long long* k_ptr = thrust::raw_pointer_cast(pkey.data());
        int* o_ptr = thrust::raw_pointer_cast(third.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt),
            [ta, tb, tc, k_ptr, o_ptr] PDHG_HOST_DEVICE (const int t) {
                k_ptr[3 * t] = pdhg_detail::edge_key(ta[t], tb[t]);     o_ptr[3 * t] = tc[t];
                k_ptr[3 * t + 1] = pdhg_detail::edge_key(ta[t], tc[t]); o_ptr[3 * t + 1] = tb[t];
                k_ptr[3 * t + 2] = pdhg_detail::edge_key(tb[t], tc[t]); o_ptr[3 * t + 2] = ta[t];
            });
    }
    thrust::sort_by_key(pkey.begin(), pkey.end(), third.begin());
    VectorType<long long> gkey(3 * nt);
    VectorType<int> gsize(3 * nt);
    auto rend = thrust::reduce_by_key(pkey.begin(), pkey.end(), thrust::make_constant_iterator(1), gkey.begin(), gsize.begin());
    const int ng = std::distance(gkey.begin(), rend.first);
    VectorType<int> gstart(ng), npairs(ng), poff(ng);
    thrust::exclusive_scan(gsize.begin(), gsize.begin() + ng, gstart.begin());
    thrust::transform(gsize.begin(), gsize.begin() + ng, npairs.begin(),
        [max_per_edge] PDHG_HOST_DEVICE (const int gs) { const int mm = gs < max_per_edge ? gs : max_per_edge; return mm * (mm - 1) / 2; });
    thrust::exclusive_scan(npairs.begin(), npairs.end(), poff.begin());
    const int total = ng > 0 ? (int)poff[ng - 1] + (int)npairs[ng - 1] : 0;
    if (total == 0) return 0;
    // candidate quadruples (sorted), invalid if the closing pair is no variable
    VectorType<int> qa(total), qb(total), qc(total), qd(total);
    {
        const long long* gk = thrust::raw_pointer_cast(gkey.data());
        const int* gs = thrust::raw_pointer_cast(gstart.data());
        const int* gz = thrust::raw_pointer_cast(gsize.data());
        const int* po = thrust::raw_pointer_cast(poff.data());
        const int* th = thrust::raw_pointer_cast(third.data());
        const long long* ek = thrust::raw_pointer_cast(ekey.data());
        const int ne = ekey.size();
        int* qa_ptr = thrust::raw_pointer_cast(qa.data());
        int* qb_ptr = thrust::raw_pointer_cast(qb.data());
        int* qc_ptr = thrust::raw_pointer_cast(qc.data());
        int* qd_ptr = thrust::raw_pointer_cast(qd.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ng),
            [=] PDHG_HOST_DEVICE (const int grp) {
                const int a = pdhg_detail::key_first(gk[grp]), b2 = pdhg_detail::key_second(gk[grp]);
                const int mm = gz[grp] < max_per_edge ? gz[grp] : max_per_edge;
                int out = po[grp];
                for (int p = 0; p < mm; ++p)
                    for (int q = p + 1; q < mm; ++q, ++out) {
                        const int c2 = th[gs[grp] + p], d2 = th[gs[grp] + q];
                        const long long key = pdhg_detail::edge_key(c2, d2);
                        int lo = 0, hi = ne;
                        while (lo < hi) { const int mid = (lo + hi) / 2; if (ek[mid] < key) lo = mid + 1; else hi = mid; }
                        if (!(lo < ne && ek[lo] == key)) { qa_ptr[out] = -1; continue; }
                        int v[4] = {a, b2, c2, d2};
                        for (int i1 = 1; i1 < 4; ++i1)
                            for (int i2 = i1; i2 > 0 && v[i2 - 1] > v[i2]; --i2) { const int tmp = v[i2]; v[i2] = v[i2 - 1]; v[i2 - 1] = tmp; }
                        qa_ptr[out] = v[0]; qb_ptr[out] = v[1]; qc_ptr[out] = v[2]; qd_ptr[out] = v[3];
                    }
            });
    }
    auto qfirst = thrust::make_zip_iterator(thrust::make_tuple(qa.begin(), qb.begin(), qc.begin(), qd.begin()));
    auto qlast = thrust::remove_if(qfirst, qfirst + total,
        [] PDHG_HOST_DEVICE (const thrust::tuple<int,int,int,int>& q) { return thrust::get<0>(q) < 0; });
    thrust::sort(qfirst, qlast);
    qlast = thrust::unique(qfirst, qlast);
    int nc = std::distance(qfirst, qlast);
    {   // drop 4-cliques that already have K4 rows
        VectorType<int> da(nc), db(nc), dc(nc), dd(nc);
        auto dfirst = thrust::make_zip_iterator(thrust::make_tuple(da.begin(), db.begin(), dc.begin(), dd.begin()));
        auto efirst = thrust::make_zip_iterator(thrust::make_tuple(k4_a.begin(), k4_b.begin(), k4_c.begin(), k4_d.begin()));
        auto dlast = thrust::set_difference(qfirst, qfirst + nc, efirst, efirst + k4_a.size(), dfirst);
        nc = std::distance(dfirst, dlast);
        thrust::swap(qa, da); thrust::swap(qb, db); thrust::swap(qc, dc); thrust::swap(qd, dd);
    }
    if (nc == 0) return 0;
    // violation of the 4 hub inequalities at the current x; bit h of mask: hub h violated
    VectorType<int> mask(nc);
    {
        const int* qa_ptr = thrust::raw_pointer_cast(qa.data());
        const int* qb_ptr = thrust::raw_pointer_cast(qb.data());
        const int* qc_ptr = thrust::raw_pointer_cast(qc.data());
        const int* qd_ptr = thrust::raw_pointer_cast(qd.data());
        const long long* ek = thrust::raw_pointer_cast(ekey.data());
        const float* x_ptr = thrust::raw_pointer_cast(x.data());
        const int ne = ekey.size();
        const float mv = min_violation;
        int* m_ptr = thrust::raw_pointer_cast(mask.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nc),
            [=] PDHG_HOST_DEVICE (const int q) {
                const int v[4] = {qa_ptr[q], qb_ptr[q], qc_ptr[q], qd_ptr[q]};
                float xp[4][4];
                for (int i1 = 0; i1 < 4; ++i1)
                    for (int i2 = i1 + 1; i2 < 4; ++i2) {
                        const long long key = pdhg_detail::edge_key(v[i1], v[i2]);
                        int lo = 0, hi = ne;
                        while (lo < hi) { const int mid = (lo + hi) / 2; if (ek[mid] < key) lo = mid + 1; else hi = mid; }
                        xp[i1][i2] = xp[i2][i1] = x_ptr[lo];
                    }
                int msk = 0;
                for (int h = 0; h < 4; ++h) {
                    float rim = 0.0f, spokes = 0.0f;
                    for (int i1 = 0; i1 < 4; ++i1) {
                        if (i1 == h) continue;
                        spokes += xp[h][i1];
                        for (int i2 = i1 + 1; i2 < 4; ++i2)
                            if (i2 != h) rim += xp[i1][i2];
                    }
                    if (rim - spokes - 1.0f > mv) msk |= 1 << h;
                }
                m_ptr[q] = msk;
            });
    }
    // keep the cliques with a violated hub, remember them, and write one row per violated hub
    VectorType<int> nrows(nc), roff(nc);
    thrust::transform(mask.begin(), mask.end(), nrows.begin(),
        [] PDHG_HOST_DEVICE (const int msk) { return (msk & 1) + (msk >> 1 & 1) + (msk >> 2 & 1) + (msk >> 3 & 1); });
    thrust::exclusive_scan(nrows.begin(), nrows.end(), roff.begin());
    const int nr = (int)roff[nc - 1] + (int)nrows[nc - 1];
    if (nr == 0) return 0;
    {
        VectorType<int> ka(nc), kb(nc), kc(nc), kd(nc);
        auto src = thrust::make_zip_iterator(thrust::make_tuple(qa.begin(), qb.begin(), qc.begin(), qd.begin()));
        auto dst = thrust::make_zip_iterator(thrust::make_tuple(ka.begin(), kb.begin(), kc.begin(), kd.begin()));
        auto dend = thrust::copy_if(src, src + nc, mask.begin(), dst, [] PDHG_HOST_DEVICE (const int msk) { return msk != 0; });
        const int nk = std::distance(dst, dend);
        const int old = k4_a.size();
        VectorType<int> ma(old + nk), mb(old + nk), mc(old + nk), md(old + nk);
        auto efirst = thrust::make_zip_iterator(thrust::make_tuple(k4_a.begin(), k4_b.begin(), k4_c.begin(), k4_d.begin()));
        auto mfirst = thrust::make_zip_iterator(thrust::make_tuple(ma.begin(), mb.begin(), mc.begin(), md.begin()));
        thrust::merge(efirst, efirst + old, dst, dst + nk, mfirst);
        thrust::swap(k4_a, ma); thrust::swap(k4_b, mb); thrust::swap(k4_c, mc); thrust::swap(k4_d, md);
    }
    VectorType<long long> keys(6 * nr);
    VectorType<float> coefs(6 * nr);
    {
        const int* qa_ptr = thrust::raw_pointer_cast(qa.data());
        const int* qb_ptr = thrust::raw_pointer_cast(qb.data());
        const int* qc_ptr = thrust::raw_pointer_cast(qc.data());
        const int* qd_ptr = thrust::raw_pointer_cast(qd.data());
        const int* m_ptr = thrust::raw_pointer_cast(mask.data());
        const int* ro = thrust::raw_pointer_cast(roff.data());
        long long* k_ptr = thrust::raw_pointer_cast(keys.data());
        float* f_ptr = thrust::raw_pointer_cast(coefs.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nc),
            [=] PDHG_HOST_DEVICE (const int q) {
                const int v[4] = {qa_ptr[q], qb_ptr[q], qc_ptr[q], qd_ptr[q]};
                int row = ro[q];
                for (int h = 0; h < 4; ++h) {
                    if (!(m_ptr[q] >> h & 1)) continue;
                    int o = 6 * row;
                    for (int i1 = 0; i1 < 4; ++i1)
                        for (int i2 = i1 + 1; i2 < 4; ++i2, ++o) {
                            k_ptr[o] = pdhg_detail::edge_key(v[i1], v[i2]);
                            f_ptr[o] = (i1 == h || i2 == h) ? -1.0f : 1.0f;
                        }
                    ++row;
                }
            });
    }
    add_rows(keys, coefs, VectorType<int>(nr, 6), VectorType<float>(nr, 1.0f));
    return nr;
}

// Primal cycle separation. Rounding x at 1/2 gives the joined variables; a variable with x >= 1/2
// whose endpoints are connected by joined variables violates the cycle inequality of the cycle it
// closes with such a path (by 1 for integral x). At an LP optimum of the separated rows x is often
// (nearly) integral with such violations, which RAMA's cycle search on the reduced costs cannot see:
// they come from boundaries that do not close (dangling cut curves), and the cycles around their
// ends are long (on BSDS 80x80: >= 16 edges, mostly >= 30). Paths are taken in a BFS forest of the
// joined graph (frontier expansion from the smallest node of every component), cycles of at most
// max_len edges are fan-triangulated from an endpoint of the violated variable (the chords become
// variables) and added, most violated first, at most max_triangles triangles. Fans from the lowest
// common ancestor share triangles between cycles but are much worse (crop 80x80: -993.0 vs -961.3):
// the shared chords end up in many rows, which makes their PDHG steps small. Returns the number of
// new triangles.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_primal_cycles(const int max_len, const int max_triangles, const int seed)
{
    const int m = num_edges(), n = num_nodes;
    if (m == 0) return 0;
    const long long* ek = thrust::raw_pointer_cast(ekey.data());
    const float* x_ptr = thrust::raw_pointer_cast(x.data());
    // joined variables in both directions, sorted by tail
    VectorType<int> jidx(m);
    auto jend = thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), jidx.begin(),
        [x_ptr] PDHG_HOST_DEVICE (const int e) { return x_ptr[e] < 0.5f; });
    const int nj = std::distance(jidx.begin(), jend);
    if (nj == 0) return 0;
    VectorType<int> jt(2 * nj), jh(2 * nj), je(2 * nj);
    {
        const int* ji = thrust::raw_pointer_cast(jidx.data());
        int* t_ptr = thrust::raw_pointer_cast(jt.data());
        int* h_ptr = thrust::raw_pointer_cast(jh.data());
        int* e_ptr = thrust::raw_pointer_cast(je.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nj),
            [=] PDHG_HOST_DEVICE (const int q) {
                const int e = ji[q], a = pdhg_detail::key_first(ek[e]), b2 = pdhg_detail::key_second(ek[e]);
                t_ptr[2 * q] = a; h_ptr[2 * q] = b2; e_ptr[2 * q] = e;
                t_ptr[2 * q + 1] = b2; h_ptr[2 * q + 1] = a; e_ptr[2 * q + 1] = e;
            });
    }
    {
        auto vals = thrust::make_zip_iterator(thrust::make_tuple(jh.begin(), je.begin()));
        thrust::sort_by_key(jt.begin(), jt.end(), vals);
    }
    VectorType<int> off(n + 1);
    thrust::lower_bound(jt.begin(), jt.end(), thrust::make_counting_iterator(0), thrust::make_counting_iterator(n + 1), off.begin());
    const VectorType<int> label = connected_components::compute_cc<VectorType>(n, jt, jh);
    const int* lab = thrust::raw_pointer_cast(label.data());
    // violated variables: x >= 1/2, endpoints in one component
    VectorType<int> cand(m);
    auto cend = thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), cand.begin(),
        [=] PDHG_HOST_DEVICE (const int e) {
            return x_ptr[e] >= 0.5f && lab[pdhg_detail::key_first(ek[e])] == lab[pdhg_detail::key_second(ek[e])];
        });
    const int nc = std::distance(cand.begin(), cend);
    if (nc == 0) return 0;
    // BFS forest of the joined graph: depth, parent and the x of the edge to the parent
    VectorType<int> depth(n, -1), parent(n, -1);
    VectorType<float> parent_x(n, 0.0f);
    int* d_ptr = thrust::raw_pointer_cast(depth.data());
    int* p_ptr = thrust::raw_pointer_cast(parent.data());
    float* px_ptr = thrust::raw_pointer_cast(parent_x.data());
    const int* o_ptr = thrust::raw_pointer_cast(off.data());
    const int* jh_ptr = thrust::raw_pointer_cast(jh.data());
    const int* je_ptr = thrust::raw_pointer_cast(je.data());
    VectorType<int> frontier(n);
    if (seed == 0)
    {
        auto fend = thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(n), frontier.begin(),
            [=] PDHG_HOST_DEVICE (const int v) { return lab[v] == v && o_ptr[v + 1] > o_ptr[v]; });
        frontier.resize(std::distance(frontier.begin(), fend));
    }
    else
    {
        // root of each component: the node with the smallest hash (another BFS forest, other cycles)
        VectorType<int> cl(n);
        VectorType<unsigned long long> hk(n);
        auto in = thrust::make_counting_iterator(0);
        auto out = thrust::make_zip_iterator(thrust::make_tuple(cl.begin(), hk.begin()));
        const unsigned long long s = (unsigned long long)seed;
        auto oend = thrust::transform_if(in, in + n, out,
            [=] PDHG_HOST_DEVICE (const int v) {
                return thrust::make_tuple(lab[v], ((pdhg_detail::mix64(((unsigned long long)v << 16) ^ s) >> 32) << 32) | (unsigned long long)v);
            },
            [=] PDHG_HOST_DEVICE (const int v) { return o_ptr[v + 1] > o_ptr[v]; });
        const int nr = std::distance(out, oend);
        thrust::sort_by_key(cl.begin(), cl.begin() + nr, hk.begin());
        VectorType<unsigned long long> rk(nr);
        auto rend = thrust::reduce_by_key(cl.begin(), cl.begin() + nr, hk.begin(), thrust::make_discard_iterator(), rk.begin(),
            thrust::equal_to<int>(), thrust::minimum<unsigned long long>());
        const int nroots = std::distance(rk.begin(), rend.second);
        frontier.resize(nroots);
        thrust::transform(rk.begin(), rk.begin() + nroots, frontier.begin(),
            [] PDHG_HOST_DEVICE (const unsigned long long k) { return (int)(k & 0xffffffffULL); });
    }
    thrust::for_each(frontier.begin(), frontier.end(), [=] PDHG_HOST_DEVICE (const int v) { d_ptr[v] = 0; });
    for (int level = 0; !frontier.empty(); ++level)
    {
        const int nf = frontier.size();
        VectorType<int> pos(nf + 1, 0);
        const int* f_ptr = thrust::raw_pointer_cast(frontier.data());
        thrust::transform(frontier.begin(), frontier.end(), pos.begin(),
            [=] PDHG_HOST_DEVICE (const int v) { return o_ptr[v + 1] - o_ptr[v]; });
        thrust::exclusive_scan(pos.begin(), pos.end(), pos.begin());
        const int total = pos[nf];
        VectorType<int> nb(total), via(total);
        int* nb_ptr = thrust::raw_pointer_cast(nb.data());
        int* via_ptr = thrust::raw_pointer_cast(via.data());
        const int* pos_ptr = thrust::raw_pointer_cast(pos.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [=] PDHG_HOST_DEVICE (const int i) {
                const int v = f_ptr[i];
                for (int q = o_ptr[v], o = pos_ptr[i]; q < o_ptr[v + 1]; ++q, ++o) {
                    const int w = jh_ptr[q];
                    nb_ptr[o] = d_ptr[w] < 0 ? w : -1;
                    via_ptr[o] = q;
                }
            });
        auto first = thrust::make_zip_iterator(thrust::make_tuple(nb.begin(), via.begin()));
        auto last = thrust::remove_if(first, first + total, [] PDHG_HOST_DEVICE (const thrust::tuple<int,int>& t) { return thrust::get<0>(t) < 0; });
        const int nn = std::distance(first, last);
        thrust::sort(first, last);
        auto uend = thrust::unique_by_key(nb.begin(), nb.begin() + nn, via.begin());
        const int nu = std::distance(nb.begin(), uend.first);
        const int* vq = thrust::raw_pointer_cast(via.data());
        const int* jt_ptr = thrust::raw_pointer_cast(jt.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nu),
            [=] PDHG_HOST_DEVICE (const int i) {
                const int w = nb_ptr[i], q = vq[i];
                d_ptr[w] = level + 1; p_ptr[w] = jt_ptr[q]; px_ptr[w] = x_ptr[je_ptr[q]];
            });
        nb.resize(nu);
        thrust::swap(frontier, nb);
    }
    // cycle length and violation along the tree path
    VectorType<int> clen(nc);
    VectorType<float> cviol(nc);
    {
        const int* c_ptr = thrust::raw_pointer_cast(cand.data());
        int* l_ptr = thrust::raw_pointer_cast(clen.data());
        float* v_ptr = thrust::raw_pointer_cast(cviol.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nc),
            [=] PDHG_HOST_DEVICE (const int i) {
                const int e = c_ptr[i];
                int a = pdhg_detail::key_first(ek[e]), b2 = pdhg_detail::key_second(ek[e]), len = 0;
                float s = 0.0f;
                while (d_ptr[a] > d_ptr[b2]) { s += px_ptr[a]; a = p_ptr[a]; ++len; }
                while (d_ptr[b2] > d_ptr[a]) { s += px_ptr[b2]; b2 = p_ptr[b2]; ++len; }
                while (a != b2) { s += px_ptr[a] + px_ptr[b2]; a = p_ptr[a]; b2 = p_ptr[b2]; len += 2; }
                l_ptr[i] = len + 1;
                v_ptr[i] = x_ptr[e] - s;
            });
    }
    // keep short and violated cycles, most violated first, within the triangle budget
    {
        const int ml = max_len;
        auto first = thrust::make_zip_iterator(thrust::make_tuple(cviol.begin(), clen.begin(), cand.begin()));
        auto last = thrust::remove_if(first, first + nc, [ml] PDHG_HOST_DEVICE (const thrust::tuple<float,int,int>& t) {
            return thrust::get<1>(t) > ml || thrust::get<0>(t) < 1e-3f;
        });
        const int nk = std::distance(first, last);
        if (nk == 0) return 0;
        thrust::sort(first, last, [] PDHG_HOST_DEVICE (const thrust::tuple<float,int,int>& p, const thrust::tuple<float,int,int>& q) {
            return thrust::get<0>(p) > thrust::get<0>(q) || (thrust::get<0>(p) == thrust::get<0>(q) && thrust::get<1>(p) < thrust::get<1>(q));
        });
        cviol.resize(nk); clen.resize(nk); cand.resize(nk);
    }
    const int nk = cand.size();
    VectorType<int> toff(nk + 1, 0);
    thrust::transform(clen.begin(), clen.end(), toff.begin(), [] PDHG_HOST_DEVICE (const int L) { return L - 2; });
    thrust::exclusive_scan(toff.begin(), toff.end(), toff.begin());
    int keep = nk;
    if (max_triangles > 0 && (int)toff[nk] > max_triangles)
        keep = std::max(1, (int)(thrust::upper_bound(toff.begin(), toff.end(), max_triangles) - toff.begin()) - 1);
    const int ntri = toff[keep];
    VectorType<int> v1(ntri), v2(ntri), v3(ntri), pathbuf(ntri + 2 * keep);
    {
        const int* c_ptr = thrust::raw_pointer_cast(cand.data());
        const int* to_ptr = thrust::raw_pointer_cast(toff.data());
        int* a1 = thrust::raw_pointer_cast(v1.data());
        int* a2 = thrust::raw_pointer_cast(v2.data());
        int* a3 = thrust::raw_pointer_cast(v3.data());
        int* pb = thrust::raw_pointer_cast(pathbuf.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(keep),
            [=] PDHG_HOST_DEVICE (const int i) {
                // path nodes w_0 = u, ..., w_du = lca, ..., w_k = v (k = cycle length - 1)
                const int e = c_ptr[i];
                const int u = pdhg_detail::key_first(ek[e]), v = pdhg_detail::key_second(ek[e]);
                int* w = pb + to_ptr[i] + 2 * i;
                const int k = to_ptr[i + 1] - to_ptr[i] + 1;
                int a = u, b2 = v, du = 0, dv = 0;
                while (d_ptr[a] > d_ptr[b2]) { a = p_ptr[a]; ++du; }
                while (d_ptr[b2] > d_ptr[a]) { b2 = p_ptr[b2]; ++dv; }
                while (a != b2) { a = p_ptr[a]; b2 = p_ptr[b2]; ++du; ++dv; }
                a = u;
                for (int j = 0; j <= du; ++j) { w[j] = a; a = p_ptr[a]; }
                b2 = v;
                for (int j = 0; j < dv; ++j) { w[k - j] = b2; b2 = p_ptr[b2]; }
                for (int j = 1; j < k; ++j) { const int t = to_ptr[i] + j - 1; a1[t] = u; a2[t] = w[j]; a3[t] = w[j + 1]; }
            });
    }
    return add_triangles(v1, v2, v3, 1);
}

// Band stars: for a cut variable e = uv (x >= 1/2, not hidden) whose endpoints are joined, the cycle inequalities
// x_e <= x(P) of all joined u-v paths P in the band R = {w : d_u(w) + d_v(w) <= D + s} (hop distances in the joined
// graph of the visible variables with x < 1/2, D = d_u(v), s = max(slack, slack_ratio * D)) at once: the star
// triangulation from u, star triangles (u, w, w') for every joined edge ww' in R with hidden chords uw (the chord x_uw
// is the potential of w in the shortest path LP from u; two rows per star triangle, add_star_triangles). A single
// cycle around a contour is satisfied by cutting one more of its edges, which moves the open boundary; the band makes
// the LP pay for extending it by s / 2 hops at once. A pseudo-random subset of the candidates (another one every
// round). Returns the number of new star triangles.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::add_band_stars(const pdhg_band_options& band, const int round)
{
    const int m = num_edges(), n = num_nodes;
    if (m == 0) return 0;
    const int slack = band.slack, max_cand = band.candidates, max_region = band.max_band_edges;
    const long long max_total = band.triangles;
    const float slack_ratio = band.slack_ratio;
    const long long* ek = thrust::raw_pointer_cast(ekey.data());
    const float* x_ptr = thrust::raw_pointer_cast(x.data());
    const int* h_ptr = thrust::raw_pointer_cast(hidden.data());
    // joined visible variables in both directions (sparse bands: base edges and 1 / sparse of the others), CSR by tail
    const long long* bk_ptr = thrust::raw_pointer_cast(base_keys.data());
    const int nbk = base_keys.size();
    const unsigned long long sp = band.sparse > 0 ? band.sparse : 0;
    VectorType<int> jidx(m);
    jidx.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), jidx.begin(),
        [=] PDHG_HOST_DEVICE (const int e) {
            return x_ptr[e] < 0.5f && !h_ptr[e] && (sp == 0 || pdhg_detail::sorted_contains(bk_ptr, nbk, ek[e]) ||
                pdhg_detail::mix64((unsigned long long)ek[e] ^ 0x9e3779b97f4a7c15ULL) % sp == 0);
        }), jidx.end());
    const int nj = jidx.size();
    if (nj == 0) return 0;
    VectorType<int> jt(2 * nj), jh(2 * nj);
    {
        const int* ji = thrust::raw_pointer_cast(jidx.data());
        int* t_ptr = thrust::raw_pointer_cast(jt.data());
        int* hh_ptr = thrust::raw_pointer_cast(jh.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nj),
            [=] PDHG_HOST_DEVICE (const int q) {
                const int a = pdhg_detail::key_first(ek[ji[q]]), b2 = pdhg_detail::key_second(ek[ji[q]]);
                t_ptr[2 * q] = a; hh_ptr[2 * q] = b2; t_ptr[2 * q + 1] = b2; hh_ptr[2 * q + 1] = a;
            });
    }
    thrust::sort_by_key(jt.begin(), jt.end(), jh.begin());
    VectorType<int> off(n + 1);
    thrust::lower_bound(jt.begin(), jt.end(), thrust::make_counting_iterator(0), thrust::make_counting_iterator(n + 1), off.begin());
    const VectorType<int> label = connected_components::compute_cc<VectorType>(n, jt, jh);
    const int* lab = thrust::raw_pointer_cast(label.data());
    // candidates, a pseudo-random subset of at most max_cand
    VectorType<int> cand(m);
    cand.erase(thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), cand.begin(),
        [=] PDHG_HOST_DEVICE (const int e) {
            return x_ptr[e] >= 0.5f && !h_ptr[e] && lab[pdhg_detail::key_first(ek[e])] == lab[pdhg_detail::key_second(ek[e])];
        }), cand.end());
    const int ncand_all = cand.size();
    if (ncand_all == 0) return 0;
    if (ncand_all > max_cand)
    {
        VectorType<unsigned long long> hk(ncand_all);
        const unsigned long long rs = (unsigned long long)(round + 1) << 40;
        thrust::transform(cand.begin(), cand.end(), hk.begin(),
            [rs] PDHG_HOST_DEVICE (const int e) { return pdhg_detail::mix64((unsigned long long)e ^ rs); });
        thrust::sort_by_key(hk.begin(), hk.end(), cand.begin());
    }
    if (ncand_all > max_cand)
        cand.resize(max_cand);
    const int ncand = cand.size();
    const int* o_ptr = thrust::raw_pointer_cast(off.data());
    const int* a_ptr = thrust::raw_pointer_cast(jh.data());
    VectorType<int> t1, t2, t3;
    long long total = 0, sum_d = 0;
    int used = 0, reached = 0;
    const int chunk = 256;
    for (int c0 = 0; c0 < ncand && total < max_total; c0 += chunk)
    {
        const int k = std::min(chunk, ncand - c0);
        VectorType<int> su(k), sv(k), lim(k, band.max_dist > 0 ? band.max_dist : 1 << 20), none(k, -1);
        {
            const int* cp = thrust::raw_pointer_cast(cand.data()) + c0;
            auto out = thrust::make_zip_iterator(thrust::make_tuple(su.begin(), sv.begin()));
            thrust::transform(cp, cp + k, out, [=] PDHG_HOST_DEVICE (const int e) {
                return thrust::make_tuple(pdhg_detail::key_first(ek[e]), pdhg_detail::key_second(ek[e]));
            });
        }
        VectorType<long long> ukey, vkey;
        VectorType<int> udist, vdist;
        pdhg_detail::band_bfs<VectorType>(off, jh, su, sv, lim, slack, slack_ratio, ukey, udist);
        // D_c = d_u(v_c) (lim[c] = D_c + slack once v_c was reached)
        VectorType<int> D(k);
        {
            const int* sv_ptr = thrust::raw_pointer_cast(sv.data());
            const long long* uk_ptr = thrust::raw_pointer_cast(ukey.data());
            const int* ud_ptr = thrust::raw_pointer_cast(udist.data());
            const long long nu = ukey.size();
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(k), D.begin(),
                [=] PDHG_HOST_DEVICE (const int c) {
                    const long long key = ((long long)c << 32) | (long long)sv_ptr[c];
                    long long lo = 0, hi = nu;
                    while (lo < hi) { const long long mid = (lo + hi) / 2; if (uk_ptr[mid] < key) lo = mid + 1; else hi = mid; }
                    return lo < nu && uk_ptr[lo] == key ? ud_ptr[lo] : -1;
                });
        }
        if (verbose)
        {
            reached += thrust::count_if(D.begin(), D.end(), [] PDHG_HOST_DEVICE (const int d) { return d > 0; });
            sum_d += thrust::transform_reduce(D.begin(), D.end(), [] PDHG_HOST_DEVICE (const int d) -> long long { return d > 0 ? d : 0; },
                                              0LL, thrust::plus<long long>());
        }
        // lim = D + slack of the candidate after the first search
        VectorType<int> vlim(k);
        thrust::transform(D.begin(), D.end(), lim.begin(), vlim.begin(),
            [] PDHG_HOST_DEVICE (const int d, const int l) { return d > 0 ? l : 0; });
        pdhg_detail::band_bfs<VectorType>(off, jh, sv, none, vlim, slack, slack_ratio, vkey, vdist);
        // band nodes: in both searches, d_u + d_v <= D + slack, not the root u
        VectorType<long long> rkey(std::min(ukey.size(), vkey.size()));
        VectorType<int> rdu(rkey.size()), rdv(rkey.size());
        const int nr0 = std::distance(rkey.begin(),
            thrust::set_intersection_by_key(ukey.begin(), ukey.end(), vkey.begin(), vkey.end(), udist.begin(), rkey.begin(), rdu.begin()).first);
        thrust::set_intersection_by_key(vkey.begin(), vkey.end(), ukey.begin(), ukey.end(), vdist.begin(), rkey.begin(), rdv.begin());
        {
            const int* D_ptr = thrust::raw_pointer_cast(D.data());
            const int* vl_ptr = thrust::raw_pointer_cast(vlim.data());
            const int* su_ptr = thrust::raw_pointer_cast(su.data());
            auto first = thrust::make_zip_iterator(thrust::make_tuple(rkey.begin(), rdu.begin(), rdv.begin()));
            const int nr = std::distance(first, thrust::remove_if(first, first + nr0,
                [=] PDHG_HOST_DEVICE (const thrust::tuple<long long,int,int>& t) {
                    const int c = (int)(thrust::get<0>(t) >> 32), w = (int)(thrust::get<0>(t) & 0xffffffffLL);
                    return D_ptr[c] <= 0 || w == su_ptr[c] || thrust::get<1>(t) + thrust::get<2>(t) > vl_ptr[c];
                }));
            rkey.resize(nr);
        }
        const int nr = rkey.size();
        if (nr == 0) continue;
        // band edges ww' (w < w') per band node, then per candidate
        const long long* rk_ptr = thrust::raw_pointer_cast(rkey.data());
        VectorType<int> ecount(nr);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nr), ecount.begin(),
            [=] PDHG_HOST_DEVICE (const int i) {
                const long long c = rk_ptr[i] >> 32;
                const int w = (int)(rk_ptr[i] & 0xffffffffLL);
                int cnt = 0;
                for (int q = o_ptr[w]; q < o_ptr[w + 1]; ++q)
                    if (a_ptr[q] > w && pdhg_detail::sorted_contains(rk_ptr, nr, (c << 32) | (long long)a_ptr[q])) ++cnt;
                return cnt;
            });
        VectorType<int> ccount(k, 0), cid(k);
        {
            VectorType<int> rc(nr);
            thrust::transform(rkey.begin(), rkey.end(), rc.begin(), [] PDHG_HOST_DEVICE (const long long key) { return (int)(key >> 32); });
            VectorType<int> csum(k);
            const int ng = std::distance(cid.begin(), thrust::reduce_by_key(rc.begin(), rc.end(), ecount.begin(), cid.begin(), csum.begin()).first);
            thrust::scatter(csum.begin(), csum.begin() + ng, cid.begin(), ccount.begin());
        }
        // keep candidates with small bands while the total budget lasts (in candidate order)
        thrust::host_vector<int> hc(ccount);
        thrust::host_vector<int> keep(k, 0);
        long long add = 0;
        for (int c = 0; c < k; ++c)
            if (hc[c] > 0 && hc[c] <= max_region && total + add + hc[c] <= max_total) { keep[c] = 1; add += hc[c]; ++used; }
        if (add == 0) continue;
        VectorType<int> dkeep(keep);
        const int* kp = thrust::raw_pointer_cast(dkeep.data());
        const int* ec_ptr = thrust::raw_pointer_cast(ecount.data());
        VectorType<long long> eoff(nr + 1, 0);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nr), eoff.begin(),
            [=] PDHG_HOST_DEVICE (const int i) -> long long { return kp[(int)(rk_ptr[i] >> 32)] ? ec_ptr[i] : 0; });
        thrust::exclusive_scan(eoff.begin(), eoff.end(), eoff.begin());
        const long long old = t1.size();
        t1.resize(old + add); t2.resize(old + add); t3.resize(old + add);
        int* p1 = thrust::raw_pointer_cast(t1.data()) + old;
        int* p2 = thrust::raw_pointer_cast(t2.data()) + old;
        int* p3 = thrust::raw_pointer_cast(t3.data()) + old;
        const long long* eo_ptr = thrust::raw_pointer_cast(eoff.data());
        const int* su_ptr = thrust::raw_pointer_cast(su.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nr),
            [=] PDHG_HOST_DEVICE (const int i) {
                const long long c = rk_ptr[i] >> 32;
                if (!kp[(int)c]) return;
                const int w = (int)(rk_ptr[i] & 0xffffffffLL), u = su_ptr[(int)c];
                long long o = eo_ptr[i];
                for (int q = o_ptr[w]; q < o_ptr[w + 1]; ++q)
                    if (a_ptr[q] > w && pdhg_detail::sorted_contains(rk_ptr, nr, (c << 32) | (long long)a_ptr[q])) { p1[o] = u; p2[o] = w; p3[o] = a_ptr[q]; ++o; }
            });
        total += add;
    }
    if (verbose)
        std::cout << "band candidates " << ncand_all << ", searched " << ncand << ", reached " << reached << " (mean D "
                  << (reached ? (double)sum_d / reached : 0.0) << "), used " << used << ", star triangles " << total << "\n";
    return add_star_triangles(t1, t2, t3);
}

// Removes the triangles with a hidden chord whose three rows have y = 0 and y_best = 0, then the hidden variables
// no row uses any more. Keeps the cutting plane loop of
// primal cycles / band stars within memory; a removed triangle can be added again later. Returns the number of
// removed triangles; call rebuild() afterwards.
template<template<typename> class VectorType>
int pdhg_lp<VectorType>::prune_hidden_triangles()
{
    const int nt = tri_row0.size(), ns = star_row0.size(), r = num_rows();
    if (nt == 0 && ns == 0) return 0;
    const int* ro_ptr = thrust::raw_pointer_cast(row_offsets.data());
    const int* ee_ptr = thrust::raw_pointer_cast(ent_edge.data());
    const long long* ek_ptr = thrust::raw_pointer_cast(ekey.data());
    const int* h_ptr = thrust::raw_pointer_cast(hidden.data());
    const float* y_ptr = thrust::raw_pointer_cast(y.data());
    const float* yb_ptr = thrust::raw_pointer_cast(y_best.data());
    const int* tr_ptr = thrust::raw_pointer_cast(tri_row0.data());
    VectorType<int> drop(nt);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt), drop.begin(),
        [=] PDHG_HOST_DEVICE (const int t) {
            const int r0 = tr_ptr[t];
            bool hid = false;
            for (int k = 0; k < 3; ++k)
            {
                if (y_ptr[r0 + k] > 0.0f || yb_ptr[r0 + k] > 0.0f) return 0;
                hid = hid || h_ptr[pdhg_detail::sidx(ee_ptr[ro_ptr[r0] + k])];
            }
            return hid ? 1 : 0;
        });
    const int nd = thrust::reduce(drop.begin(), drop.end());
    // star triangles (two rows) likewise
    const int* sr_ptr = thrust::raw_pointer_cast(star_row0.data());
    VectorType<int> sdrop(ns);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ns), sdrop.begin(),
        [=] PDHG_HOST_DEVICE (const int t) {
            const int r0 = sr_ptr[t];
            bool hid = false;
            for (int k = 0; k < 2; ++k)
            {
                if (y_ptr[r0 + k] > 0.0f || yb_ptr[r0 + k] > 0.0f) return 0;
                hid = hid || h_ptr[pdhg_detail::sidx(ee_ptr[ro_ptr[r0] + k])];
            }
            return hid ? 1 : 0;
        });
    const int nsd = thrust::reduce(sdrop.begin(), sdrop.end());
    if (nd == 0 && nsd == 0) return 0;
    // rows to keep and their new indices
    VectorType<int> keep_row(r, 1);
    {
        int* kr_ptr = thrust::raw_pointer_cast(keep_row.data());
        const int* d_ptr = thrust::raw_pointer_cast(drop.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt),
            [=] PDHG_HOST_DEVICE (const int t) {
                if (d_ptr[t]) { kr_ptr[tr_ptr[t]] = 0; kr_ptr[tr_ptr[t] + 1] = 0; kr_ptr[tr_ptr[t] + 2] = 0; }
            });
        const int* sd_ptr = thrust::raw_pointer_cast(sdrop.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ns),
            [=] PDHG_HOST_DEVICE (const int t) { if (sd_ptr[t]) { kr_ptr[sr_ptr[t]] = 0; kr_ptr[sr_ptr[t] + 1] = 0; } });
    }
    const int kept_rows = r - 3 * nd - 2 * nsd;
    VectorType<int> new_row(r + 1, 0);
    thrust::exclusive_scan(keep_row.begin(), keep_row.end(), new_row.begin());
    new_row[r] = kept_rows;
    const int* nr_ptr = thrust::raw_pointer_cast(new_row.data());
    const int* kr_ptr = thrust::raw_pointer_cast(keep_row.data());
    // the dropped triangles leave the deduplication list (nodes from the keys ab, ac of their first row)
    if (nd > 0)
    {
        VectorType<int> da(nd), db(nd), dc(nd), tidx(nd);
        thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nt), drop.begin(), tidx.begin(),
            [] PDHG_HOST_DEVICE (const int v) { return v != 0; });
        auto dfirst = thrust::make_zip_iterator(thrust::make_tuple(da.begin(), db.begin(), dc.begin()));
        thrust::transform(tidx.begin(), tidx.end(), dfirst, [=] PDHG_HOST_DEVICE (const int t) {
            const int q = ro_ptr[tr_ptr[t]];
            const long long ab = ek_ptr[pdhg_detail::sidx(ee_ptr[q])], ac = ek_ptr[pdhg_detail::sidx(ee_ptr[q + 1])];
            return thrust::make_tuple(pdhg_detail::key_first(ab), pdhg_detail::key_second(ab), pdhg_detail::key_second(ac));
        });
        thrust::sort(dfirst, dfirst + nd);
        const int nt_old = tri_a.size();
        VectorType<int> ma(nt_old), mb(nt_old), mc(nt_old);
        auto efirst = thrust::make_zip_iterator(thrust::make_tuple(tri_a.begin(), tri_b.begin(), tri_c.begin()));
        auto mfirst = thrust::make_zip_iterator(thrust::make_tuple(ma.begin(), mb.begin(), mc.begin()));
        const int nm = std::distance(mfirst, thrust::set_difference(efirst, efirst + nt_old, dfirst, dfirst + nd, mfirst));
        ma.resize(nm); mb.resize(nm); mc.resize(nm);
        thrust::swap(tri_a, ma); thrust::swap(tri_b, mb); thrust::swap(tri_c, mc);
    }
    // the dropped star triangles leave theirs (u, w', w from the keys uw', uw of their first row)
    if (nsd > 0)
    {
        VectorType<int> du(nsd), dw(nsd), dw2(nsd), tidx(nsd);
        thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ns), sdrop.begin(), tidx.begin(),
            [] PDHG_HOST_DEVICE (const int v) { return v != 0; });
        auto dfirst = thrust::make_zip_iterator(thrust::make_tuple(du.begin(), dw.begin(), dw2.begin()));
        thrust::transform(tidx.begin(), tidx.end(), dfirst, [=] PDHG_HOST_DEVICE (const int t) {
            const int q = ro_ptr[sr_ptr[t]];
            const long long k0 = ek_ptr[pdhg_detail::sidx(ee_ptr[q])], k1 = ek_ptr[pdhg_detail::sidx(ee_ptr[q + 1])];
            const int a0 = pdhg_detail::key_first(k0), b0 = pdhg_detail::key_second(k0);
            const int a1 = pdhg_detail::key_first(k1), b1 = pdhg_detail::key_second(k1);
            const int uu = (a0 == a1 || a0 == b1) ? a0 : b0;
            const int ww2 = a0 == uu ? b0 : a0, ww = a1 == uu ? b1 : a1;
            return thrust::make_tuple(uu, ww < ww2 ? ww : ww2, ww < ww2 ? ww2 : ww);
        });
        thrust::sort(dfirst, dfirst + nsd);
        const int ns_old = star_u.size();
        VectorType<int> mu(ns_old), mw(ns_old), mw2(ns_old);
        auto efirst = thrust::make_zip_iterator(thrust::make_tuple(star_u.begin(), star_w.begin(), star_w2.begin()));
        auto mfirst = thrust::make_zip_iterator(thrust::make_tuple(mu.begin(), mw.begin(), mw2.begin()));
        const int nm = std::distance(mfirst, thrust::set_difference(efirst, efirst + ns_old, dfirst, dfirst + nsd, mfirst));
        mu.resize(nm); mw.resize(nm); mw2.resize(nm);
        thrust::swap(star_u, mu); thrust::swap(star_w, mw); thrust::swap(star_w2, mw2);
    }
    // triangle and factor row references
    {
        VectorType<int> nt0(nt - nd);
        auto e = thrust::copy_if(tri_row0.begin(), tri_row0.end(), drop.begin(), nt0.begin(),
            [] PDHG_HOST_DEVICE (const int d) { return d == 0; });
        nt0.resize(std::distance(nt0.begin(), e));
        thrust::transform(nt0.begin(), nt0.end(), nt0.begin(), [=] PDHG_HOST_DEVICE (const int q) { return nr_ptr[q]; });
        thrust::swap(tri_row0, nt0);
        VectorType<int> ns0(ns - nsd);
        ns0.erase(thrust::copy_if(star_row0.begin(), star_row0.end(), sdrop.begin(), ns0.begin(),
            [] PDHG_HOST_DEVICE (const int d) { return d == 0; }), ns0.end());
        thrust::transform(ns0.begin(), ns0.end(), ns0.begin(), [=] PDHG_HOST_DEVICE (const int q) { return nr_ptr[q]; });
        thrust::swap(star_row0, ns0);
        auto remap = [&](VectorType<int>& v) {
            thrust::transform(v.begin(), v.end(), v.begin(), [=] PDHG_HOST_DEVICE (const int q) { return nr_ptr[q]; });
        };
        remap(cf_row_begin); remap(cf_row_end);
    }
    // entries and per-row arrays
    {
        const int nnz = ent_edge.size();
        VectorType<int> ent_keep(nnz);
        {
            int* ek2 = thrust::raw_pointer_cast(ent_keep.data());
            thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(r),
                [=] PDHG_HOST_DEVICE (const int k) { for (int q = ro_ptr[k]; q < ro_ptr[k + 1]; ++q) ek2[q] = kr_ptr[k]; });
        }
        VectorType<int> ne(nnz);
        ne.erase(thrust::copy_if(ent_edge.begin(), ent_edge.end(), ent_keep.begin(), ne.begin(),
            [] PDHG_HOST_DEVICE (const int v) { return v != 0; }), ne.end());
        thrust::swap(ent_edge, ne);
        // row offsets: kept rows in order
        VectorType<int> sizes(r);
        thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(r), sizes.begin(),
            [=] PDHG_HOST_DEVICE (const int k) { return ro_ptr[k + 1] - ro_ptr[k]; });
        VectorType<int> ksizes(kept_rows);
        thrust::copy_if(sizes.begin(), sizes.end(), keep_row.begin(), ksizes.begin(), [] PDHG_HOST_DEVICE (const int v) { return v != 0; });
        VectorType<int> nro(kept_rows + 1, 0);
        thrust::inclusive_scan(ksizes.begin(), ksizes.end(), nro.begin() + 1);
        thrust::swap(row_offsets, nro);
        auto compact = [&](VectorType<float>& v) {
            VectorType<float> nv(kept_rows);
            thrust::copy_if(v.begin(), v.end(), keep_row.begin(), nv.begin(), [] PDHG_HOST_DEVICE (const int v) { return v != 0; });
            thrust::swap(v, nv);
        };
        compact(b); compact(y); compact(y0); compact(y_best);
    }
    // hidden variables without entries
    {
        const int m = num_edges();
        VectorType<int> used(m, 0);
        thrust::scatter(thrust::make_constant_iterator(1), thrust::make_constant_iterator(1) + ent_edge.size(),
                        thrust::make_transform_iterator(ent_edge.begin(), [] PDHG_HOST_DEVICE (const int q) { return pdhg_detail::sidx(q); }),
                        used.begin());
        const int* u_ptr = thrust::raw_pointer_cast(used.data());
        auto vkeep = [=] PDHG_HOST_DEVICE (const int e) { return u_ptr[e] || !h_ptr[e]; };
        const int mk = thrust::count_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), vkeep);
        if (mk < m)
        {
            VectorType<long long> nkey(mk);
            thrust::copy_if(ekey.begin(), ekey.end(), thrust::make_counting_iterator(0), nkey.begin(), vkeep);
            auto compact = [&](auto& v) {
                std::remove_reference_t<decltype(v)> nv(mk);
                thrust::copy_if(v.begin(), v.end(), thrust::make_counting_iterator(0), nv.begin(), vkeep);
                thrust::swap(v, nv);
            };
            // new variable indices of the entries
            VectorType<int> vnew(m);
            thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), vnew.begin(),
                [=] PDHG_HOST_DEVICE (const int e) { return (u_ptr[e] || !h_ptr[e]) ? 1 : 0; });
            thrust::exclusive_scan(vnew.begin(), vnew.end(), vnew.begin());
            const int* vn_ptr = thrust::raw_pointer_cast(vnew.data());
            thrust::transform(ent_edge.begin(), ent_edge.end(), ent_edge.begin(),
                [=] PDHG_HOST_DEVICE (const int q) { return q >= 0 ? vn_ptr[q] : ~vn_ptr[~q]; });
            compact(c); compact(x); compact(x0); compact(g); compact(hidden);
            thrust::swap(ekey, nkey);
        }
    }
    return nd + nsd;
}

// Maps row entries to edge indices, builds the column structure and the step sizes.
template<template<typename> class VectorType>
void pdhg_lp<VectorType>::rebuild()
{
    const int nnz = ent_edge.size(), m = num_edges(), r = num_rows();
    // free the old structure first (memory peak)
    col_row = VectorType<int>(); col_offsets = VectorType<int>(); tau = VectorType<float>(); sigma = VectorType<float>();
    // column structure: entries sorted by edge (stable: by entry within an edge), rows with the sign of the entry
    VectorType<int> sorted_edge(nnz);
    thrust::transform(ent_edge.begin(), ent_edge.end(), sorted_edge.begin(), [] PDHG_HOST_DEVICE (const int q) { return pdhg_detail::sidx(q); });
    col_row = VectorType<int>(nnz);
    thrust::sequence(col_row.begin(), col_row.end());
    thrust::stable_sort_by_key(sorted_edge.begin(), sorted_edge.end(), col_row.begin());
    {
        // entry -> its row (binary search in the row offsets), signed like the entry
        const int* ro_ptr = thrust::raw_pointer_cast(row_offsets.data());
        const int* ee_ptr = thrust::raw_pointer_cast(ent_edge.data());
        thrust::transform(col_row.begin(), col_row.end(), col_row.begin(), [ro_ptr, ee_ptr, r] PDHG_HOST_DEVICE (const int q) {
            int lo = 0, hi = r;   // last row k with ro_ptr[k] <= q
            while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (ro_ptr[mid] <= q) lo = mid; else hi = mid; }
            return ee_ptr[q] >= 0 ? lo : ~lo;
        });
    }
    col_offsets = VectorType<int>(m + 1);
    thrust::lower_bound(sorted_edge.begin(), sorted_edge.end(),
                        thrust::make_counting_iterator(0), thrust::make_counting_iterator(m + 1), col_offsets.begin());
    // diagonal step sizes (Pock-Chambolle, alpha = 1), coefficients are +-1
    tau = VectorType<float>(m);
    const float w = omega;
    const int* co_ptr = thrust::raw_pointer_cast(col_offsets.data());
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), tau.begin(),
        [co_ptr, w] PDHG_HOST_DEVICE (const int e) { const int cnt = co_ptr[e + 1] - co_ptr[e]; return 1.0f / (w * (float)(cnt > 0 ? cnt : 1)); });
    sigma = VectorType<float>(r);
    const int* ro_ptr = thrust::raw_pointer_cast(row_offsets.data());
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(r), sigma.begin(),
        [ro_ptr, w] PDHG_HOST_DEVICE (const int k) { return w / (float)(ro_ptr[k + 1] - ro_ptr[k]); });
    xt = VectorType<float>(m);
}

template<template<typename> class VectorType>
void pdhg_lp<VectorType>::compute_reduced_costs(const VectorType<float>& yv)
{
    const int m = num_edges();
    const float* c_ptr = thrust::raw_pointer_cast(c.data());
    const float* y_ptr = thrust::raw_pointer_cast(yv.data());
    const int* co_ptr = thrust::raw_pointer_cast(col_offsets.data());
    const int* cr_ptr = thrust::raw_pointer_cast(col_row.data());
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m), g.begin(),
        [=] PDHG_HOST_DEVICE (const int e) {
            float s = c_ptr[e];
            for (int q = co_ptr[e]; q < co_ptr[e + 1]; ++q)
                s += pdhg_detail::ssign(cr_ptr[q]) * y_ptr[pdhg_detail::sidx(cr_ptr[q])];
            return s;
        });
}

// sum_e min(0, g_e) - b.y with g = c + A^T yv already in g.
template<template<typename> class VectorType>
double pdhg_lp<VectorType>::bound_of(const VectorType<float>& yv)
{
    const double edge_part = thrust::transform_reduce(g.begin(), g.end(),
        [] PDHG_HOST_DEVICE (const float v) -> double { return v < 0.0f ? (double)v : 0.0; }, 0.0, thrust::plus<double>());
    const double row_part = thrust::inner_product(b.begin(), b.end(), yv.begin(), 0.0);
    return edge_part - row_part;
}

// One Halpern step z <- w (2 T(z) - z) + (1 - w) z0 of the reflected PDHG operator T, k steps after
// the last restart. Returns the bound of the y it started from.
template<template<typename> class VectorType>
double pdhg_lp<VectorType>::iterate(const int k)
{
    compute_reduced_costs(y);
    const double lb = bound_of(y);
    const int m = num_edges(), r = num_rows();
    const float w = (float)(k + 1) / (float)(k + 2);
    {   // primal step x_T = proj(x - tau g)
        const float* x_ptr = thrust::raw_pointer_cast(x.data());
        const float* g_ptr = thrust::raw_pointer_cast(g.data());
        const float* t_ptr = thrust::raw_pointer_cast(tau.data());
        float* xt_ptr = thrust::raw_pointer_cast(xt.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [x_ptr, g_ptr, t_ptr, xt_ptr] PDHG_HOST_DEVICE (const int e) {
                xt_ptr[e] = fminf(1.0f, fmaxf(0.0f, x_ptr[e] - t_ptr[e] * g_ptr[e]));
            });
    }
    {   // dual step y_T = max(0, y + sigma (A (2 x_T - x) - b)), then the Halpern update of y
        float* y_ptr = thrust::raw_pointer_cast(y.data());
        const float* y0_ptr = thrust::raw_pointer_cast(y0.data());
        const float* x_ptr = thrust::raw_pointer_cast(x.data());
        const float* xt_ptr = thrust::raw_pointer_cast(xt.data());
        const float* s_ptr = thrust::raw_pointer_cast(sigma.data());
        const float* b_ptr = thrust::raw_pointer_cast(b.data());
        const int* ro_ptr = thrust::raw_pointer_cast(row_offsets.data());
        const int* ee_ptr = thrust::raw_pointer_cast(ent_edge.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(r),
            [=] PDHG_HOST_DEVICE (const int q) {
                float s = -b_ptr[q];
                for (int p = ro_ptr[q]; p < ro_ptr[q + 1]; ++p)
                {
                    const int e = pdhg_detail::sidx(ee_ptr[p]);
                    s += pdhg_detail::ssign(ee_ptr[p]) * (2.0f * xt_ptr[e] - x_ptr[e]);
                }
                const float yt = fmaxf(0.0f, y_ptr[q] + s_ptr[q] * s);
                y_ptr[q] = fmaxf(0.0f, w * (2.0f * yt - y_ptr[q]) + (1.0f - w) * y0_ptr[q]);
            });
    }
    {   // Halpern update of x
        float* x_ptr = thrust::raw_pointer_cast(x.data());
        const float* x0_ptr = thrust::raw_pointer_cast(x0.data());
        const float* xt_ptr = thrust::raw_pointer_cast(xt.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [x_ptr, x0_ptr, xt_ptr, w] PDHG_HOST_DEVICE (const int e) {
                x_ptr[e] = fminf(1.0f, fmaxf(0.0f, w * (2.0f * xt_ptr[e] - x_ptr[e]) + (1.0f - w) * x0_ptr[e]));
            });
    }
    return lb;
}

// New Halpern anchor at the current iterate.
template<template<typename> class VectorType>
void pdhg_lp<VectorType>::restart()
{
    thrust::copy(x.begin(), x.end(), x0.begin());
    thrust::copy(y.begin(), y.end(), y0.begin());
}

// Rounding costs from the dual point y_best (g must hold c + A^T y_best). With y, the costs split
// into c = g + sum_f theta_f (+ the rows not in factors, i.e. K4 rows, which stay in g), where
// theta_f = -A_f^T y_f is the part of factor f (a triangle with its 3 rows, or a cut / ring factor
// with one row per lifted edge); min over the labelings of f of theta_f >= -b_f.y_f. This is the
// overparametrized (factor) form of the dual that message passing works in. The primal heuristics
// continue on the edge costs and drop the factor parts, which for the LP dual hold all of the row
// information (message passing instead keeps the factor residuals small); at an (approximately)
// optimal y the reduced costs are moreover 0 on many edges. theta_f alone has min-marginals >= 0
// (0 unless two rows of a triangle are tight), so every pass is a message passing iteration: edges
// distribute g to their factors and the factors send their min-marginals back, so that g holds what
// the factors know. The bound does not decrease.
// Returns the lower bound of the resulting reparametrization; the decoded costs are left in g.
template<template<typename> class VectorType>
double pdhg_lp<VectorType>::decode(const int passes)
{
    const int nt = tri_row0.size(), ncf = cf_row_begin.size(), nf = nt + ncf, m = num_edges();
    if (nf == 0 || passes <= 0) return bound_of(y_best);
    const int* ro = thrust::raw_pointer_cast(row_offsets.data());
    const int* ee = thrust::raw_pointer_cast(ent_edge.data());
    const float* yb = thrust::raw_pointer_cast(y_best.data());
    const int* tr = thrust::raw_pointer_cast(tri_row0.data());
    const int* cb = thrust::raw_pointer_cast(cf_row_begin.data());
    const int* ce = thrust::raw_pointer_cast(cf_row_end.data());
    // factor entries in CSR: triangles (pairs ab, ac, bc), cut factors (base edges, then lifted edges)
    VectorType<int> fsize(nf), foff(nf + 1), fnb(nf);
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf), fsize.begin(),
        [=] PDHG_HOST_DEVICE (const int f) {
            if (f < nt) return 3;
            const int k = f - nt;
            return ro[cb[k] + 1] - ro[cb[k]] - 1 + ce[k] - cb[k];
        });
    thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf), fnb.begin(),
        [=] PDHG_HOST_DEVICE (const int f) { return f < nt ? 3 : ro[cb[f - nt] + 1] - ro[cb[f - nt]] - 1; });
    foff[0] = 0;
    thrust::inclusive_scan(fsize.begin(), fsize.end(), foff.begin() + 1);
    const int nnz = foff[nf];
    VectorType<int> fe_edge(nnz);
    VectorType<float> fe_cost(nnz), fe_delta(nnz);
    const int* fo = thrust::raw_pointer_cast(foff.data());
    const int* nbp = thrust::raw_pointer_cast(fnb.data());
    int* fe_e = thrust::raw_pointer_cast(fe_edge.data());
    float* fe_c = thrust::raw_pointer_cast(fe_cost.data());
    float* fe_d = thrust::raw_pointer_cast(fe_delta.data());
    thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
        [=] PDHG_HOST_DEVICE (const int f) {
            const int o = fo[f];
            if (f < nt) {   // theta_q = -(y_q - sum of the other two)
                const int r = tr[f];
                const float s = yb[r] + yb[r + 1] + yb[r + 2];
                for (int q = 0; q < 3; ++q) { fe_e[o + q] = pdhg_detail::sidx(ee[ro[r] + q]); fe_c[o + q] = s - 2.0f * yb[r + q]; }
                return;
            }
            const int k = f - nt, nb = nbp[f];
            float ysum = 0.0f;
            for (int r = cb[k]; r < ce[k]; ++r) {
                ysum += yb[r];
                fe_e[o + nb + r - cb[k]] = pdhg_detail::sidx(ee[ro[r + 1] - 1]);
                fe_c[o + nb + r - cb[k]] = yb[r];
            }
            for (int q = 0; q < nb; ++q) { fe_e[o + q] = pdhg_detail::sidx(ee[ro[cb[k]] + q]); fe_c[o + q] = -ysum; }
        });
    // entries grouped by edge, and the number of factor entries of every edge
    VectorType<int> perm(nnz), sorted_edge(fe_edge);
    thrust::sequence(perm.begin(), perm.end());
    thrust::stable_sort_by_key(sorted_edge.begin(), sorted_edge.end(), perm.begin());
    VectorType<int> uedge(nnz), ucount(nnz);
    auto uend = thrust::reduce_by_key(sorted_edge.begin(), sorted_edge.end(), thrust::make_constant_iterator(1),
                                      uedge.begin(), ucount.begin());
    const int nu = std::distance(uedge.begin(), uend.first);
    VectorType<int> count(m, 0);
    thrust::scatter(ucount.begin(), ucount.begin() + nu, uedge.begin(), count.begin());
    const int* cnt = thrust::raw_pointer_cast(count.data());
    float* g_ptr = thrust::raw_pointer_cast(g.data());
    VectorType<float> sorted_delta(nnz), usum(nnz);
    for (int pass = 0; pass < passes; ++pass)
    {
        // edges distribute their costs to their factors
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nnz),
            [=] PDHG_HOST_DEVICE (const int q) { fe_c[q] += g_ptr[fe_e[q]] / (float)cnt[fe_e[q]]; });
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(m),
            [=] PDHG_HOST_DEVICE (const int e) { if (cnt[e] > 0) g_ptr[e] = 0.0f; });
        // factors send min-marginals to their edges (sequential schedules of message passing)
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
            [=] PDHG_HOST_DEVICE (const int f) {
                const int o = fo[f], n = fo[f + 1] - o;
                float* v = fe_c + o;
                float* d = fe_d + o;
                for (int q = 0; q < n; ++q) d[q] = 0.0f;
                if (f < nt) {
                    const int idx[6] = {0, 1, 2, 0, 1, 0};
                    const float frac[6] = {1.0f / 3.0f, 0.5f, 1.0f, 0.5f, 1.0f, 1.0f};
                    for (int s = 0; s < 6; ++s) {
                        const int q = idx[s];
                        const float mm = frac[s] * pdhg_detail::triangle_min_marginal(v[q], v[(q + 1) % 3], v[(q + 2) % 3]);
                        v[q] -= mm; d[q] += mm;
                    }
                    return;
                }
                const int nb = nbp[f];
                pdhg_detail::cut_factor_sums a(v, nb, n);
                for (int round = 0; round < 3; ++round) {
                    const float damping = round < 2 ? 0.5f : 1.0f;
                    for (int q = 0; q < n; ++q) {
                        const float mm = damping * (a.min_with(v, nb, q, 1) - a.min_with(v, nb, q, 0));
                        a.set(v, nb, q, v[q] - mm); d[q] += mm;
                    }
                }
            });
        thrust::gather(perm.begin(), perm.end(), fe_delta.begin(), sorted_delta.begin());
        thrust::reduce_by_key(sorted_edge.begin(), sorted_edge.end(), sorted_delta.begin(),
                              thrust::make_discard_iterator(), usum.begin());
        const int* ue = thrust::raw_pointer_cast(uedge.data());
        const float* us = thrust::raw_pointer_cast(usum.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nu),
            [=] PDHG_HOST_DEVICE (const int u) { g_ptr[ue[u]] += us[u]; });
    }
    // bound: edges + factor minima - b.y of the rows outside the factors (K4 rows)
    const double edge_part = thrust::transform_reduce(g.begin(), g.end(),
        [] PDHG_HOST_DEVICE (const float v) -> double { return v < 0.0f ? (double)v : 0.0; }, 0.0, thrust::plus<double>());
    const double factor_part = thrust::transform_reduce(thrust::make_counting_iterator(0), thrust::make_counting_iterator(nf),
        [=] PDHG_HOST_DEVICE (const int f) -> double {
            const float* v = fe_c + fo[f];
            return f < nt ? pdhg_detail::triangle_min(v[0], v[1], v[2])
                          : pdhg_detail::cut_factor_min(v, nbp[f], fo[f + 1] - fo[f], -1, 0);
        }, 0.0, thrust::plus<double>());
    double rest = 0.0;   // b.y of all rows minus the cut factor rows
    {
        const float* b_ptr = thrust::raw_pointer_cast(b.data());
        VectorType<int> in_factor(num_rows(), 0);
        int* inf = thrust::raw_pointer_cast(in_factor.data());
        thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(ncf),
            [=] PDHG_HOST_DEVICE (const int k) { for (int r = cb[k]; r < ce[k]; ++r) inf[r] = 1; });
        rest = thrust::transform_reduce(thrust::make_counting_iterator(0), thrust::make_counting_iterator(num_rows()),
            [=] PDHG_HOST_DEVICE (const int r) -> double { return inf[r] ? 0.0 : (double)b_ptr[r] * (double)yb[r]; },
            0.0, thrust::plus<double>());
    }
    return edge_part + factor_part - rest;
}

template<template<typename> class VectorType>
Graph<VectorType> pdhg_lp<VectorType>::reduced_cost_graph() const
{
    const int m = num_edges();
    VectorType<int> tails(m), heads(m);
    VectorType<float> costs(m);
    auto in = thrust::make_zip_iterator(thrust::make_tuple(ekey.begin(), g.begin()));
    auto out = thrust::make_zip_iterator(thrust::make_tuple(tails.begin(), heads.begin(), costs.begin()));
    auto end = thrust::transform_if(in, in + m, hidden.begin(), out,
        [] PDHG_HOST_DEVICE (const thrust::tuple<long long,float>& t) {
            return thrust::make_tuple(pdhg_detail::key_first(thrust::get<0>(t)), pdhg_detail::key_second(thrust::get<0>(t)), thrust::get<1>(t));
        },
        [] PDHG_HOST_DEVICE (const int h) { return h == 0; });
    const int k = std::distance(out, end);
    tails.resize(k); heads.resize(k); costs.resize(k);
    return Graph<VectorType>(num_nodes, std::move(tails), std::move(heads), std::move(costs));
}

// Costs for rounding the primal x by contraction: attractive costs c are scaled by 1 - 2x (kept where the
// LP joins, made repulsive where it cuts), repulsive costs are kept. Contraction on these costs closes the
// contours of the LP optimum, whose cut sets often have bridges (cut paths inside one component).
// flat: 1 - 2x for all variables, ties broken by 1e-3 c / max |c| (trusts the LP fully; the MST
// contraction is slow on such flat costs on large graphs, use it on small ones).
template<template<typename> class VectorType>
Graph<VectorType> pdhg_lp<VectorType>::rounding_cost_graph(const bool flat) const
{
    const int m = num_edges();
    const float cmax = m > 0 ? thrust::transform_reduce(c.begin(), c.end(),
        [] PDHG_HOST_DEVICE (const float v) { return fabsf(v); }, 0.0f, thrust::maximum<float>()) : 0.0f;
    const float tie = cmax > 0.0f ? 1e-3f / cmax : 0.0f;
    VectorType<int> tails(m), heads(m);
    VectorType<float> costs(m);
    auto in = thrust::make_zip_iterator(thrust::make_tuple(ekey.begin(), c.begin(), x.begin()));
    auto out = thrust::make_zip_iterator(thrust::make_tuple(tails.begin(), heads.begin(), costs.begin()));
    auto end = thrust::transform_if(in, in + m, hidden.begin(), out,
        [flat, tie] PDHG_HOST_DEVICE (const thrust::tuple<long long,float,float>& t) {
            const float cc = thrust::get<1>(t), xx = thrust::get<2>(t);
            const float r = flat ? 1.0f - 2.0f * xx + tie * cc : (cc > 0.0f ? cc * (1.0f - 2.0f * xx) : cc);
            return thrust::make_tuple(pdhg_detail::key_first(thrust::get<0>(t)), pdhg_detail::key_second(thrust::get<0>(t)), r);
        },
        [] PDHG_HOST_DEVICE (const int h) { return h == 0; });
    const int k = std::distance(out, end);
    tails.resize(k); heads.resize(k); costs.resize(k);
    return Graph<VectorType>(num_nodes, std::move(tails), std::move(heads), std::move(costs));
}

// Dual solver: G is the union graph on input and holds the reduced costs
// (on the union graph plus triangulation chords) on output. Returns the best lower bound. If roundings is
// given, it receives the rounding costs (rounding_cost_graph) of the primal iterates after the separation
// rounds 1, 2, 4, 8, ... and of the final one (last element), rounding_flat_G the flat ones of the final one
// the flat ones.
template<template<typename> class VectorType>
double pdhg_dual_solver(Graph<VectorType>& G,
                        const Graph<VectorType>& base_G,
                        const Graph<VectorType>& lifted_G,
                        const bool use_cut_factors,
                        const int max_cycle_length, const int num_iter,
                        const int num_outer_itr = 1, const float tol_ratio = 1e-4,
                        const bool verbose = true,
                        const std::string& long_cycle_method = "bfs",
                        const float triangle_budget_ratio = 0,
                        const long long max_raw_triangles = 0,
                        const int ring_radius = 0,
                        const float omega_scale = 0.03f,
                        const int restart_period = 250,
                        const int k4_per_edge = 0,
                        const int decode_passes = 0,
                        const int primal_cycle_len = 0,
                        std::vector<Graph<VectorType>>* roundings = nullptr,
                        Graph<VectorType>* rounding_flat_G = nullptr,
                        const int primal_cycle_trees = 1,
                        const pdhg_band_options& band = pdhg_band_options())
{
    MEASURE_CUMULATIVE_FUNCTION_EXECUTION_TIME;
    pdhg_lp<VectorType> lp;
    lp.init(G, omega_scale);
    lp.verbose = verbose;
    if (band.slack >= 0 && band.sparse > 0)
    {
        const auto& bt = base_G.get_tails();
        const auto& bh = base_G.get_heads();
        lp.base_keys = VectorType<long long>(bt.size());
        thrust::transform(bt.begin(), bt.end(), bh.begin(), lp.base_keys.begin(),
            [] PDHG_HOST_DEVICE (const int a, const int b2) { return pdhg_detail::edge_key(a, b2); });
        thrust::sort(lp.base_keys.begin(), lp.base_keys.end());
        lp.base_keys.erase(thrust::unique(lp.base_keys.begin(), lp.base_keys.end()), lp.base_keys.end());
    }
    double best_lb = lp.bound_of(lp.y);
    if (num_iter == 0 || num_outer_itr == 0 || (max_cycle_length < 3 && !use_cut_factors))
    {
        if (roundings)
            roundings->push_back(lp.rounding_cost_graph(false));
        if (rounding_flat_G)
            *rounding_flat_G = lp.rounding_cost_graph(true);
        return best_lb;
    }

    HopPairs<VectorType> hop;
    VectorType<long long> added_rings;
    if (use_cut_factors && ring_radius > 0 && base_G.num_directed_edges() > 0)
        hop = compute_hop_pairs(base_G, ring_radius);

    float cycle_start_ratio = 0.5f;
    // y_best changes counted, to skip the separation on reduced costs it was already done for
    int y_version = 0, separated_version = -1, empty_rounds = 0;
    // rounds after which the rounding costs were taken resp. iterated
    int snapshot_outer = -1, last_outer = -1;
    for (int outer = 0; outer < num_outer_itr; ++outer)
    {
        // Separation on the reduced costs of the best dual point.
        const auto t_sep = std::chrono::steady_clock::now();
        // with band stars: drop inactive triangles with hidden chords (primal cycles, band stars) to bound the memory
        if (band.slack >= 0 && outer > 0)
        {
            const int pruned = lp.prune_hidden_triangles();
            if (pruned > 0)
                lp.rebuild();
            if (verbose)
                std::cout << "pruned " << pruned << " triangles, " << lp.num_rows() << " rows, " << lp.num_edges() << " variables\n";
        }
        const bool new_dual = y_version != separated_version;
        separated_version = y_version;
        Graph<VectorType> red_G;
        if (new_dual)
        {
            if (lp.num_rows() > 0)
                lp.compute_reduced_costs(lp.y_best);
            red_G = lp.reduced_cost_graph();
        }
        int new_rows = 0, new_triangles = 0;
        if (new_dual && max_cycle_length >= 3)
        {
            auto [v1, v2, v3, eff_ratio] = conflicted_cycles<VectorType>(red_G, max_cycle_length, tol_ratio, verbose,
                long_cycle_method, triangle_budget_ratio, cycle_start_ratio, max_raw_triangles);
            cycle_start_ratio = std::min(eff_ratio * 2.0f, 0.5f);
            new_triangles = lp.add_triangles(v1, v2, v3);
            new_rows += 3 * new_triangles;
        }
        if (new_dual && use_cut_factors && lifted_G.num_directed_edges() > 0)
        {
            auto [red_base, red_lifted] = extract_costs_from_union(red_G, base_G);
            const float base_mag = red_base.num_directed_edges() > 0 ? -red_base.min() : 0.0f;
            const float lifted_mag = red_lifted.num_directed_edges() > 0 ? red_lifted.max() : 0.0f;
            if (base_mag > 0 && lifted_mag > 0)
            {
                const float tau_max = std::min(base_mag, lifted_mag);
                for (float r = 0.5f; ; r *= 0.5f)
                {
                    const float tau = r > tol_ratio ? r * tau_max : 0.0f;
                    auto factors = find_lifted_cut_constraints<VectorType>(red_base, red_lifted, false, tau);
                    const int added = lp.add_factor_rows(factors, red_base, red_lifted);
                    new_rows += added;
                    if (added > 0 || tau == 0.0f) break;
                }
            }
            if (hop.keys.size() > 0)
            {
                const float tol = tol_ratio * std::max(-red_G.min(), red_G.max());
                auto rings = find_ring_cut_factors<VectorType>(red_G, hop, ring_radius, added_rings, tol, verbose);
                new_rows += lp.add_factor_rows(rings, red_G, red_G);
            }
        }
        // K4 facets violated by the current primal iterate (cutting planes)
        int new_k4 = 0;
        if (k4_per_edge > 0 && outer > 0)
            new_k4 = lp.add_k4_rows(k4_per_edge, 1e-3f);
        new_rows += new_k4;
        // cycles closed by cut variables inside components of joined variables of the current x (in
        // the first round only if nothing else was found: the initial x cuts all repulsive edges)
        int new_primal = 0;
        if (primal_cycle_len > 0 && (outer > 0 || new_rows == 0))
            for (int tree = 0; tree < primal_cycle_trees; ++tree)
                new_primal += lp.add_primal_cycles(primal_cycle_len, 0, tree);
        new_rows += 3 * new_primal;
        // band stars around the open boundaries of the primal iterate (in the first round only if nothing else was
        // found, as the primal cycles)
        int new_band = 0;
        if (band.slack >= 0 && (outer > 0 || new_rows == 0) && lp.num_rows() < band.max_rows)
            new_band = lp.add_band_stars(band, outer);
        new_rows += 2 * new_band;
        if (verbose)
            std::cout << "pdhg outer " << outer << ": " << new_triangles << " new triangles, " << new_primal << " primal cycle triangles, " << new_band << " band star triangles, " << new_k4 << " K4 rows, " << new_rows
                      << " new rows, " << lp.num_rows() << " rows, " << lp.num_edges() << " variables\n";
        if (new_rows == 0)
        {
            // Nothing new. After a large batch of rows the iterations of one round may not get above the
            // best bound, so y_best and hence the separation stay unchanged although the iterates are
            // still improving: iterate one more round, stop at the second round without new rows.
            if (lp.num_rows() == 0 || ++empty_rounds >= 2)
                break;
        }
        else
        {
            empty_rounds = 0;
            lp.rebuild();
        }

        // Restarted Halpern PDHG, anchored at the current point for the new row set.
        lp.restart();
        const auto t_iter = std::chrono::steady_clock::now();
        int since_restart = 0, last_snapshot = -1000;
        for (int it = 0; it < num_iter; ++it)
        {
            const double lb = lp.iterate(since_restart);
            ++since_restart;
            // the bound belongs to the y before the step; keep a copy of an improving y at most every
            // 25 iterations (copying y every iteration costs as much as a matrix-vector product)
            if (lb > best_lb && it - last_snapshot >= 25)
            {
                lp.compute_reduced_costs(lp.y);
                const double lb_now = lp.bound_of(lp.y);
                if (lb_now > best_lb)
                {
                    best_lb = lb_now;
                    thrust::copy(lp.y.begin(), lp.y.end(), lp.y_best.begin());
                    ++y_version;
                    last_snapshot = it;
                }
            }
            if (since_restart == restart_period)
            {
                lp.restart();
                since_restart = 0;
            }
        }
        // the last iterate's bound
        lp.compute_reduced_costs(lp.y);
        const double lb = lp.bound_of(lp.y);
        if (lb > best_lb)
        {
            best_lb = lb;
            thrust::copy(lp.y.begin(), lp.y.end(), lp.y_best.begin());
            ++y_version;
        }
        if (verbose)
            std::cout << "pdhg outer " << outer << ": lower bound " << best_lb << ", rows " << lp.num_rows() << ", active rows "
                      << thrust::count_if(lp.y_best.begin(), lp.y_best.end(), [] PDHG_HOST_DEVICE (const float v) { return v > 0.0f; })
                      << ", separation "
                      << std::chrono::duration_cast<std::chrono::milliseconds>(t_iter - t_sep).count() << " ms, "
                      << num_iter << " iterations "
                      << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_iter).count()
                      << " ms\n";
        last_outer = outer;
        if (roundings && ((outer + 1) & outer) == 0)
        {
            roundings->push_back(lp.rounding_cost_graph(false));
            snapshot_outer = outer;
        }
    }
    if (lp.num_rows() > 0)
    {
        lp.compute_reduced_costs(lp.y_best);
        if (decode_passes > 0)
        {
            const double decoded_lb = lp.decode(decode_passes);
            if (verbose)
                std::cout << "pdhg decode (" << decode_passes << " passes): lower bound " << decoded_lb << "\n";
        }
    }
    if (roundings && (roundings->empty() || snapshot_outer != last_outer))
        roundings->push_back(lp.rounding_cost_graph(false));
    if (rounding_flat_G)
        *rounding_flat_G = lp.rounding_cost_graph(true);
    G = lp.reduced_cost_graph();
    return best_lb;
}

extern template
double pdhg_dual_solver<thrust::host_vector>(
    Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&, const Graph<thrust::host_vector>&,
    bool, int, int, int, float, bool, const std::string&, float, long long, int, float, int, int, int, int, std::vector<Graph<thrust::host_vector>>*, Graph<thrust::host_vector>*, int, const pdhg_band_options&);

extern template
double pdhg_dual_solver<thrust::device_vector>(
    Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&, const Graph<thrust::device_vector>&,
    bool, int, int, int, float, bool, const std::string&, float, long long, int, float, int, int, int, int, std::vector<Graph<thrust::device_vector>>*, Graph<thrust::device_vector>*, int, const pdhg_band_options&);
