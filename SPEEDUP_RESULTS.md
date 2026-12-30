# Lifted multicut (LMAMA): results and speedups

Results of the current code (commit `e26c878`, preset PD, default options) against RAMA, GAEC and GAEC+KLj on real and
synthetic instances, followed by the list of changes on top of commit `e3e1ddb`.

## Setup

- LMAMA (commit `e26c878`, preset PD, default options = hybrid execution) and RAMA (branch `master`, preset PD) on
  one NVIDIA RTX 5090; GAEC and GAEC+KLj (andres graph library, lifted versions on lifted instances) single-threaded
  on the AMD EPYC 8224P of the same machine. GAEC+KLj is initialized with GAEC; its time includes GAEC.
- Time: the solvers' own timers, without reading the input; mean per instance. Energy: mean objective per instance,
  lower is better, recomputed from the label files (RAMA writes no labels; its energy is the one it reports).
- Time limit 1 h per instance for the CPU solvers ("timeout"). "not run": beyond the first timeout of a size series.
- Bold: best time and best (lowest) energy of each row, judged separately. Time ratios below about 1.3x are within
  the run-to-run noise; then both times are bold.

## Real datasets (772 instances)

| Dataset | Type | n | Avg. nodes / edges | LMAMA (ours) | RAMA | GAEC | GAEC+KLj | Speedup vs GAEC |
|---|---|---|---|---|---|---|---|---|
| knott-3d | plain | 24 | 7.3k / 45k | 91 ms / **−36,770** | 270 ms / −36,640 | **66 ms** / −36,667 | 1.77 s / −36,747 | 0.73x |
| image seg. | plain | 100 | 1.6k / 4.5k | 30 ms / **−2,959.85** | 55 ms / −2,932.35 | **5 ms** / −2,954.40 | 14 ms / −2,959.07 | 0.16x |
| Cityscapes | plain | 59 | 2.1M / 9.3M | **916 ms** / **−1,879,857** | **908 ms** / −1,842,791 | 20.3 s / −1,826,733 | timeout | **22x** |
| BSDS | lifted | 200 | 154k / 3.1M | **506 ms** / **−28,412** | – | 2.71 s / −13,075 | 88.0 s / −27,416 | **5.4x** |
| meshes | lifted | 380 | 20k / 1.1M | **143 ms** / **−9,316.59** | – | 988 ms / −8,508.29 | 1.22 s / −9,186.82 | **6.9x** |
| CREMI 1M | lifted | 3 | 1M / 3.4M | **2.19 s** / **−1,557,264** | – | 9.88 s / −1,541,558 | timeout | **4.5x** |
| CREMI 5M | lifted | 3 | 5M / 17M | **2.21 s** / **−7,490,882** | – | 52.7 s / −7,420,921 | timeout | **24x** |
| CREMI 15M | lifted | 3 | 15M / 52M | **6.19 s** / **−20,719,467** | – | 151.8 s / −20,569,062 | timeout | **25x** |

- Instances: knott-3d, OpenGM image segmentation and Cityscapes from the Structured Prediction Problem Archive; BSDS-500
  test images as lifted multicut; the 380 meshes of the Princeton segmentation benchmark (lifting distance 8); CREMI
  blocks A/B/C of 1M, 5M and 15M nodes.
- GAEC+KLj on Cityscapes: tried on 8 of the 59 instances, timeout on all 8; on CREMI timeout on all 9.
- RAMA solves plain multicut only. LMAMA has a lower energy than RAMA on 181 of the 183 plain instances.
- GPU only (`--host-small-edges 0 --host-tail-edges 0`) gives the same energies on all instances and is slower on the
  small datasets (image segmentation 60 ms, knott-3d 108 ms).

## Synthetic lifted instances

Pseudo-objects in 2D pixel / 3D voxel grids (generator `synth_lmc`, deterministic per instance id):

- Base edges between grid neighbours (4-neighbourhood in 2D, 6 in 3D); lifted edges from every node to the nodes 2,
  8 and 32 steps further along each axis (6 per node in 2D, 9 in 3D).
- Ground truth: randomly warped balls (radius 5-25 px in 2D, 3-12 voxels in 3D) painted over each other, covering
  90% of the domain; every connected object is a segment.
- Edge costs: every edge is an independent noisy measurement of whether its endpoints lie in the same segment,
  X = a t + sigma Z (t = +1 same / -1 different, Z ~ N(0, 1)), cost = log-likelihood ratio 2 a X / sigma^2,
  clamped to +-log 254. Signal a: base edges 1, but 0.25 in random weak patches (about a quarter of the domain);
  lifted edges 0.8 / 0.7 / 0.6 at distance 2 / 8 / 32.
- Size series at noise sigma = 1.25, 3 seeds per size; times and energies are means over the seeds.

### 2D

| Size | n | Nodes / edges | LMAMA (ours) | GAEC | GAEC+KLj | Speedup vs GAEC |
|---|---|---|---|---|---|---|
| 128² | 3 | 16k / 0.12M | 1.01 s / **−19,760** | **0.17 s** / −19,558 | 0.88 s / −19,729 | 0.17x |
| 256² | 3 | 66k / 0.50M | 3.03 s / **−89,324** | **1.03 s** / −88,653 | 9.0 s / −89,121 | 0.34x |
| 512² | 3 | 262k / 2.1M | 6.78 s / **−363,765** | **5.02 s** / −361,291 | 309 s / −363,242 | 0.74x |
| 1024² | 3 | 1.0M / 8.3M | **16.5 s** / **−1,523,424** | **21.3 s** / −1,514,883 | timeout | 1.3x |
| 2048² | 3 | 4.2M / 33M | **58.0 s** / **−6,152,522** | 89.2 s / −6,116,012 | not run | **1.5x** |

### 3D

| Size | n | Nodes / edges | LMAMA (ours) | GAEC | GAEC+KLj | Speedup vs GAEC |
|---|---|---|---|---|---|---|
| 40³ | 3 | 64k / 0.56M | **1.50 s** / **−111,850** | **1.19 s** / −111,419 | 80.4 s / −111,799 | 0.80x |
| 64³ | 3 | 262k / 2.6M | **5.62 s** / **−594,421** | 7.34 s / −592,055 | 2796 s / −594,261 | **1.3x** |
| 96³ | 3 | 885k / 9.4M | **11.7 s** / **−2,312,965** | 31.5 s / −2,306,046 | timeout | **2.7x** |
| 128³ | 3 | 2.1M / 23M | **24.6 s** / **−5,712,021** | 79.1 s / −5,697,421 | not run | **3.2x** |
| 160³ | 3 | 4.1M / 46M | **39.5 s** / **−11,498,379** | 165.3 s / −11,468,671 | not run | **4.2x** |

![Time and energy of the synthetic size series](figures/lmama_scaling_synthetic.svg)

Top: time (log scale). Bottom: energy relative to LMAMA on the same instance, 100 (E - E_LMAMA) / |E_LMAMA| (lower
is better). Open triangles: GAEC+KLj stopped at the 1 h limit.

- LMAMA has the lowest energy at every size: GAEC is 0.3-1.0% higher, GAEC+KLj 0.03-0.2% higher where it finished.
- Noise sweep (2D 512², 3D 64³, sigma 0.5-2.0): LMAMA has the lowest energy everywhere except 2D sigma = 2.0, where
  GAEC+KLj is 0.71% lower but takes 1419 s instead of 8 s.

## Summary

- LMAMA finds the lowest energy on every real dataset and every synthetic size.
- Small graphs (below about 1 million edges): GAEC on one CPU core is faster, since the fixed GPU overhead dominates.
- Large graphs: the speedup over GAEC grows with the size, up to 4.2x on synthetic 3D grids (46M edges) and 22-25x on
  Cityscapes and CREMI; GAEC+KLj does not finish within 1 h from about 8 million edges.
- Against RAMA (plain multicut): same time on Cityscapes, faster on knott-3d and image segmentation, lower energy on
  181 of 183 instances.

## Changes (on top of commit `e3e1ddb`)

- **Quadrangle search** (`8db66ad`): one GPU thread per (repulsive edge, neighbour) pair instead of one thread per
  edge. BSDS 1.85x faster, identical labels.
- **Connected components** (`5f38f0f`): root hooking with pointer jumping instead of min-label propagation. BSDS
  2.53x faster in total, identical labels.
- **Contraction costs without message passing** (`230bebd`): the contraction costs come from the PDHG reduced costs
  and primal iterate; more PDHG iterations; one cycle of local search after the contraction. BSDS 1.65x faster,
  energy -0.55%, lower bound 3.1% tighter.
- **Engineering and hybrid execution** (`1bc227c`): fused PDHG kernels, radix sorts, faster separation, BFS conflict
  removal with rank bisection, per-node local search gains; graphs below 20,000 / 5,000 directed edges run on one CPU
  core. BSDS 0.83 -> 0.51 s, Cityscapes 1.36 -> 0.90 s, image segmentation 121 -> 30 ms; labels identical up to the
  order of float sums.
- **Direct bisection after a frontier overflow** (`e26c878`): when the BFS frontier of the conflict removal exceeds
  2^24 entries, the conflicts are cut at once by rank bisection. Before, the forest was thresholded further up to the
  fixpoint, which stripped it on large graphs and caused thousands of tiny contraction levels. 64-bit frontier size
  check; option `--bfs-overflow-rounds` (default 0, -1 = old behaviour). CREMI 5M / 15M 4.4x / 4.3x faster,
  synthetic 128³ 290 -> 25 s, 160³ timeout -> 39 s; energy within +0.03% per instance; other datasets unchanged.
- **Overall** (mean time per instance, `e3e1ddb` -> `e26c878`, different runs on the same machine): BSDS 3.83 ->
  0.51 s, meshes 1.17 -> 0.14 s, Cityscapes 1.73 -> 0.92 s, knott-3d 0.37 -> 0.09 s, image segmentation 0.12 ->
  0.03 s. The energy changed only with `230bebd` (lower on all datasets).
