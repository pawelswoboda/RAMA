# Lifted multicut: speedups

Changes to the lifted multicut solver on top of commit `e3e1ddb`. The first two do not change what the solver computes: on every image measured in their sections, energy, lower bound and label file are the same as before. The third replaces message passing in the dual solver and changes the decompositions; it is measured separately at the end.

## Changes

**1. Quadrangle search** (`include/find_quadrangles.h`)

The search for conflicted 4-cycles ran one GPU thread per repulsive edge, and that thread did all neighbourhood intersections of its edge. On contracted graphs a few large clusters have thousands of neighbours, and the threads of their edges took most of the time of the search. Now one thread handles one pair (repulsive edge, neighbour of its endpoint with fewer neighbours) and does a single intersection: a merge of the two sorted neighbour lists, or a binary search of the shorter list in the longer one where that takes fewer steps.

**2. Connected components** (`include/connected_components.h`)

Min-label propagation needed a number of iterations that grows with the diameter of the components (several hundred on the spanning trees of the contraction set search). Root hooking with pointer jumping needs a logarithmic number of rounds and returns the same labels.

## Setup

- Instances: the 200 test images of BSDS-500 as lifted multicut problems, each with 154,401 nodes, 308,000 base edges and 2,755,990 lifted edges.
- Times are solver times without reading the instance, on one NVIDIA RTX 5090, one run per image. All configurations of an image ran back to back on the same GPU.
- Speedup is the geometric mean over the images of time before / time after.

## All 200 images, preset PD

| | time per image (mean) | speedup | smallest / largest speedup | energy and lower bound | label files |
|---|---:|---:|---:|---|---|
| before | 3.83 s | | | | |
| + quadrangle search | 1.90 s | 1.85 | 1.04 / 5.21 | equal on 200 of 200 | identical on 200 of 200 |
| + connected components | 1.45 s | 2.53 | 1.43 / 6.64 | equal on 200 of 200 | identical on 200 of 200 |

## 24 images, all presets, both changes

| preset | before | after | speedup | smallest / largest speedup | output |
|---|---:|---:|---:|---:|---|
| PD | 4.31 s | 1.54 s | 2.59 | 1.84 / 5.59 | label files identical on 24 of 24 |
| PD `--fusion` | 8.90 s | 4.93 s | 1.76 | 1.47 / 2.93 | label files identical on 24 of 24 |
| P | 0.75 s | 0.36 s | 2.07 | 1.36 / 3.58 | label files identical on 24 of 24 |
| D (lower bound only) | 2.70 s | 2.43 s | 1.11 | 1.05 / 1.35 | lower bounds equal on 24 of 24 |

The 24 images are every tenth of the 200 test images plus 17067, 100007, 104010 and 123057. Their PD row is taken from the run on all 200 images.

## Contraction costs without message passing (commit `230bebd`)

On every contraction level, PD turns the PDHG dual into edge costs for the contraction. This was done by two min-marginal passes over the triangle and cut factors (message passing). Now the costs come from PDHG itself: the reduced costs g = c + A^T y of the best dual point where |g| > 1% of the mean |c|; where they vanish, the primal iterate x decides (attractive costs c (1 - 2x); repulsive costs kept where the LP cuts the edge and replaced by the reduced costs where it joins it; triangulation chords 0). For a usable primal iterate, PDHG runs 160 instead of 40 iterations in the first dual and 80 instead of 20 on every level, with primal weight 0.1 instead of 0.03. PD and PD+ now run one cycle of local search after the contraction.

Same setup as above, against commit `5f38f0f`, both measured in the same run. Energies are sums over the images (lower is better), the interval is a 95% paired bootstrap interval over the images.

| PD | time per image (mean) | speedup | smallest / largest speedup | energy | lower bound |
|---|---:|---:|---:|---|---|
| before, 200 images | 1.47 s | | | -5,651,068 | -7,136,299 |
| after, 200 images | 0.83 s | 1.65 | 0.21 / 8.62 | -5,682,318: -0.55% (-0.79% .. -0.32%), lower on 153, higher on 44 | -6,914,853: 3.1% higher |
| PD `--fusion`, 24 images | 4.99 s -> 4.22 s | 1.16 | 0.96 / 1.55 | -694,595 -> -694,653: -0.01% (-0.35% .. +0.42%) | |

- The lower energy comes from the local search: against the version with message passing and the same cycle of local search (4 rounds), the new version is 0.08% lower (-0.31% .. +0.15%), i.e. on par. Without the local search it would be slightly worse (by an estimated 0.2% to 0.4%).
- The tighter lower bound comes from the additional iterations in the first dual.
- One image (20069) gets slower, 2.8 s -> 13.2 s; the cause is the primal weight 0.1 (in the development runs it took 0.6 s with 0.03).
- PD+ was not measured.

## All datasets, preset PD

All three changes (commit `230bebd`) against before (commit `e3e1ddb`) on the 200 BSDS images, on plain multicut instances of the Structured Prediction Problem Archive (knott-3d, OpenGM image segmentation, modularity clustering, Cityscapes) and on lifted multicut instances of the 380 meshes of the Princeton segmentation benchmark (lifting distance 8). Setup as above; times are means per instance, speedups geometric means, energies sums over the instances with 95% paired bootstrap intervals.

| dataset | instances | edges (median) | before | after | speedup | smallest / largest speedup | energy | lower bound |
|---|---:|---:|---:|---:|---:|---:|---|---|
| BSDS (lifted) | 200 | 3,063,990 | 3.83 s | 0.83 s | 4.13 | 0.30 / 21.57 | -0.55% (-0.79% .. -0.32%), lower on 153, higher on 44 | 3.1% higher |
| knott-3d | 24 | 29,219 | 0.37 s | 0.32 s | 1.10 | 0.35 / 1.35 | -0.09% (-0.16% .. -0.04%), lower on 19, higher on 3 | 0.3% higher |
| image segmentation | 100 | 4,276 | 0.12 s | 0.12 s | 1.03 | 0.75 / 1.30 | -0.26% (-0.32% .. -0.21%), lower on 87, higher on 12 | 1.9% higher |
| modularity clustering | 6 | 4,193 | 0.07 s | 0.07 s | 1.01 | 0.82 / 1.11 | -1.75% (-2.77% .. -0.89%), lower on 5, higher on 0 | 9.9% higher |
| Cityscapes | 59 | 9,332,736 | 1.73 s | 1.37 s | 1.23 | 0.76 / 2.42 | -0.73% (-0.87% .. -0.62%), lower on 59, higher on 0 | 0.2% higher |
| meshes (lifted) | 380 | 987,870 | 1.17 s | 1.00 s | 1.19 | 0.74 / 3.16 | -0.11% (-0.48% .. -0.02%), lower on 89, higher on 28 | 1.6% higher |

- BSDS: before and after are taken from the two runs above (the version with both speedups took 1.45 s and 1.47 s in them); the other datasets were measured in one run.
- The lower energy comes from the local search, the tighter lower bound from the additional iterations.

## Comparison with other solvers

LMAMA (commit `230bebd`, preset PD) against RAMA (branch `master`, preset PD, plain multicut only) and the reference CPU implementations of the andres graph library: GAEC (greedy additive edge contraction), KLj (Kernighan-Lin with joins, initialized with GAEC; its time includes GAEC) and, on plain multicut, GEF (greedy edge fixation). On lifted instances, GAEC and KLj are the lifted versions.

- GPU: one RTX 5090. CPU: one core of the AMD EPYC 8224P of the same machine, 8 instances at a time, timeout 1 h per run.
- time: mean per instance, without reading the instance. time vs LMAMA: geometric mean of time / time of LMAMA (below 1: faster than LMAMA).
- energy vs LMAMA: sum over the instances relative to LMAMA (positive: worse), with 95% paired bootstrap interval. lower / higher: instances with lower / higher energy than LMAMA.
- lower bound gap: (best energy any solver found - lower bound) / |lower bound|, summed over the instances. Only LMAMA and RAMA compute lower bounds.
- The decompositions of LMAMA, GAEC, KLj and GEF were checked for validity and their energies recomputed from the label files (RAMA writes no labels; its energy is the one it reports).

### BSDS (lifted), 200 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 200 / 200 | 831 ms |  |  |  | 17.47% |
| GAEC | CPU | 200 / 200 | 2.62 s | 3.43 | +53.98% (+51.66% .. +56.28%) | 7 / 188 | - |
| KLj | CPU | 200 / 200 | 87 s | 86 | +3.50% (+2.61% .. +4.56%) | 57 / 137 | - |

### meshes (lifted), 380 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 380 / 380 | 997 ms |  |  |  | 4.01% |
| GAEC | CPU | 380 / 380 | 967 ms | 0.88 | +8.68% (+3.48% .. +27.23%) | 7 / 141 | - |
| KLj | CPU | 380 / 380 | 1.20 s | 1.07 | +1.39% (+0.54% .. +4.74%) | 25 / 60 | - |

### knott-3d, 24 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 24 / 24 | 312 ms |  |  |  | 0.27% |
| RAMA | GPU | 24 / 24 | 283 ms | 0.77 | +0.35% (+0.25% .. +0.48%) | 0 / 24 | 1.27% |
| GAEC | CPU | 24 / 24 | 64 ms | 0.11 | +0.28% (+0.18% .. +0.44%) | 1 / 20 | - |
| KLj | CPU | 24 / 24 | 1.77 s | 0.84 | +0.06% (+0.01% .. +0.12%) | 9 / 12 | - |
| GEF | CPU | 24 / 24 | 52 ms | 0.09 | +0.39% (+0.29% .. +0.55%) | 0 / 23 | - |

### image segmentation, 100 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 100 / 100 | 121 ms |  |  |  | 0.70% |
| RAMA | GPU | 100 / 100 | 54 ms | 0.44 | +0.93% (+0.79% .. +1.09%) | 1 / 98 | 0.77% |
| GAEC | CPU | 100 / 100 | 5 ms | 0.03 | +0.18% (+0.14% .. +0.23%) | 16 / 81 | - |
| KLj | CPU | 100 / 100 | 14 ms | 0.08 | +0.03% (-0.01% .. +0.07%) | 41 / 55 | - |
| GEF | CPU | 100 / 100 | 5 ms | 0.03 | +0.30% (+0.22% .. +0.39%) | 11 / 87 | - |

### modularity clustering, 6 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 6 / 6 | 72 ms |  |  |  | 3.76% |
| RAMA | GPU | 6 / 6 | 27 ms | 0.37 | +6.75% (+2.52% .. +12.04%) | 0 / 6 | 15.58% |
| GAEC | CPU | 6 / 6 | 4 ms | 0.05 | +6.17% (+2.49% .. +8.74%) | 1 / 5 | - |
| KLj | CPU | 6 / 6 | 4 ms | 0.05 | -0.69% (-3.64% .. +0.59%) | 1 / 3 | - |
| GEF | CPU | 6 / 6 | 2 ms | 0.03 | +8.61% (+4.37% .. +11.66%) | 1 / 5 | - |

### Cityscapes, 59 instances

| solver | hardware | solved | time | time vs LMAMA | energy vs LMAMA | lower / higher | lower bound gap |
|---|---|---:|---:|---:|---|---|---|
| LMAMA (PD) | GPU | 59 / 59 | 1.36 s |  |  |  | 2.68% |
| RAMA | GPU | 59 / 59 | 842 ms | 0.62 | +1.97% (+1.75% .. +2.24%) | 0 / 59 | 3.04% |
| GAEC | CPU | 59 / 59 | 20 s | 15 | +2.83% (+2.04% .. +3.84%) | 0 / 59 | - |
| KLj | CPU | 0 / 59 (8 tried, all > 1 h) | > 1 h | > 2627 | | | |
| GEF | CPU | 59 / 59 | 20 s | 14 | +7.26% (+5.16% .. +9.82%) | 0 / 59 | - |

Summary:

- Large and lifted instances: on BSDS, LMAMA is 86 times faster than KLj and 3.5% better (lower on 137 images, higher on 57); GAEC is 3.4 times slower and 54% worse. On Cityscapes (2.1 million nodes, 9.3 million edges), KLj does not finish within an hour; GAEC takes 15 times as long and is 2.8% worse on every instance.
- Meshes: as fast as GAEC and KLj and 1.4% better than KLj; 295 of the 380 meshes end with the same energy (132 of them with energy 0).
- Small plain multicut instances (knott-3d, image segmentation, modularity clustering, up to 30,000 edges): KLj on one CPU core is on par with LMAMA in energy and faster, since the fixed GPU overhead dominates.
- RAMA is 1.3 to 2.7 times faster than LMAMA, but worse by 0.35% to 6.8% and on 187 of the 189 instances, with weaker lower bounds.

## Faster solver and hybrid execution

Changes: mostly engineering (fused PDHG kernels, radix instead of merge sorts, ...) plus a faster conflict removal in the contraction. "Hybrid" runs very small graphs (late contraction levels, tiny instances) on one CPU core, because there GPU launch latency dominates.

Each entry: time / energy. Bold: best time and best (lowest) energy of each row, judged separately.

| Dataset | LMAMA, GPU only | LMAMA, hybrid | RAMA | GAEC | GAEC+KLj |
|---|---|---|---|---|---|
| knott-3d (24) | 117 ms / **−36,770.1** | 90 ms / **−36,770.1** | 267 ms / −36,639.8 | **64 ms** / −36,667.2 | 1,765 ms / −36,746.7 |
| image segmentation (100) | 60 ms / **−2,959.85** | 30 ms / **−2,959.85** | 57 ms / −2,932.35 | **4.5 ms** / −2,954.40 | 13.8 ms / −2,959.07 |
| modularity clustering (6) | 33 ms / −0.4868 | 25 ms / −0.4868 | 28 ms / −0.4540 | **4.0 ms** / −0.4568 | 4.2 ms / **−0.4902** |
| Cityscapes (59) | 923 ms / **−1,879,860** | 898 ms / **−1,879,860** | **892 ms** / −1,842,790 | 19,981 ms / −1,826,730 | > 1 h (0 of 8 tried) |
| BSDS lifted (200) | 556 ms / **−28,411.6** | **506 ms** / **−28,411.6** | – | 2,624 ms / −13,074.9 | 87,160 ms / −27,415.8 |
| meshes lifted (380) | 157 ms / **−9,316.59** | **144 ms** / **−9,316.59** | – | 967 ms / −8,508.29 | 1,201 ms / −9,186.82 |
| CREMI 1M nodes (3) | ≈ hybrid | **2,811 ms** / **−1,557,269** | – | 9,714 ms / −1,541,558 | > 1 h |
| CREMI 5M nodes (3) | ≈ hybrid | **9,547 ms** / **−7,491,453** | – | 49,330 ms / −7,420,921 | > 1 h |
| CREMI 15M nodes, B_l + C_l | ≈ hybrid | **23.2 s** / **−22,552,548** | – | 150.8 s / −22,403,649 | > 1 h |
| CREMI 15M nodes, A_l | ≈ hybrid | **30.8 s** / **−17,057,385** | – | 156.0 s / −16,899,888 | > 1 h |

- Time: mean solve time per instance, without reading the input. LMAMA and RAMA (branch `master`, preset PD) back to back per instance on one RTX 5090; GAEC and GAEC+KLj (andres graph library) on one core of the AMD EPYC 8224P of the same machine.
- Energy: mean objective per instance, lower is better. RAMA writes no labels; its energy is the one it reports.
- GPU only: `--host-small-edges 0 --host-tail-edges 0`. Hybrid: the defaults (the contraction mapping and the merge loop of graphs with fewer than 20,000 directed edges, and all levels once base and lifted graph have fewer than 5,000, run on one CPU core).
- Against commit `230bebd`, the changes that keep the result give byte-identical labels on all 775 instances; GPU only and hybrid change the energy by less than 0.005%. The plain sets, BSDS and the meshes were measured with the experiment build of these changes, which gives the same labels as this code.
- CREMI: this code with default options; GPU only and hybrid differ by less than 0.1% in time on these sizes. The 15M row is the mean of B_l and C_l; A_l did not fit into the 32 GB of the GPU with `230bebd`.
- "> 1 h": the timeout.
