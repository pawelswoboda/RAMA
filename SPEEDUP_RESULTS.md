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

## Other datasets, preset PD

The same comparison on plain multicut instances of the Structured Prediction Problem Archive (knott-3d, OpenGM image segmentation, modularity clustering, Cityscapes) and on lifted multicut instances of the 380 meshes of the Princeton segmentation benchmark (lifting distance 8). Before is commit `e3e1ddb`, + (1) (2) is `5f38f0f` (changes 1 and 2), + (3) is `230bebd` (also the contraction costs without message passing). Setup as above; times are means per instance, speedups geometric means against before, energies sums over the instances with 95% paired bootstrap intervals.

| dataset | instances | edges (median) | before | + (1) (2) | speedup | + (3) | speedup | energy, + (3) against before | lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| knott-3d | 24 | 29,219 | 0.37 s | 0.34 s | 1.06 | 0.32 s | 1.10 | -0.09% (-0.16% .. -0.04%), lower on 19, higher on 3 | 0.3% higher |
| image segmentation | 100 | 4,276 | 0.12 s | 0.12 s | 1.00 | 0.12 s | 1.03 | -0.26% (-0.32% .. -0.21%), lower on 87, higher on 12 | 1.9% higher |
| modularity clustering | 6 | 4,193 | 0.07 s | 0.07 s | 0.99 | 0.07 s | 1.01 | -1.75% (-2.77% .. -0.89%), lower on 5, higher on 0 | 9.9% higher |
| Cityscapes | 59 | 9,332,736 | 1.73 s | 1.02 s | 1.64 | 1.37 s | 1.23 | -0.73% (-0.87% .. -0.62%), lower on 59, higher on 0 | 0.2% higher |
| meshes (lifted) | 380 | 987,870 | 1.17 s | 1.04 s | 1.16 | 1.00 s | 1.19 | -0.11% (-0.48% .. -0.02%), lower on 89, higher on 28 | 1.6% higher |

- (1) (2): label files identical to before on all 569 instances. The speedup grows with the instance size.
- (3) against message passing with the same cycle of local search: energy on par on every dataset (knott-3d -0.02% (-0.05% .. +0.01%), image segmentation -0.02% (-0.05% .. +0.02%), modularity clustering -0.34% (-1.55% .. +1.00%), Cityscapes +0.00% (-0.05% .. +0.04%), meshes +0.03% (-0.05% .. +0.16%)), speedup 1.03 to 1.07. As on BSDS, the lower energy comes from the local search.
- On Cityscapes the local search takes about 0.4 s per instance, so + (3) is slower than + (1) (2) alone there.
- Slowest instances against message passing with local search: knott-3d 032 (0.12 s -> 0.40 s) and mesh 302 (2.1 s -> 3.9 s).
