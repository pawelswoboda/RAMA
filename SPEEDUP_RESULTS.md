# Lifted multicut: two speedups with identical output

Two changes to the lifted multicut solver on top of commit `e3e1ddb`. Neither changes what the solver computes: on every image measured below, energy, lower bound and label file are the same as before.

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
