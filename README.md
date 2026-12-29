# RAMA: Rapid algorithm for multicut problem [(arxiv)](https://arxiv.org/abs/2109.01838)
Solves multicut (correlation clustering) problems orders of magnitude faster than existing solvers without compromising solution quality. Supports both CPU and GPU (NVIDIA CUDA) execution backends. It also gives lower bound guarantees.

![animation](./misc/contraction_animation.gif)

## Requirements
- `CMake` 3.22.1+, `GCC 10+`
- For GPU support: `CUDA 11.2+`

Other combinations might also work but are not tested.

## Installation

### C++ solver:
```bash
git clone git@github.com:pawelswoboda/RAMA.git
cd RAMA
mkdir build && cd build
cmake ..
make -j 4
```
This builds both the CPU solver (`rama_text_input_cpu`) and the GPU solver (`rama_text_input_gpu`).

To build without CUDA (CPU solver only):
```bash
cmake .. -DWITH_CUDA=OFF
make -j 4
```

### Python bindings:
We also provide python bindings using [pybind](https://github.com/pybind/pybind11). Simply run the following command:

```bash
python -m pip install git+https://github.com/pawelswoboda/RAMA.git
```
The GPU backend is built if `nvcc` is found, otherwise only the CPU backend is built (no CUDA or GCC required, e.g. on macOS). Set `WITH_CUDA=ON` or `WITH_CUDA=OFF` to choose explicitly:
```bash
WITH_CUDA=OFF python -m pip install git+https://github.com/pawelswoboda/RAMA.git
```

## Usage

### C++ solver:
We require multicut instance stored in a (.txt) file in the following format:
```
MULTICUT
i_1 j_1 cost_1
i_2 j_2 cost_2
...
i_n j_n cost_n
```
which corresponds to a graph with `N` edges. Where `i` and `j` should be vertex indices and `cost` is a floating point number. Positive costs implies that the nodes are similar and thus would prefer to be in same component and viceversa.

Lifted multicut instances list the lifted edges after a line `LIFTED` (the first line may also be `LIFTED MULTICUT`). Every cluster of the result is connected in the graph of the base edges; lifted edges only contribute their costs:
```
MULTICUT
i_1 j_1 cost_1
...
LIFTED
u_1 v_1 cost_1
...
```

Run with the GPU solver:
```bash
./rama_text_input_gpu -i <PATH_TO_MULTICUT_INSTANCE>
```

Or with the CPU solver (no GPU required):
```bash
./rama_text_input_cpu -i <PATH_TO_MULTICUT_INSTANCE>
```

### Python solver:
An example to compute multicut on a triangle graph:
```python
import rama_py
opts = rama_py.multicut_solver_options("PD")
node_labels, lower_bound, duration_ms, timeline = rama_py.rama([0, 1, 2], [1, 2, 0], [1.1, -2, 3], opts)
```
`rama()` runs on the GPU if RAMA was built with CUDA and a GPU is present, and on the CPU otherwise. Pass `device="cpu"` or `device="cuda"` to choose the backend, or call `rama_py.rama_cpu(...)` / `rama_py.rama_cuda(...)` directly (same arguments and return value). `rama_py.with_cuda` tells whether the GPU backend was built.

Lifted multicut: pass the lifted edges as `lifted_i`, `lifted_j`, `lifted_costs` (the clusters are connected in the graph of the edges `i`, `j`):
```python
node_labels, lower_bound, duration_ms, timeline = rama_py.rama([0, 1], [1, 2], [-1, -1], opts, lifted_i=[0], lifted_j=[2], lifted_costs=[10])
```
All solver options of the CLI are attributes of `multicut_solver_options` (e.g. `opts.fusion = True`, `opts.pdhg_separators = 3`).

The solver supports different modes which can be chosen by initializing multicut_solver_options by following:
- `"P"`: For running purely primal algorithm (best runtime).
- `"PD"`: This one offers good runtime vs quality tradeoff and is the default solver.
- `"PD+"`: For better quality primal algorithm (worse runtime).
- `"D"`: For only computing the lower bound.
### Input format:
RAMA normally expects that:
1. Node indices always start from 0 and there are no missing node indices. For example on a graph with 1000 nodes, the node indices should be in [0, 999].
2. There are no duplicate edges.

Graphs that violate this are accepted as well, by the C++ CLI and the python interface: duplicate edges are merged (their costs are summed, also those of a lifted edge parallel to a base edge) and nodes without edges become clusters of their own. With `opts.sanitize_graph = True` (python interface, multicut only) the nodes without edges are left out of the problem and get the label -1. Also see [this issue](https://github.com/pawelswoboda/RAMA/issues/26#issuecomment-1029949689) for more discussion.
### Parameters:
The default set of parameters are defined [here](include/multicut_solver_options.h) which correspond to algorithm `PD` from the paper. This algorithm offers best compute time versus solution quality trade-off.  Parameters for other variants are:

 - **Fast purely primal algorithm (P)**:
 This algorithm can be slightly worse than sequential CPU heuristics but is 30 to 50 times faster (on GPU).
	```bash
	./rama_text_input_gpu -i <PATH_TO_MULTICUT_INSTANCE> -s P
	```
- **Better quality primal algorithm (PD+)** :
This algorithm can even be better than CPU solvers in terms of solution quality as it uses dual information. Still, it is 5 to 10 faster than best CPU solver (on GPU).
	```bash
	./rama_text_input_gpu -i <PATH_TO_MULTICUT_INSTANCE> -s PD+
	```
- **Dual algorithm (D)**:
Use this algorithm for only computing the lower bound. Our lower bounds are slightly better than [ICP](http://proceedings.mlr.press/v80/lange18a.html) and are computed up to 100 times faster (on GPU).
	```bash
	./rama_text_input_gpu -i <PATH_TO_MULTICUT_INSTANCE> -s D
	```

All parameter variants work with both `rama_text_input_gpu` and `rama_text_input_cpu`. Run `./rama_text_input_gpu --help` or `./rama_text_input_cpu --help` for details.

The presets set these options (explicit options on the command line override them):

| preset | lower bound: `--max-cycle-length-lb` / `--num-dual-itr-lb` / `--num-outer-itr-dual` | contraction levels: `--max-cycle-length-primal` / `--num-dual-itr-primal` | |
|---|---|---|---|
| `PD` (default) | 5 / 160 / 1 | 4 / 80 | `--local-search-cycles 1` |
| `P` | 0 / 0 / 1 (no dual) | 0 / 0 (no dual) | `--local-search-cycles 0` |
| `PD+` | 5 / 160 / 1 | 5 / 160 | `--local-search-cycles 1` |
| `D` | 4 / 200 / 5 | - | `--pdhg-primal-cycles 32`, `--pdhg-omega 0.03`, `--only-lb` |

All options with their defaults (see `--help` for the descriptions):
- general: `-i`, `-o` (file for the node labels), `-s` (`PD`), `--only-lb`, `--max-time` (-1 = unlimited), `-v`
- lower bound: `--max-cycle-length-lb` (5), `--num-dual-itr-lb` (160), `--num-outer-itr-dual` (1), `--pdhg-omega` (0.1), `--pdhg-restart-period` (250), `--pdhg-primal-cycles` (0 = off), `--pdhg-separators` (0 = off), `--pdhg-separator-radius` (4), `--pdhg-two-partitions` (0 = off), `--pdhg-band-slack` (-1 = off), `--pdhg-band-max-dist` (0 = any), `--pdhg-band-sparse` (0 = all), `--pdhg-max-rows` (60000000), `--max-raw-triangles` (32000000), `--no-lifted-cut-constraints`
- contraction: `--max-cycle-length-primal` (4), `--num-dual-itr-primal` (80), `--mean-multiplier-mm` (0.05), `--matching-thresh-crossover` (0.05), `--no-lifted-triangle-contraction`, `--bfs-bisect-after` (20), `--host-small-edges` (20000), `--host-tail-edges` (5000)
- local search: `--local-search-cycles` (1, 0 = off), `--ls-multilevel`, `--local-search-rounds` (100)
- fusion: `--fusion`, `--fusion-mbo` (8), `--fusion-mbo-rounds` (10), `--fusion-mbo-power` (4), `--fusion-random` (0), `--fusion-noise` (0.5), `--fusion-field` (0), `--fusion-field-amp` (0.3), `--fusion-field-iters` (10)

- **MST contraction and small graphs**:
The MST contraction removes conflicts (a repulsive edge inside a tree) by a breadth-first search from the repulsive edges. After `--bfs-bisect-after` iterations (20; 0 = search until done), or earlier when a frontier would grow beyond 2^24 entries, the remaining conflicts are cut at once by rank bisection, which bounds the time and memory of levels with very long tree paths or very many conflicts. In the GPU solver, steps on small graphs run on one CPU core, where they cost less than the launch and synchronisation latency of their kernels: the contraction mapping and the merge loop of graphs with fewer than `--host-small-edges` directed edges (20000), and all remaining contraction levels including their duals once base and lifted graph have fewer than `--host-tail-edges` directed edges (5000); 0 turns either off. The CPU solver ignores both.

- **Local search** (one cycle in PD and PD+):
After contraction, the clustering can be refined by parallel node moves between clusters followed by greedy merging (`--local-search-cycles 5`), optionally moving whole groups of the contraction hierarchy first (`--ls-multilevel`). Local search never increases the energy and works for multicut and lifted multicut, on CPU and GPU. In Python, set `opts.local_search_cycles` and `opts.local_search_multilevel`.
	```bash
	./rama_text_input_gpu -i <PATH_TO_INSTANCE> -s PD --local-search-cycles 5 --ls-multilevel
	```
- **Fusion** (off by default, lifted multicut):
`--fusion` improves the decomposition of PD by fusing it with other proposals: nodes are grouped where the proposals agree, and the problem contracted by these groups is solved by the same algorithm, one proposal after the other (never worse than the best proposal). By default the proposals are the purely primal decomposition and 8 threshold dynamics proposals (`--fusion-mbo`): two-colourings of the graph by signed diffusion and thresholding from a random start, whose domain walls stick to the contours and close their gaps across attractive regions, which is what the greedy contraction misses. More proposals for more time: `--fusion-random K` (contraction on perturbed costs), and `--fusion-field K` (costs perturbed by a smooth random field).
	```bash
	./rama_text_input_gpu -i <PATH_TO_INSTANCE> -s PD --fusion
	./rama_text_input_gpu -i <PATH_TO_INSTANCE> -s PD --fusion --local-search-cycles 5 --ls-multilevel --fusion-random 16 --fusion-field 16
	```
	40 BSDS lifted multicut instances (154k nodes, 3.1M edges, single CPU thread): PD -1,012,785 in 36 s per image, `--fusion` -1,038,917 (-2.6%, better on 38 images, worse on none) in 58 s, the second line -1,044,488 (-3.1%) in 266 s (measured with the since removed `--fusion-orig` proposal in addition).
- **Stronger lifted relaxation** (off by default):
`--pdhg-separators 3` adds lifted separator inequalities to the lower bound: if u and v are joined, the path joining them meets every u-v separator of the base graph inside their cluster. Violated ones are separated on the primal iterate of the dual solver from the second separation round on (1 = breadth-first layers around u and v up to `--pdhg-separator-radius`, 2 = minimum separators by max-flow in the neighbourhood of u and v, 3 = both). They matter when attractive lifted edges span repulsive base edges (15 synthetic lifted instances, D preset: bound 2.2% tighter); on image segmentation instances, whose lifted costs follow the base paths, they are rarely violated.
`--pdhg-two-partitions 4` adds lifted 2-partition inequalities: a node w is joined with a set T of two or three nodes in at most one group (the 2-partition inequality of clique partitioning on K4 if all pairs of T + w are edges), and it is joined with a node of T only if it is joined with a node of every breadth-first layer around w that lies before T (the lifted form; `3` = this form with two nodes T only, `5` = also two nodes w, w' with three nodes T, the 2-partition inequality of K5 and its lifted form). Separated on the primal iterate like the separators: the candidates are the pairs and triples of fractional edges at every node, the layers (up to `--pdhg-separator-radius`) cost one table per node. They matter for frustrated costs (15 synthetic lifted instances, D preset, on top of `--pdhg-separators 3`: bound 3.2% tighter than D with `4`, 3.3% with `5`; gap to the best known solutions 5.0% without both, 2.7% with the separators, 1.6% / 1.5% with both; random costs on dense graphs: gap 76% -> 39%) and work for plain multicut as well (K4 and K5 inequalities); on image segmentation instances and on knott-3d they change the bound by 0.1% or less.
- **Dual solver**: the lower bound is computed with a first-order LP solver (restarted Halpern PDHG) on the separated cycle and lifted cut inequalities. The D preset runs 5 separation rounds of 200 iterations (the last one 400) with cycles of up to 4 edges, and from the second round on also separates triangles and long cycles violated by the primal iterate. `--num-dual-itr-lb` / `--num-dual-itr-primal` set the PDHG iterations per separation round for the lower bound / on every contraction level, `--num-outer-itr-dual` the separation rounds, `--pdhg-omega` the primal weight. For the primal heuristic (PD, PD+), the contraction continues on the reduced costs of the dual; where they vanish (at most 1% of the mean absolute cost), they do not tell whether an edge is joined, and the primal iterate x decides instead (attractive costs scaled by 1 - 2x; repulsive costs kept where the LP cuts the edge and replaced by the reduced costs where it joins it; triangulation chords 0). Earlier versions computed these costs by min-marginal passes over the triangle and cut factors (message passing). Without them, and with four times the PDHG iterations, the primal weight raised from 0.03 to 0.1 and one cycle of local search, PD takes 43% less time at 0.55% lower energy (200 BSDS lifted multicut instances; the energy gain comes from the local search, see SPEEDUP_RESULTS.md). `--pdhg-primal-cycles L` (32 in the D preset, off otherwise) additionally separates cycles of up to L edges that the rounded primal solution violates; these are long cycles around open boundaries that the cycle search misses (BSDS 80x80 crop, 10 rounds: -995 -> -981). They need many separation rounds: with `--num-outer-itr-dual 25 --num-dual-itr-lb 400 --pdhg-primal-cycles 32` the bound on all 200 BSDS lifted instances is 8.8% tighter than the bound of the former message passing solver (6.0% with the D preset), at about 1.5 min per image on an RTX 4090 (e.g. 104010: -686, best known solution -561).
  Earlier versions computed the bound by message passing (dual block coordinate ascent on triangle and cut factors). It was removed: it stalls below the LP value, while PDHG converges to it (200 BSDS lifted instances, D preset, RTX 4090: 6.0% tighter at 1.4x the time, with `--num-outer-itr-dual 3` 4.4% tighter at 0.55x the time; plain multicut: about the same bounds, 7-40x faster on knott-3d, slightly weaker on CREMI), and PD is on par or slightly better with it (200 BSDS lifted instances, RTX 4090: -5,504,855 vs -5,496,463 at 20% less time).


## PyTorch support (Optional):
These functions are GPU-only. The above-mentioned Python solver takes input in CPU memory and then copies to GPU memory. In cases where this takes too much time we offer additional (optional) functionality in Python bindings which allow to directly use the GPU tensors and return the result in GPU memory. For this there are two options:

- **Binding via pointers to GPU memory:**
Does not require compiling RAMA with PyTorch support (as done below). This option passes the GPU memory pointers to RAMA (the data is not modified). See
`test\test_pytorch_pointers.py` for usage.

- **Direct binding of Torch Tensors:**
To use this functionality ensure that PyTorch is built with the same CUDA version as the one used in this code and the ABI's match (see https://discuss.pytorch.org/t/undefined-symbol-when-import-lltm-cpp-extension/32627/7 for more info). Support for PyTorch can be enabled by:
```
WITH_TORCH=ON pip install setup.py
```
After this you should be able to run `test/test_pytorch.py` without any errors. To suppress solver command line output set `opts.verbose=False`.

## References
If you use this work please cite as
```
@inproceedings{abbas2022rama,
  title={RAMA: A Rapid Multicut Algorithm on GPU},
  author={Abbas, Ahmed and Swoboda, Paul},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={8193--8202},
  year={2022}
}
