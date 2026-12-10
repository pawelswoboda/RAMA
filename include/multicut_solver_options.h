#pragma once
#include <CLI/CLI.hpp>

struct multicut_solver_options {
    std::string input_file;
    std::string output_sol_file="";
    // Dual solver (restarted Halpern PDHG on the LP relaxation, pdhg_dual_solver.h): cycles of at most this
    // length and this many PDHG iterations per separation round for the lower bound / on the contracted graphs.
    int max_cycle_length_lb = 5;
    int num_dual_itr_lb = 40;
    int max_cycle_length_primal = 3;
    int num_dual_itr_primal = 20;
    int num_outer_itr_dual = 1;
    float mean_multiplier_mm = 0.05;
    float matching_thresh_crossover_ratio = 0.05;
    float tri_memory_factor = 2.0;
    float triangle_budget_ratio = 0;
    // Ceiling on triangles materialized by one cycle finder before
    // deduplication. Quadrangle/pentagon enumeration is O(deg^2)/O(deg^3) per
    // repulsive edge, so on dense graphs the raw count runs into the billions
    // while the distinct count stays small. 32M triangles is ~0.5 GB of output
    // plus sort scratch, and far more than any graph yields after dedup.
    long long max_raw_triangles = 32 * 1000 * 1000;
    // Ring factors (lifted connectivity, see lifted_ring_factors.h) for BFS layers up to this
    // depth in the base graph (0 = off). Only used together with lifted cut constraints.
    int ring_radius = 0;
    // K4 cutting planes (hub facets of the clique partitioning polytope of 4-cliques, e.g. odd 3-wheels)
    // in the lower bound computation, on 4-cliques formed by two triangles sharing an edge, at most this
    // many triangles per edge (0 = off).
    int k4_factors = 0;
    // PDHG primal weight pdhg_omega * mean |cost|, restarts every pdhg_restart_period iterations.
    float pdhg_omega = 0.03f;
    int pdhg_restart_period = 250;
    // Rounding costs after PDHG: this many min-marginal passes over the triangle / cut factors of
    // the final dual (pdhg_lp::decode) move their min-marginals onto the edges (0 = reduced costs).
    int pdhg_decode = 2;
    // Primal cycle separation in the PDHG lower bound (pdhg_lp::add_primal_cycles): cycles of at most
    // this many edges closed by cut variables inside components of joined variables (0 = off).
    int pdhg_primal_cycles = 0;
    // BFS forests (different roots) per round of primal cycle separation: more cycles around each contour
    int pdhg_primal_cycle_trees = 1;
    // Band stars in the PDHG lower bound (pdhg_lp::add_band_stars): all cycles
    // around an open boundary in a band of slack max(slack, ratio * length) around the shortest one (-1 = off);
    // candidates per round (only those whose shortest path has at most max_dist hops, 0 = any), edges per band, new
    // triangles per round, no new bands beyond max rows.
    int pdhg_band_slack = -1;
    float pdhg_band_ratio = 0.25f;
    int pdhg_band_candidates = 1000;
    int pdhg_band_max_dist = 0;
    int pdhg_band_sparse = 0;
    int pdhg_band_edges = 200000;
    long long pdhg_band_triangles = 4000000;
    int pdhg_max_rows = 60000000;
    bool only_compute_lb = false;
    int max_time_sec = -1;
    bool dump_timeline = false;
    bool verbose = false;
    bool sanitize_graph = false;
    bool use_lifted_cut_constraints = true;
    bool lifted_path_contraction = false;
    bool lifted_matching = false;
    bool lifted_triangle_contraction = true;
    int local_search_cycles = 0;
    int local_search_rounds = 100;
    bool local_search_multilevel = false;
    // Fusion (PDHG only): the decomposition of the primal-dual algorithm, that of the purely primal
    // contraction and that of contracting the rounding costs of an LP solve (fusion_lp_rounds rounds of
    // fusion_lp_iter PDHG iterations) are fused: nodes are grouped where all agree and the problem
    // contracted by the groups is solved by the same algorithm, with fusion again up to fusion_depth levels.
    // On problems with at most fusion_flat_nodes nodes, the flat rounding costs are contracted as well.
    bool fusion = false;
    int fusion_lp_rounds = 5;
    int fusion_lp_iter = 200;
    int fusion_depth = 1;
    int fusion_flat_nodes = 20000;
    // primal cycles in the LP solve of fusion; roundings of that many LP solutions of the cutting plane
    // loop (the final one, then those after rounds 2^k) are proposals
    int fusion_primal_cycles = 0;
    int fusion_lp_snapshots = 1;
    // also fuse the decomposition of the primal-dual algorithm on the original costs (every level's dual is
    // solved on the contracted original costs and only chooses the contraction set)
    bool fusion_orig = false;
    // proposals of the purely primal contraction on costs perturbed by factors 1 + fusion_noise * [-1, 1]
    int fusion_random = 0;
    float fusion_noise = 0.3f;
    // proposals perturbed in addition by a smooth random field on the nodes (costs scaled by 1 + amp * field *
    // sign(c), field = i.i.d. noise averaged over iters rounds), fused in a chain of their own
    int fusion_field = 0;
    float fusion_field_amp = 0.3f;
    int fusion_field_iters = 10;
    // how proposals are fused: all (at once), seq (best so far with one after the other), both
    std::string fusion_mode = "all";
    std::string long_cycle_method = "bfs";

    multicut_solver_options() { }
    multicut_solver_options(const std::string& solver_type) {
        apply_solver_type(solver_type);
    }

    multicut_solver_options(
        const int _max_cycle_length_lb,
        const int _num_dual_itr_lb,
        const int _max_cycle_length_primal,
        const int _num_dual_itr_primal,
        const int _num_outer_itr_dual,
        const float _mean_multiplier_mm,
        const float _matching_thresh_crossover_ratio,
        const float _tri_memory_factor,
        const bool _only_compute_lb,
        const int _max_time_sec,
        const bool _dump_timeline = false,
        const bool _sanitize_graph = false) :
        max_cycle_length_lb(_max_cycle_length_lb),
        num_dual_itr_lb(_num_dual_itr_lb),
        max_cycle_length_primal(_max_cycle_length_primal),
        num_dual_itr_primal(_num_dual_itr_primal),
        num_outer_itr_dual(_num_outer_itr_dual),
        mean_multiplier_mm(_mean_multiplier_mm),
        matching_thresh_crossover_ratio(_matching_thresh_crossover_ratio),
        tri_memory_factor(_tri_memory_factor),
        only_compute_lb(_only_compute_lb),
        max_time_sec(_max_time_sec),
        dump_timeline(_dump_timeline),
        sanitize_graph(_sanitize_graph)
    {}

    int from_cl(int argc, char** argv) {
        CLI::App app{
            "RAMA: Rapid Algorithm for Multicut Problem\n"
            "\n"
            "Solves the multicut (correlation clustering) problem on a graph.\n"
            "Edges with positive costs prefer endpoints in the same cluster;\n"
            "edges with negative costs prefer endpoints in different clusters.\n"
            "\n"
            "Solver types (--solver-type):\n"
            "  PD   Primal-dual (default). Best time/quality tradeoff.\n"
            "  P    Purely primal. Fastest, lower quality.\n"
            "  PD+  Extended primal-dual. Best quality, slower.\n"
            "  D    Dual only. Computes lower bound, no clustering."
        };

        // --- Input / Output ---
        app.add_option("-i,--input", input_file,
            "Path to input graph (.txt in MULTICUT format)")
            ->required()->check(CLI::ExistingPath)
            ->group("Input/Output");
        app.add_option("-o,--output", output_sol_file,
            "Path to save output node labeling (.txt)")
            ->group("Input/Output");

        // --- Solver type preset ---
        // The preset is applied as soon as -s is parsed; the other options
        // are assigned after parsing, so explicit flags override the preset.
        app.add_option_function<std::string>("-s,--solver-type",
            [this](const std::string& solver_type) { apply_solver_type(solver_type); },
            "Solver preset: P, PD (default), PD+, or D")
            ->check(CLI::IsMember({"P", "PD", "PD+", "D"}))
            ->trigger_on_parse()
            ->group("Solver");

        // --- Dual solver options ---
        app.add_option("--max-cycle-length-lb", max_cycle_length_lb,
            "Max cycle length for initial lower-bound computation [0-100]")
            ->check(CLI::Range(0, 100))
            ->group("Dual solver");
        app.add_option("--num-dual-itr-lb", num_dual_itr_lb,
            "PDHG iterations per separation round for the lower bound")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--num-outer-itr-dual", num_outer_itr_dual,
            "Outer dual iterations (re-detects conflicted cycles)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--long-cycle-method", long_cycle_method,
            "Method for cycles longer than 5: \"bfs\" or \"mst\"")
            ->check(CLI::IsMember({"bfs", "mst"}))
            ->group("Dual solver");

        // --- Primal solver options ---
        app.add_option("--max-cycle-length-primal", max_cycle_length_primal,
            "Max cycle length for primal reparametrization [0-100]")
            ->check(CLI::Range(0, 100))
            ->group("Primal solver");
        app.add_option("--num-dual-itr-primal", num_dual_itr_primal,
            "PDHG iterations on every contraction level")
            ->check(CLI::NonNegativeNumber)
            ->group("Primal solver");
        app.add_option("--mean-multiplier-mm", mean_multiplier_mm,
            "Matching threshold as fraction of mean positive-edge cost")
            ->check(CLI::NonNegativeNumber)
            ->group("Primal solver");
        app.add_option("--matching-thresh-crossover", matching_thresh_crossover_ratio,
            "Contract/node ratio at which to switch from matching to MST contraction (>1 = always MST)")
            ->check(CLI::NonNegativeNumber)
            ->group("Primal solver");

        // --- Solver flags ---
        app.add_flag("--only-lb", only_compute_lb,
            "Only compute the lower bound, skip primal solve")
            ->group("Solver");
        app.add_option("--max-time", max_time_sec,
            "Time limit in seconds (-1 = unlimited)")
            ->group("Solver");
        app.add_flag("--sanitize-graph", sanitize_graph,
            "Handle graphs with isolated nodes (labels will be -1 for those)")
            ->group("Solver");
        app.add_flag("--lifted-cut-constraints,!--no-lifted-cut-constraints",
            use_lifted_cut_constraints,
            "Use lifted cut constraints when lifted edges are present (default: on)")
            ->group("Solver");
        app.add_flag("--lifted-path-contraction,!--no-lifted-path-contraction",
            lifted_path_contraction,
            "Contract base paths of attractive lifted edges before matching/MST (default: off)")
            ->group("Solver");
        app.add_flag("--lifted-matching,!--no-lifted-matching", lifted_matching,
            "Use matching contraction also on lifted instances (default: off, MST only)")
            ->group("Solver");
        app.add_flag("--lifted-triangle-contraction,!--no-lifted-triangle-contraction",
            lifted_triangle_contraction,
            "When contraction on true costs stops, merge attractive lifted edges with a common "
            "base neighbour if the triangle's total cost is positive (default: on)")
            ->group("Solver");
        app.add_option("--local-search-cycles", local_search_cycles,
            "Cycles of node-move local search plus greedy merging after contraction (0 = off)")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_flag("--ls-multilevel,!--no-ls-multilevel", local_search_multilevel,
            "First local search cycle refines along the contraction hierarchy, coarse to fine")
            ->group("Solver");
        app.add_option("--local-search-rounds", local_search_rounds,
            "Max parallel move rounds per local search cycle")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_flag("--fusion,!--no-fusion", fusion,
            "Fuse the decompositions of PD, P and LP rounding by solving the problem contracted where they "
            "agree (PDHG dual method only)")
            ->group("Solver");
        app.add_option("--fusion-lp-rounds", fusion_lp_rounds,
            "Separation rounds of the LP solve for the rounding proposal of --fusion")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-depth", fusion_depth,
            "Levels of fusion: the fused problem is solved with fusion again while the depth is not reached")
            ->check(CLI::PositiveNumber)
            ->group("Solver");
        app.add_option("--fusion-flat-nodes", fusion_flat_nodes,
            "Largest problem (nodes) on which fusion also contracts the flat LP rounding costs 1 - 2x")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-primal-cycles", fusion_primal_cycles,
            "Primal cycle length in the LP solve of --fusion (0 = off)")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-lp-snapshots", fusion_lp_snapshots,
            "Number of LP solutions of the cutting plane loop of --fusion whose roundings are proposals")
            ->check(CLI::PositiveNumber)
            ->group("Solver");
        app.add_option("--fusion-mode", fusion_mode,
            "Fusion of the proposals: all (at once), seq (the best so far with one after the other), both")
            ->check(CLI::IsMember({"all", "seq", "both"}))
            ->group("Solver");
        app.add_option("--fusion-random", fusion_random,
            "Proposals of the purely primal contraction on randomly perturbed costs for --fusion")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-noise", fusion_noise,
            "Relative cost perturbation of the --fusion-random proposals")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-field", fusion_field,
            "Proposals for --fusion perturbed by a smooth random field (regions that tend to merge or to cut), fused "
            "in a chain of their own")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-field-amp", fusion_field_amp,
            "Amplitude of the field of the --fusion-field proposals")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_option("--fusion-field-iters", fusion_field_iters,
            "Rounds of neighbour averaging of the field of the --fusion-field proposals (region size)")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");
        app.add_flag("--fusion-orig,!--no-fusion-orig", fusion_orig,
            "Also fuse the decomposition of the primal-dual algorithm on the original costs "
            "(the dual of every level only chooses the contraction set)")
            ->group("Solver");
        app.add_option("--fusion-lp-iter", fusion_lp_iter,
            "PDHG iterations per round of the LP solve for the rounding proposal of --fusion")
            ->check(CLI::NonNegativeNumber)
            ->group("Solver");

        // --- Advanced ---
        app.add_option("--tri-memory-factor", tri_memory_factor,
            "Expected triangles per repulsive edge (for memory pre-allocation)")
            ->check(CLI::PositiveNumber)
            ->group("Advanced");
        app.add_option("--triangle-budget-ratio", triangle_budget_ratio,
            "Keep only top fraction of triangles by cycle strength (0 = no limit)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--ring-radius", ring_radius,
            "Lifted ring factors on BFS layers up to this depth (0 = off)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--k4-factors", k4_factors,
            "K4 cutting planes (partitions of 4-cliques) in the lower bound computation, built from up to "
            "this many triangles per edge (0 = off)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-omega", pdhg_omega,
            "PDHG primal weight relative to the mean |cost|")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-restart-period", pdhg_restart_period,
            "PDHG: new Halpern anchor every this many iterations")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-decode", pdhg_decode,
            "PDHG: min-marginal passes that move the factors' min-marginals onto the edges "
            "for the primal heuristics (0 = reduced costs)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-primal-cycle-trees", pdhg_primal_cycle_trees,
            "BFS forests with different roots per round of primal cycle separation")
            ->check(CLI::PositiveNumber)
            ->group("Solver");
        app.add_option("--pdhg-band-slack", pdhg_band_slack,
            "PDHG: band stars, all cycles around an open boundary of the primal iterate in a band of this slack around "
            "the shortest one (-1 = off)")
            ->group("Dual solver");
        app.add_option("--pdhg-band-ratio", pdhg_band_ratio,
            "PDHG: band slack at least this fraction of the length of the shortest cycle")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-band-candidates", pdhg_band_candidates,
            "PDHG: band stars for at most this many cut variables per round")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-band-max-dist", pdhg_band_max_dist,
            "PDHG: band stars only for cut variables whose endpoints are joined by a path of at most this many hops "
            "(0 = any)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-band-sparse", pdhg_band_sparse,
            "PDHG: band stars over the base edges and a pseudo-random 1 / k of the other variables only (0 = all)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-band-edges", pdhg_band_edges,
            "PDHG: skip bands with more edges")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-band-triangles", pdhg_band_triangles,
            "PDHG: at most this many new band star triangles per round")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-max-rows", pdhg_max_rows,
            "PDHG: no new band stars once the LP has this many rows (GPU memory: about 110 B per row at the peak)")
            ->check(CLI::PositiveNumber)
            ->group("Dual solver");
        app.add_option("--pdhg-primal-cycles", pdhg_primal_cycles,
            "PDHG: separate cycles of at most this length closed by cut variables inside components "
            "of joined variables of the primal iterate (0 = off)")
            ->check(CLI::NonNegativeNumber)
            ->group("Dual solver");
        app.add_option("--max-raw-triangles", max_raw_triangles,
            "Max triangles a cycle finder may materialize before dedup (0 = no limit). "
            "Bounds memory on dense graphs, where pentagon search is O(deg^3) per edge")
            ->check(CLI::NonNegativeNumber)
            ->group("Advanced");

        // --- Debug ---
        app.add_flag("-v,--verbose", verbose,
            "Print detailed solver progress")
            ->group("Debug");
        app.add_flag("--dump-timeline", dump_timeline,
            "Record clustering at each contraction step (slow)")
            ->group("Debug");

        try {
            app.parse(argc, argv);
        } catch (const CLI::ParseError &e) {
            return app.exit(e);
        }

        return -1;
    }

    std::string get_string() const
    {
        return std::string("<multicut_solver_options>:") +
            "max_cycle_length_lb: " + std::to_string(max_cycle_length_lb) +
            ", num_dual_itr_lb: " + std::to_string(num_dual_itr_lb) +
            ", num_dual_itr_primal: " + std::to_string(num_dual_itr_primal) +
            ", max_cycle_length_primal: " + std::to_string(max_cycle_length_primal) +
            ", num_outer_itr_dual: " + std::to_string(num_outer_itr_dual) +
            ", mean_multiplier_mm: " + std::to_string(mean_multiplier_mm) +
            ", matching_thresh_crossover_ratio: " + std::to_string(matching_thresh_crossover_ratio) +
            ", tri_memory_factor: " + std::to_string(tri_memory_factor) +
            ", triangle_budget_ratio: " + std::to_string(triangle_budget_ratio) +
            ", max_raw_triangles: " + std::to_string(max_raw_triangles) +
            ", ring_radius: " + std::to_string(ring_radius) +
            ", k4_factors: " + std::to_string(k4_factors) +
            ", pdhg_omega: " + std::to_string(pdhg_omega) +
            ", pdhg_restart_period: " + std::to_string(pdhg_restart_period) +
            ", pdhg_decode: " + std::to_string(pdhg_decode) +
            ", pdhg_primal_cycles: " + std::to_string(pdhg_primal_cycles) +
            ", pdhg_primal_cycle_trees: " + std::to_string(pdhg_primal_cycle_trees) +
            ", pdhg_band_slack: " + std::to_string(pdhg_band_slack) +
            ", pdhg_band_ratio: " + std::to_string(pdhg_band_ratio) +
            ", pdhg_band_candidates: " + std::to_string(pdhg_band_candidates) +
            ", pdhg_band_max_dist: " + std::to_string(pdhg_band_max_dist) +
            ", pdhg_band_sparse: " + std::to_string(pdhg_band_sparse) +
            ", pdhg_band_edges: " + std::to_string(pdhg_band_edges) +
            ", pdhg_band_triangles: " + std::to_string(pdhg_band_triangles) +
            ", pdhg_max_rows: " + std::to_string(pdhg_max_rows) +
            ", only_compute_lb: " + std::to_string(only_compute_lb) +
            ", max_time_sec: " + std::to_string(max_time_sec) +
            ", sanitize_graph: " + std::to_string(sanitize_graph) +
            ", use_lifted_cut_constraints: " + std::to_string(use_lifted_cut_constraints) +
            ", lifted_path_contraction: " + std::to_string(lifted_path_contraction) +
            ", lifted_matching: " + std::to_string(lifted_matching) +
            ", lifted_triangle_contraction: " + std::to_string(lifted_triangle_contraction) +
            ", local_search_cycles: " + std::to_string(local_search_cycles) +
            ", local_search_rounds: " + std::to_string(local_search_rounds) +
            ", local_search_multilevel: " + std::to_string(local_search_multilevel) +
            ", fusion: " + std::to_string(fusion) +
            ", fusion_lp_rounds: " + std::to_string(fusion_lp_rounds) +
            ", fusion_lp_iter: " + std::to_string(fusion_lp_iter) +
            ", fusion_depth: " + std::to_string(fusion_depth) +
            ", fusion_flat_nodes: " + std::to_string(fusion_flat_nodes) +
            ", fusion_primal_cycles: " + std::to_string(fusion_primal_cycles) +
            ", fusion_lp_snapshots: " + std::to_string(fusion_lp_snapshots) +
            ", fusion_orig: " + std::to_string(fusion_orig) +
            ", fusion_mode: " + fusion_mode +
            ", fusion_random: " + std::to_string(fusion_random) +
            ", fusion_noise: " + std::to_string(fusion_noise) +
            ", fusion_field: " + std::to_string(fusion_field) +
            ", fusion_field_amp: " + std::to_string(fusion_field_amp) +
            ", fusion_field_iters: " + std::to_string(fusion_field_iters) +
            ", long_cycle_method: " + long_cycle_method +
            ", verbose: " + std::to_string(verbose) + "\n";
    }

    void print() const
    {
        std::cout<<this->get_string();
    }

private:
    void apply_solver_type(const std::string& solver_type) {
        if (solver_type == "PD")
        {
            // defaults are already PD
        }
        else if (solver_type == "P")
        {
            max_cycle_length_lb = 0;
            num_dual_itr_lb = 0;
            max_cycle_length_primal = 0;
            num_dual_itr_primal = 0;
        }
        else if (solver_type == "PD+")
        {
            max_cycle_length_lb = 5;
            num_dual_itr_lb = 40;
            max_cycle_length_primal = 5;
            num_dual_itr_primal = 40;
        }
        else if (solver_type == "D")
        {
            max_cycle_length_lb = 5;
            num_dual_itr_lb = 200;
            num_outer_itr_dual = 5;
            only_compute_lb = true;
        }
        else
        {
            throw std::runtime_error("Invalid solver type: " + solver_type +
                ". Must be one of: P, PD, PD+, D");
        }
    }
};