// ABSOLUTE PATH: rust/ipomdp-core/src/tree.rs
// ==============================================================================
// BELIEF-TREE SEARCH WITH EXACT OBSERVATION BRANCHING (THE RUST CORE OF planning/mcts.py)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. The algorithm is the one documented in src/ipomdp/planning/mcts.py (sections 1-6 there):
//      decision node s -> edge (s, a) with R(s, a) and P(o | s, a) -> one child tau(s, a, o) per kept o.
//    - Expanding a node creates all |A| x |O| children at once, each with a leaf estimate V(child), so every
//      action has a one-step lookahead value from the moment its parent is expanded.
//    - Expectimax backups: V^(s) = max_a Q(s, a) once s is expanded (else its leaf value);
//      Q(s, a) = R(s, a) + gamma * sum_o P(o | s, a) V^(tau(s, a, o)). A mean backup was measured to get WORSE with
//      more search (mcts.py, section 2), so it is not offered.
//    - PUCT selection: argmax_a Q_norm(s, a) + c_puct P(a) sqrt(N(s) + 1) / (1 + N(s, a)), N(s) the sum of the
//      node's edge visits, Q_norm min-max normalised over every Q computed in the root's tree (0.5 until two
//      distinct values exist), ties to the FIRST maximum. P is uniform below the root; at the root it is mixed
//      with Dirichlet(alpha) noise of weight epsilon when epsilon > 0 (training collection).
//    - Descent below the chosen edge samples o ~ P(o | s, a) over the kept branches.
//    - Pruning (observation_prune = eps > 0, Wumpus World's 33 observations): an edge keeps the branches with
//      P(o | s, a) >= eps and renormalises them; the largest neglected mass of a search is reported. eps = 0 keeps
//      every branch, zero-probability ones included, and does not renormalise.
//    - Output: temperature 0 gives a one-hot on argmax_a Q(root, a) (first maximum); temperature T > 0 gives
//      visit counts shaped as (N(a) / max N)^(1/T), normalised.
// 2. What the migration changed against the Python tree (design decision 2026-12-02: deterministic, not bit-identical):
//    - Random draws come from one keyed stream per (planner seed, search index, root) (rng.rs, section 2) instead
//      of one numpy Generator shared by all roots in order. Roots are independent trees, so they are processed in
//      parallel (rayon) with results independent of the thread count. The planner's checkpoint state is the pair
//      (seed, number of searches done), which makes resume exact.
//    - Summation is plain left-to-right f64 everywhere (the Q accumulation, the pruned mass, the cumulative
//      branch probabilities); no numpy pairwise reduction exists to mimic.
// 3. Memory layout (why this is fast):
//    - One arena per root: nodes, edges and branch arrays (probability, cumulative probability, leaf value,
//      materialised child, observation index, state handle) in flat Vecs. No per-node heap object, no hashing.
//    - Children are materialised lazily (as in mcts.py section 7a): a branch keeps its leaf value as a float and
//      gets a Node only when a descent enters it. An expansion keeps about 15 branches per node on Wumpus, of which
//      one or two are ever entered.
//    - A node's state is an opaque u64 HANDLE. The tree never sees states; whoever expands (Python's learned
//      model, or a native model, section 4) resolves handles. Handles of kept branches are numbered
//      consecutively in expansion order, so the owner of the states can store exactly the kept children.
// 4. Two ways to drive a search:
//    - Stepwise (the learned planner; ipomdp-py exposes it to Python): begin() -> submit(root expansion) ->
//      repeat [select() -> the caller expands the returned leaf handles in ONE batched network call ->
//      submit(expansion)] -> finish(). This keeps the contract of mcts.py: one batched expand per simulation
//      step over all roots, so the GPU sees the same batch sizes as before while the tree costs microseconds.
//    - Native (exact models in Rust: the exact-belief Wumpus model of wumpus.rs and, since phase 5, the exact
//      model of a finite POMDP, exact_model.rs): a NativeModel expands a node itself and the driver (run_native)
//      runs every simulation of a root without returning to Python. The model owns its nodes in a Vec indexed by
//      the handle (the root is 0, kept children are pushed in handle order), so it can complete a lazy node from its
//      parent before expanding it. Each root runs on its own rayon thread with two keyed streams: (seed, search,
//      root) for the tree and (seed, search, root, 1) for the model (rollouts), so results do not depend on the
//      thread count.
//    - Two entry points: search_native (the Wumpus planner) keeps one RootSummary per root and drops the trees
//      (memory stays at one tree per thread); combine() turns the summaries into the SearchResult of finish().
//      BatchSearch::search_native (the TreeSearch of planning/mcts.py with an exact finite-POMDP model) keys its
//      roots exactly as begin() does and keeps the trees, so finish(), export_root() and check_invariants() work
//      as after a stepwise search: with the same expansions the two drivers build the same trees, bit for bit.
// 5. Fail loudly: non-finite rewards, values or probabilities, negative probabilities, an edge whose kept
//    probability mass is zero and every shape mismatch are errors (never sanitised, never skipped).
// ==============================================================================

use crate::rng::Rng;
use rayon::prelude::*;

/// Marks a branch whose child node has not been materialised.
const NONE: u32 = u32::MAX;
/// A step runs on rayon's pool only when roots x |A| x |O| reaches this many branches. Measured 2026-12-03
/// (reports/2026-12-02_rust_migration/compare_trees.py): at 64 Tiger roots (384 branches) four threads made a
/// search 40% slower than one (23 against 32 ms), because waking the pool costs more than a root's microsecond of
/// work. Results never depend on the choice (one keyed stream per root).
const PARALLEL_MIN_BRANCHES: usize = 32_768;

/// Search hyper-parameters shared by every root.
#[derive(Clone, Debug)]
pub struct TreeConfig {
    pub num_actions: usize,
    pub num_observations: usize,
    pub discount: f64,
    pub num_simulations: usize,
    pub c_puct: f64,
    pub dirichlet_alpha: f64,
    pub dirichlet_epsilon: f64,
    pub observation_prune: f64,
}

impl TreeConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.num_actions == 0 || self.num_observations == 0 {
            return Err(format!("need |A| >= 1 and |O| >= 1, got {} and {}", self.num_actions, self.num_observations));
        }
        if self.num_simulations < 1 {
            return Err(format!("num_simulations must be >= 1, got {}", self.num_simulations));
        }
        if !(self.discount >= 0.0 && self.discount <= 1.0) {
            return Err(format!("discount must lie in [0, 1], got {}", self.discount));
        }
        if !(self.c_puct >= 0.0 && self.c_puct.is_finite()) {
            return Err(format!("c_puct must be finite and >= 0, got {}", self.c_puct));
        }
        if !(0.0..=1.0).contains(&self.dirichlet_epsilon) {
            return Err(format!("dirichlet_epsilon must lie in [0, 1], got {}", self.dirichlet_epsilon));
        }
        if self.dirichlet_epsilon > 0.0 && !(self.dirichlet_alpha > 0.0 && self.dirichlet_alpha.is_finite()) {
            return Err(format!("dirichlet_alpha must be positive, got {}", self.dirichlet_alpha));
        }
        let limit = 1.0 / self.num_observations as f64;
        if !(self.observation_prune >= 0.0 && self.observation_prune < limit) {
            return Err(format!("observation_prune must lie in [0, 1/|O|) = [0, {limit}), got {}", self.observation_prune));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    leaf_value: f64,
    cached_value: f64,
    expanded: bool,
    visits: u32,
    edge_start: u32,
    state: u64,
}

impl Node {
    fn new(leaf_value: f64, state: u64) -> Self {
        Node { leaf_value, cached_value: f64::NAN, expanded: false, visits: 0, edge_start: 0, state }
    }

    #[inline]
    fn value(&self) -> f64 {
        if self.expanded { self.cached_value } else { self.leaf_value }
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    reward: f64,
    q: f64,
    visits: u32,
    start: u32,
    len: u32,
}

/// One root's search tree (section 3).
#[derive(Clone, Debug)]
pub struct RootTree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    prob: Vec<f64>,
    cumulative: Vec<f64>,
    leaf: Vec<f64>,
    child: Vec<u32>,
    observation: Vec<u32>,
    state: Vec<u64>,
    min_q: f64,
    max_q: f64,
    c_root: Vec<f64>,
    rng: Rng,
    path: Vec<(u32, u32)>,
    pending: u32,
    depth_sum: u64,
    depth_count: u64,
    depth_max: u32,
    max_pruned_mass: f64,
}

/// What one root's expansion produced for its kept branches.
pub struct Kept {
    /// Branch rows a * |O| + o of the kept branches, in handle order.
    pub rows: Vec<u32>,
}

impl RootTree {
    /// A root with leaf value 0 (as mcts.py) and state handle `root_state`; draws its root prior (section 1).
    pub fn new(cfg: &TreeConfig, mut rng: Rng, root_state: u64) -> Result<Self, String> {
        let num_a = cfg.num_actions;
        let uniform = 1.0 / num_a as f64;
        let c_root = if cfg.dirichlet_epsilon > 0.0 {
            let noise = rng.dirichlet(cfg.dirichlet_alpha, num_a)?;
            noise.iter().map(|&d| cfg.c_puct * ((1.0 - cfg.dirichlet_epsilon) * uniform + cfg.dirichlet_epsilon * d)).collect()
        } else {
            vec![cfg.c_puct * uniform; num_a]
        };
        Ok(RootTree {
            nodes: vec![Node::new(0.0, root_state)],
            edges: Vec::new(),
            prob: Vec::new(),
            cumulative: Vec::new(),
            leaf: Vec::new(),
            child: Vec::new(),
            observation: Vec::new(),
            state: Vec::new(),
            min_q: f64::INFINITY,
            max_q: f64::NEG_INFINITY,
            c_root,
            rng,
            path: Vec::new(),
            pending: 0,
            depth_sum: 0,
            depth_count: 0,
            depth_max: 0,
            max_pruned_mass: 0.0,
        })
    }

    #[inline]
    fn record(&mut self, q: f64) {
        if q > self.max_q { self.max_q = q; }
        if q < self.min_q { self.min_q = q; }
    }

    #[inline]
    fn normalize(&self, q: f64) -> f64 {
        if self.max_q > self.min_q { (q - self.min_q) / (self.max_q - self.min_q) } else { 0.5 }
    }

    /// Q = R + gamma * sum_k p_k V^(child_k), accumulated left to right (section 2).
    fn refresh_edge(&mut self, e: usize, discount: f64) -> f64 {
        let Edge { reward, start, len, .. } = self.edges[e];
        let mut acc = 0.0;
        for k in start as usize..(start + len) as usize {
            let c = self.child[k];
            let v = if c == NONE { self.leaf[k] } else { self.nodes[c as usize].value() };
            acc += self.prob[k] * v;
        }
        let q = reward + discount * acc;
        self.edges[e].q = q;
        q
    }

    fn refresh_node(&mut self, n: usize, num_a: usize) {
        let start = self.nodes[n].edge_start as usize;
        let mut best = f64::NEG_INFINITY;
        for e in &self.edges[start..start + num_a] {
            if e.q > best { best = e.q; }
        }
        self.nodes[n].cached_value = best;
    }

    /// Expands the pending node with rewards (|A|), probabilities and child values (|A| x |O|, row-major).
    /// Kept branches get handles first_handle, first_handle + 1, ... in order; returns their rows (section 3).
    pub(crate) fn expand_pending(&mut self, cfg: &TreeConfig, rewards: &[f64], probs: &[f64], values: &[f64],
                      first_handle: u64) -> Result<Kept, String> {
        let (num_a, num_o) = (cfg.num_actions, cfg.num_observations);
        if rewards.len() != num_a || probs.len() != num_a * num_o || values.len() != num_a * num_o {
            return Err(format!("expansion shapes: rewards {}, probs {}, values {} for |A| = {num_a}, |O| = {num_o}",
                               rewards.len(), probs.len(), values.len()));
        }
        let n = self.pending as usize;
        if self.nodes[n].expanded {
            return Err("internal: expanding a node twice".into());
        }
        let edge_start = self.edges.len();
        let mut rows = Vec::new();
        let mut handle = first_handle;
        for a in 0..num_a {
            let reward = rewards[a];
            if !reward.is_finite() {
                return Err(format!("non-finite reward {reward} for action {a}"));
            }
            let p = &probs[a * num_o..(a + 1) * num_o];
            let v = &values[a * num_o..(a + 1) * num_o];
            let mut total = 0.0;
            for (o, (&po, &vo)) in p.iter().zip(v).enumerate() {
                if !(po >= 0.0 && po.is_finite()) {
                    return Err(format!("invalid probability {po} for action {a}, observation {o}"));
                }
                if !vo.is_finite() {
                    return Err(format!("non-finite child value {vo} for action {a}, observation {o}"));
                }
                total += po;
            }
            let start = self.prob.len();
            let mut running = 0.0;
            if cfg.observation_prune > 0.0 {
                let mut mass = 0.0;
                for &po in p { if po >= cfg.observation_prune { mass += po; } }
                if !(mass > 0.0) {
                    return Err(format!("action {a}: no observation reaches the prune threshold {} (total mass {total})",
                                       cfg.observation_prune));
                }
                let pruned = 1.0 - mass / total;
                if pruned > self.max_pruned_mass { self.max_pruned_mass = pruned; }
                for o in 0..num_o {
                    if p[o] >= cfg.observation_prune {
                        let q = p[o] / mass;
                        running += q;
                        self.push_branch(q, running, v[o], o, handle);
                        handle += 1;
                        rows.push((a * num_o + o) as u32);
                    }
                }
            } else {
                if !(total > 0.0) {
                    return Err(format!("action {a}: observation probabilities sum to {total}"));
                }
                for o in 0..num_o {
                    running += p[o];
                    self.push_branch(p[o], running, v[o], o, handle);
                    handle += 1;
                    rows.push((a * num_o + o) as u32);
                }
            }
            let len = self.prob.len() - start;
            self.edges.push(Edge { reward, q: 0.0, visits: 0, start: start as u32, len: len as u32 });
        }
        self.nodes[n].edge_start = edge_start as u32;
        self.nodes[n].expanded = true;
        for e in edge_start..edge_start + num_a {
            let q = self.refresh_edge(e, cfg.discount);
            self.record(q);
        }
        self.refresh_node(n, num_a);
        Ok(Kept { rows })
    }

    #[inline]
    fn push_branch(&mut self, p: f64, cumulative: f64, leaf: f64, o: usize, handle: u64) {
        self.prob.push(p);
        self.cumulative.push(cumulative);
        self.leaf.push(leaf);
        self.child.push(NONE);
        self.observation.push(o as u32);
        self.state.push(handle);
    }

    /// PUCT (section 1) at node n with c_puct * P(a) given per action.
    fn select_action(&self, n: usize, c_prior: &[f64]) -> usize {
        let start = self.nodes[n].edge_start as usize;
        let edges = &self.edges[start..start + c_prior.len()];
        let total: u32 = edges.iter().map(|e| e.visits).sum();
        let root = ((total + 1) as f64).sqrt();
        let (mut best, mut best_score) = (0, f64::NEG_INFINITY);
        for (a, e) in edges.iter().enumerate() {
            let score = self.normalize(e.q) + c_prior[a] * root / (1.0 + e.visits as f64);
            if score > best_score {
                best = a;
                best_score = score;
            }
        }
        best
    }

    /// Descends from the root to an unexpanded node; returns its state handle and makes it pending.
    pub(crate) fn select(&mut self, c_uniform: &[f64]) -> u64 {
        self.path.clear();
        let mut n = 0usize;
        while self.nodes[n].expanded {
            let a = if n == 0 {
                let c_root = std::mem::take(&mut self.c_root);
                let a = self.select_action(n, &c_root);
                self.c_root = c_root;
                a
            } else {
                self.select_action(n, c_uniform)
            };
            let e = self.nodes[n].edge_start as usize + a;
            let Edge { start, len, .. } = self.edges[e];
            let (start, len) = (start as usize, len as usize);
            let cumulative = &self.cumulative[start..start + len];
            let target = self.rng.uniform() * cumulative[len - 1];
            let k = cumulative.partition_point(|&c| c <= target).min(len - 1);
            self.path.push((n as u32, e as u32));
            let b = start + k;
            if self.child[b] == NONE {
                self.nodes.push(Node::new(self.leaf[b], self.state[b]));
                self.child[b] = (self.nodes.len() - 1) as u32;
            }
            n = self.child[b] as usize;
        }
        let depth = self.path.len() as u32;
        self.depth_sum += depth as u64;
        self.depth_count += 1;
        if depth > self.depth_max { self.depth_max = depth; }
        self.pending = n as u32;
        self.nodes[n].state
    }

    /// Backs the pending leaf's new value up its path (mcts.py search loop, after the expansion).
    pub(crate) fn backup(&mut self, cfg: &TreeConfig) {
        let leaf = self.pending as usize;
        self.nodes[leaf].visits += 1;
        for i in (0..self.path.len()).rev() {
            let (n, e) = self.path[i];
            let q = self.refresh_edge(e as usize, cfg.discount);
            self.record(q);
            self.edges[e as usize].visits += 1;
            self.nodes[n as usize].visits += 1;
            self.refresh_node(n as usize, cfg.num_actions);
        }
    }

    fn root_edges(&self, num_a: usize) -> &[Edge] {
        let start = self.nodes[0].edge_start as usize;
        &self.edges[start..start + num_a]
    }

    /// The root's results, kept after the tree itself is dropped (native searches, section 4).
    pub fn summary(&self, num_a: usize) -> RootSummary {
        let edges = self.root_edges(num_a);
        RootSummary {
            visit_counts: edges.iter().map(|e| e.visits as f64).collect(),
            q_values: edges.iter().map(|e| e.q).collect(),
            depth_sum: self.depth_sum,
            depth_count: self.depth_count,
            depth_max: self.depth_max,
            max_pruned_mass: self.max_pruned_mass,
        }
    }

    /// Number of materialised nodes (tests and memory telemetry).
    pub fn num_nodes(&self) -> usize { self.nodes.len() }

    /// Checks the expectimax invariant on every expanded node (tests): cached V^ = max_a [R + gamma sum p V^].
    pub fn check_invariants(&self, cfg: &TreeConfig) -> Result<(), String> {
        for (i, node) in self.nodes.iter().enumerate() {
            if !node.expanded { continue; }
            let mut best = f64::NEG_INFINITY;
            let mut visits = 0;
            for e in &self.edges[node.edge_start as usize..node.edge_start as usize + cfg.num_actions] {
                let mut acc = 0.0;
                for k in e.start as usize..(e.start + e.len) as usize {
                    let c = self.child[k];
                    acc += self.prob[k] * if c == NONE { self.leaf[k] } else { self.nodes[c as usize].value() };
                }
                let q = e.reward + cfg.discount * acc;
                if q != e.q { return Err(format!("node {i}: cached Q {} != recomputed {q}", e.q)); }
                best = best.max(q);
                visits += e.visits;
            }
            if best != node.cached_value { return Err(format!("node {i}: cached V {} != {best}", node.cached_value)); }
            if i != 0 && visits + 1 != node.visits {
                return Err(format!("node {i}: {} visits but its edges hold {visits} (+1 for its expansion)", node.visits));
            }
        }
        Ok(())
    }

    /// The subtree below node n to `depth` decision levels, for the search-tree figure (telemetry/visualizers.py).
    pub fn export(&self, n: usize, depth: usize, num_a: usize) -> NodeExport {
        let node = &self.nodes[n];
        let edges = if node.expanded && depth > 0 {
            Some((0..num_a).map(|a| {
                let e = &self.edges[node.edge_start as usize + a];
                let range = e.start as usize..(e.start + e.len) as usize;
                let children = range.clone().map(|k| {
                    let c = self.child[k];
                    if c == NONE {
                        NodeExport { visits: 0, value: self.leaf[k], edges: None }
                    } else {
                        self.export(c as usize, depth - 1, num_a)
                    }
                }).collect();
                EdgeExport {
                    visits: e.visits,
                    q: e.q,
                    reward: e.reward,
                    observations: self.observation[range.clone()].to_vec(),
                    probabilities: self.prob[range].to_vec(),
                    children,
                }
            }).collect())
        } else {
            None
        };
        NodeExport { visits: node.visits, value: node.value(), edges }
    }
}

/// A node of an exported subtree.
#[derive(Clone, Debug)]
pub struct NodeExport {
    pub visits: u32,
    pub value: f64,
    pub edges: Option<Vec<EdgeExport>>,
}

/// An action edge of an exported subtree.
#[derive(Clone, Debug)]
pub struct EdgeExport {
    pub visits: u32,
    pub q: f64,
    pub reward: f64,
    pub observations: Vec<u32>,
    pub probabilities: Vec<f64>,
    pub children: Vec<NodeExport>,
}

/// Root-level results of a finished search (one row per root, row-major |roots| x |A|).
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub policy: Vec<f64>,
    pub visit_counts: Vec<f64>,
    pub q_values: Vec<f64>,
    pub mean_depth: f64,
    pub max_depth: u32,
    pub max_pruned_mass: f64,
}

/// One root's results (RootTree::summary).
#[derive(Clone, Debug)]
pub struct RootSummary {
    pub visit_counts: Vec<f64>,
    pub q_values: Vec<f64>,
    depth_sum: u64,
    depth_count: u64,
    depth_max: u32,
    max_pruned_mass: f64,
}

/// The policy and statistics of a search from its roots' summaries (section 1, output).
pub fn combine(roots: &[RootSummary], num_a: usize, temperature: f64) -> Result<SearchResult, String> {
    if !(temperature >= 0.0 && temperature.is_finite()) {
        return Err(format!("temperature must be finite and >= 0, got {temperature}"));
    }
    let mut policy = Vec::with_capacity(roots.len() * num_a);
    let mut counts = Vec::with_capacity(policy.capacity());
    let mut q_values = Vec::with_capacity(policy.capacity());
    let (mut depth_sum, mut depth_count, mut depth_max, mut pruned) = (0u64, 0u64, 0u32, 0.0f64);
    for root in roots {
        let (c, q) = (&root.visit_counts, &root.q_values);
        if temperature == 0.0 {
            let mut best = 0;
            for a in 1..num_a { if q[a] > q[best] { best = a; } }
            policy.extend((0..num_a).map(|a| if a == best { 1.0 } else { 0.0 }));
        } else {
            let top = c.iter().cloned().fold(0.0, f64::max);
            let shaped: Vec<f64> = c.iter().map(|&x| (x / top).powf(1.0 / temperature)).collect();
            let total: f64 = shaped.iter().sum();
            policy.extend(shaped.iter().map(|&s| s / total));
        }
        counts.extend_from_slice(c);
        q_values.extend_from_slice(q);
        depth_sum += root.depth_sum;
        depth_count += root.depth_count;
        depth_max = depth_max.max(root.depth_max);
        pruned = pruned.max(root.max_pruned_mass);
    }
    Ok(SearchResult {
        policy,
        visit_counts: counts,
        q_values,
        mean_depth: depth_sum as f64 / depth_count as f64,
        max_depth: depth_max,
        max_pruned_mass: pruned,
    })
}

/// What one native expansion returns (section 4): rewards (|A|), probabilities and child values (|A| x |O|,
/// row-major) and one candidate child per (a, o); the tree keeps some of them, the driver stores those.
pub struct NativeExpansion<N> {
    pub rewards: Vec<f64>,
    pub probs: Vec<f64>,
    pub values: Vec<f64>,
    pub children: Vec<Option<N>>,
}

impl<N> Default for NativeExpansion<N> {
    fn default() -> Self {
        NativeExpansion { rewards: Vec::new(), probs: Vec::new(), values: Vec::new(), children: Vec::new() }
    }
}

/// A model the tree can expand without leaving Rust (section 4, native driving). `nodes[handle]` is the node to
/// expand; the model may complete it (e.g. materialise its belief from its parent's) before filling `out`. `rng` is
/// the root's own model stream (rollouts), keyed like the tree's, so native searches are deterministic too.
pub trait NativeModel: Sync {
    type Node: Send;
    fn expand(&self, nodes: &mut Vec<Self::Node>, handle: usize, rng: &mut Rng,
              out: &mut NativeExpansion<Self::Node>) -> Result<(), String>;
}

/// Runs one root's whole search in Rust (section 4): the root expansion, then num_simulations simulations, each
/// expanding its leaf through the model. `tree` is a fresh RootTree whose root has handle 0; the model draws from
/// the root's stream keyed (key, 1). The nodes are dropped at the end; the tree stays with the caller.
fn run_native<M: NativeModel>(cfg: &TreeConfig, model: &M, tree: &mut RootTree, root: M::Node, key: [u64; 3])
                              -> Result<(), String> {
    let c_uniform = vec![cfg.c_puct / cfg.num_actions as f64; cfg.num_actions];
    let mut model_rng = Rng::from_key(&[key[0], key[1], key[2], 1]);
    let mut nodes = vec![root];
    let mut out = NativeExpansion::default();
    let mut handle = 0usize;
    for step in 0..=cfg.num_simulations {
        out.children.clear();
        model.expand(&mut nodes, handle, &mut model_rng, &mut out)?;
        if out.children.len() != cfg.num_actions * cfg.num_observations {
            return Err(format!("native expansion returned {} children, expected |A| x |O| = {}",
                               out.children.len(), cfg.num_actions * cfg.num_observations));
        }
        let first = nodes.len() as u64;
        let kept = tree.expand_pending(cfg, &out.rewards, &out.probs, &out.values, first)?;
        for &row in &kept.rows {
            let child = out.children[row as usize].take()
                .ok_or_else(|| format!("native expansion has no child for kept branch {row}"))?;
            nodes.push(child);
        }
        if step > 0 { tree.backup(cfg); }
        if step == cfg.num_simulations { break; }
        handle = tree.select(&c_uniform) as usize;
    }
    Ok(())
}

/// Searches one root entirely in Rust (run_native) and returns its summary; the tree and its nodes are dropped
/// (memory stays at one tree per thread).
pub fn search_native_root<M: NativeModel>(cfg: &TreeConfig, model: &M, root: M::Node, key: [u64; 3])
                                          -> Result<RootSummary, String> {
    let mut tree = RootTree::new(cfg, Rng::from_key(&key), 0)?;
    run_native(cfg, model, &mut tree, root, key)?;
    Ok(tree.summary(cfg.num_actions))
}

/// Searches every root in parallel (rayon; RAYON_NUM_THREADS) with keys (seed, search, root): results do not
/// depend on the thread count.
pub fn search_native<M: NativeModel>(cfg: &TreeConfig, model: &M, roots: Vec<M::Node>, seed: u64, search: u64)
                                     -> Result<Vec<RootSummary>, String> {
    cfg.validate()?;
    roots.into_par_iter().enumerate()
        .map(|(i, root)| search_native_root(cfg, model, root, [seed, search, i as u64]))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    AwaitRootExpansion,
    AwaitLeafExpansion { done: usize },
    ReadyToSelect { done: usize },
}

/// A batch of independent root trees searched together (section 4, stepwise driving).
pub struct BatchSearch {
    pub cfg: TreeConfig,
    seed: u64,
    searches: u64,
    roots: Vec<RootTree>,
    c_uniform: Vec<f64>,
    phase: Phase,
    next_handle: u64,
}

impl BatchSearch {
    pub fn new(cfg: TreeConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let c_uniform = vec![cfg.c_puct / cfg.num_actions as f64; cfg.num_actions];
        Ok(BatchSearch { cfg, seed, searches: 0, roots: Vec::new(), c_uniform, phase: Phase::Idle, next_handle: 0 })
    }

    /// Checkpoint state (section 2): the seed and the number of searches started.
    pub fn rng_state(&self) -> (u64, u64) { (self.seed, self.searches) }

    pub fn set_rng_state(&mut self, seed: u64, searches: u64) -> Result<(), String> {
        if !matches!(self.phase, Phase::Idle) {
            return Err("set_rng_state during a search".into());
        }
        self.seed = seed;
        self.searches = searches;
        Ok(())
    }

    pub fn num_roots(&self) -> usize { self.roots.len() }

    fn parallel(&self) -> bool {
        self.roots.len() * self.cfg.num_actions * self.cfg.num_observations >= PARALLEL_MIN_BRANCHES
    }

    /// Starts a search over `num_roots` roots whose states have handles 0 .. num_roots - 1; the next submit()
    /// must carry their expansion. Handles of children start at num_roots.
    pub fn begin(&mut self, num_roots: usize) -> Result<(), String> {
        if num_roots == 0 {
            return Err("a search needs at least one root".into());
        }
        let search = self.searches;
        self.searches += 1;
        let (cfg, seed) = (&self.cfg, self.seed);
        self.roots = (0..num_roots)
            .map(|i| RootTree::new(cfg, Rng::from_key(&[seed, search, i as u64]), i as u64))
            .collect::<Result<_, _>>()?;
        self.next_handle = num_roots as u64;
        self.phase = Phase::AwaitRootExpansion;
        Ok(())
    }

    /// One leaf per root (section 4): their state handles, in root order.
    pub fn select(&mut self) -> Result<Vec<u64>, String> {
        let done = match self.phase {
            Phase::ReadyToSelect { done } => done,
            p => return Err(format!("select() in phase {p:?}")),
        };
        let c_uniform = &self.c_uniform;
        let handles: Vec<u64> = if self.parallel() {
            self.roots.par_iter_mut().map(|r| r.select(c_uniform)).collect()
        } else {
            self.roots.iter_mut().map(|r| r.select(c_uniform)).collect()
        };
        self.phase = Phase::AwaitLeafExpansion { done };
        Ok(handles)
    }

    /// The expansion of every root's pending node (rows in root order): rewards (R, |A|), probabilities and child
    /// values (R, |A|, |O|), flattened row-major. Returns the kept branch rows as flat indices into the
    /// (R, |A|, |O|) block, in handle order: kept child j of this call has handle `first_handle + j`, where
    /// first_handle is returned too. Returns whether the search has run all its simulations.
    pub fn submit(&mut self, rewards: &[f64], probs: &[f64], values: &[f64]) -> Result<(u64, Vec<u64>, bool), String> {
        let num_roots = self.roots.len();
        let (num_a, num_o) = (self.cfg.num_actions, self.cfg.num_observations);
        if rewards.len() != num_roots * num_a || probs.len() != num_roots * num_a * num_o || values.len() != probs.len() {
            return Err(format!("submit shapes: rewards {}, probs {}, values {} for {num_roots} roots, |A| = {num_a}, |O| = {num_o}",
                               rewards.len(), probs.len(), values.len()));
        }
        let (in_simulation, done) = match self.phase {
            Phase::AwaitRootExpansion => (false, 0),
            Phase::AwaitLeafExpansion { done } => (true, done + 1),
            p => return Err(format!("submit() in phase {p:?}")),
        };
        let cfg = &self.cfg;
        let work = |(i, root): (usize, &mut RootTree)| -> Result<Kept, String> {
            let (ra, rao) = (i * num_a, i * num_a * num_o);
            let kept = root.expand_pending(cfg, &rewards[ra..ra + num_a], &probs[rao..rao + num_a * num_o],
                                           &values[rao..rao + num_a * num_o], 0)?;
            if in_simulation { root.backup(cfg); }
            Ok(kept)
        };
        let kept: Vec<Kept> = if self.parallel() {
            self.roots.par_iter_mut().enumerate().map(work).collect::<Result<_, _>>()?
        } else {
            self.roots.iter_mut().enumerate().map(work).collect::<Result<_, _>>()?
        };
        // Handles were numbered from 0 within each root; shift them to consecutive global handles (section 3).
        let first_handle = self.next_handle;
        let mut offset = first_handle;
        let mut flat = Vec::with_capacity(kept.iter().map(|k| k.rows.len()).sum());
        for (i, (root, k)) in self.roots.iter_mut().zip(&kept).enumerate() {
            let count = k.rows.len();
            let tail = root.state.len() - count;
            for h in &mut root.state[tail..] { *h += offset; }
            flat.extend(k.rows.iter().map(|&r| (i * num_a * num_o) as u64 + r as u64));
            offset += count as u64;
        }
        self.next_handle = offset;
        let finished = done == self.cfg.num_simulations;
        self.phase = if finished { Phase::Idle } else { Phase::ReadyToSelect { done } };
        Ok((first_handle, flat, finished))
    }

    /// A whole search through a native model (section 4): the roots are keyed as begin() keys them, (seed, search,
    /// root), and run on rayon's pool when the search is large enough (PARALLEL_MIN_BRANCHES; results never depend
    /// on it). The trees stay for finish(), export_root() and check_invariants(); a failed search leaves none, so
    /// finish() cannot return an earlier search's results.
    pub fn search_native<M: NativeModel>(&mut self, model: &M, roots: Vec<M::Node>) -> Result<(), String> {
        if !matches!(self.phase, Phase::Idle) {
            return Err(format!("search_native() during a stepwise search (phase {:?})", self.phase));
        }
        if roots.is_empty() {
            return Err("a search needs at least one root".into());
        }
        self.roots.clear();
        let search = self.searches;
        self.searches += 1;
        let (cfg, seed) = (&self.cfg, self.seed);
        let work = |(i, root): (usize, M::Node)| -> Result<RootTree, String> {
            let key = [seed, search, i as u64];
            let mut tree = RootTree::new(cfg, Rng::from_key(&key), 0)?;
            run_native(cfg, model, &mut tree, root, key)?;
            Ok(tree)
        };
        let branches = roots.len() * (cfg.num_simulations + 1) * cfg.num_actions * cfg.num_observations;
        self.roots = if branches >= PARALLEL_MIN_BRANCHES {
            roots.into_par_iter().enumerate().map(work).collect::<Result<_, _>>()?
        } else {
            roots.into_iter().enumerate().map(work).collect::<Result<_, _>>()?
        };
        self.next_handle = 0;
        Ok(())
    }

    /// Root results of the finished search (section 1, output).
    pub fn finish(&self, temperature: f64) -> Result<SearchResult, String> {
        if self.phase != Phase::Idle || self.roots.is_empty() {
            return Err(format!("finish() before the search ran all simulations (phase {:?})", self.phase));
        }
        let num_a = self.cfg.num_actions;
        combine(&self.roots.iter().map(|r| r.summary(num_a)).collect::<Vec<_>>(), num_a, temperature)
    }

    /// The subtree of root i (telemetry).
    pub fn export_root(&self, i: usize, depth: usize) -> Result<NodeExport, String> {
        let root = self.roots.get(i).ok_or_else(|| format!("root {i} of {}", self.roots.len()))?;
        Ok(root.export(0, depth, self.cfg.num_actions))
    }

    /// Expectimax invariants of every root (tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        self.roots.iter().try_for_each(|r| r.check_invariants(&self.cfg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Canonical Tiger with exact beliefs (states: P(tiger left)); handles index a belief arena. The domain tables
    /// are Cassandra's tiger.95 (src/ipomdp/domain/tiger.py): LISTEN -1, a wrong door -100, the right door +10,
    /// listening hears the true side with 0.85, opening resets the problem.
    struct Tiger { beliefs: Vec<f64> }

    impl Tiger {
        fn expand(&self, handle: u64) -> ([f64; 3], [f64; 6], [f64; 6], [f64; 6]) {
            let b = self.beliefs[handle as usize];
            let rewards = [-1.0, -100.0 * b + 10.0 * (1.0 - b), 10.0 * b - 100.0 * (1.0 - b)];
            let hear_left = 0.85 * b + 0.15 * (1.0 - b);
            let probs = [hear_left, 1.0 - hear_left, 0.5, 0.5, 0.5, 0.5];
            let next = [0.85 * b / hear_left, 0.15 * b / (1.0 - hear_left), 0.5, 0.5, 0.5, 0.5];
            (rewards, probs, [0.0; 6], next)
        }
    }

    fn cfg(sims: usize, eps: f64) -> TreeConfig {
        TreeConfig { num_actions: 3, num_observations: 2, discount: 0.95, num_simulations: sims, c_puct: 1.25,
                     dirichlet_alpha: 0.3, dirichlet_epsilon: eps, observation_prune: 0.0 }
    }

    /// Drives a stepwise search with the exact Tiger model; returns the result and the search.
    fn run(roots: &[f64], sims: usize, eps: f64, seed: u64) -> (SearchResult, BatchSearch) {
        let mut tiger = Tiger { beliefs: roots.to_vec() };
        let mut search = BatchSearch::new(cfg(sims, eps), seed).unwrap();
        search.begin(roots.len()).unwrap();
        let mut handles: Vec<u64> = (0..roots.len() as u64).collect();
        loop {
            let (mut r, mut p, mut v, mut next) = (vec![], vec![], vec![], vec![]);
            for &h in &handles {
                let (a, b, c, d) = tiger.expand(h);
                r.extend(a); p.extend(b); v.extend(c); next.push(d);
            }
            let (first, kept, finished) = search.submit(&r, &p, &v).unwrap();
            assert_eq!(first as usize, tiger.beliefs.len());
            for &flat in &kept {
                let (row, ao) = (flat as usize / 6, flat as usize % 6);
                tiger.beliefs.push(next[row][ao]);
            }
            if finished { break; }
            handles = search.select().unwrap();
        }
        (search.finish(0.0).unwrap(), search)
    }

    #[test]
    fn one_simulation_root_values_are_one_step_lookahead() {
        // Zero leaves: after the root expansion Q(b, a) = R(b, a) exactly; one simulation deepens one edge.
        let (res, search) = run(&[0.5, 0.97], 1, 0.0, 0);
        search.check_invariants().unwrap();
        let q = &res.q_values;
        // At b = 0.5 the doors are worth -45 and the first simulation picks LISTEN (Q = -1, the larger normalised
        // Q under equal priors). It expands ONE sampled child k, whose value becomes max(-1, its door rewards);
        // the other child keeps its zero leaf: Q(LISTEN) = -1 + 0.95 * P(o_k) * V^(child_k).
        assert_eq!(q[1], -45.0);
        assert_eq!(q[2], -45.0);
        assert_eq!(res.visit_counts[0..3], [1.0, 0.0, 0.0]);
        let tiger = Tiger { beliefs: vec![0.5] };
        let (_, p, _, next) = tiger.expand(0);
        let best = |b: f64| (-1.0f64).max(-100.0 * b + 10.0 * (1.0 - b)).max(10.0 * b - 100.0 * (1.0 - b));
        let candidates = [-1.0 + 0.95 * p[0] * best(next[0]), -1.0 + 0.95 * p[1] * best(next[1])];
        assert!(candidates.iter().any(|c| (q[0] - c).abs() < 1e-12), "{} vs {candidates:?}", q[0]);
    }

    #[test]
    fn invariants_hold_and_search_is_deterministic() {
        let roots: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
        let (a, sa) = run(&roots, 50, 0.25, 7);
        let (b, _) = run(&roots, 50, 0.25, 7);
        let (c, _) = run(&roots, 50, 0.25, 8);
        sa.check_invariants().unwrap();
        assert_eq!(a.q_values, b.q_values);
        assert_eq!(a.visit_counts, b.visit_counts);
        assert_ne!(a.visit_counts, c.visit_counts);
        // 6,000 roots x 6 branches >= PARALLEL_MIN_BRANCHES: the rayon path; a one-thread pool must give the same
        // bits, and the serial path the same distribution of roots (its first 64 roots are the same trees).
        let many: Vec<f64> = (0..6000).map(|i| (i % 64) as f64 / 63.0).collect();
        let (wide, _) = run(&many, 50, 0.25, 7);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (narrow, _) = pool.install(|| run(&many, 50, 0.25, 7));
        assert_eq!(wide.q_values, narrow.q_values);
        assert_eq!(wide.visit_counts, narrow.visit_counts);
        assert_eq!(wide.q_values[..3 * 64], a.q_values[..]);
        for i in 0..64 {
            let visits: f64 = a.visit_counts[3 * i..3 * i + 3].iter().sum();
            assert_eq!(visits, 50.0);
        }
    }

    #[test]
    fn temperature_shapes_visit_counts() {
        let (_, search) = run(&[0.3, 0.8], 40, 0.25, 3);
        let res = search.finish(0.5).unwrap();
        for i in 0..2 {
            let c = &res.visit_counts[3 * i..3 * i + 3];
            let top = c.iter().cloned().fold(0.0, f64::max);
            let shaped: Vec<f64> = c.iter().map(|x| (x / top).powi(2)).collect();
            let total: f64 = shaped.iter().sum();
            for a in 0..3 {
                assert!((res.policy[3 * i + a] - shaped[a] / total).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn pruning_renormalises_and_reports_mass() {
        let mut c = cfg(4, 0.0);
        c.num_observations = 4;
        c.observation_prune = 0.1;
        let mut search = BatchSearch::new(c, 0).unwrap();
        search.begin(1).unwrap();
        let probs = [0.6, 0.35, 0.04, 0.01, 0.5, 0.5, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25];
        let (_, kept, _) = search.submit(&[0.0; 3], &probs, &[1.0; 12]).unwrap();
        assert_eq!(kept, vec![0, 1, 4, 5, 8, 9, 10, 11]);
        let export = search.export_root(0, 1).unwrap();
        let e0 = &export.edges.as_ref().unwrap()[0];
        assert_eq!(e0.observations, vec![0, 1]);
        assert!((e0.probabilities[0] - 0.6 / 0.95).abs() < 1e-15);
        assert!((search.roots[0].max_pruned_mass - 0.05).abs() < 1e-12);
    }

    /// A native model that fails at its `fail_at`-th expansion (counted over all roots).
    struct Failing { fail_at: usize, calls: std::sync::atomic::AtomicUsize }

    impl NativeModel for Failing {
        type Node = ();
        fn expand(&self, _: &mut Vec<()>, _: usize, _: &mut Rng, out: &mut NativeExpansion<()>) -> Result<(), String> {
            if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1 == self.fail_at {
                return Err("planned failure".into());
            }
            out.rewards = vec![-1.0, 0.0, 1.0];
            out.probs = vec![0.5; 6];
            out.values = vec![0.0; 6];
            out.children = (0..6).map(|_| Some(())).collect();
            Ok(())
        }
    }

    #[test]
    fn a_failed_native_search_leaves_no_trees() {
        let mut search = BatchSearch::new(cfg(5, 0.0), 0).unwrap();
        let ok = Failing { fail_at: usize::MAX, calls: Default::default() };
        search.search_native(&ok, vec![(), ()]).unwrap();
        assert!(search.finish(0.0).is_ok() && search.export_root(1, 2).is_ok());
        let failing = Failing { fail_at: 4, calls: Default::default() };
        assert_eq!(search.search_native(&failing, vec![(), ()]).unwrap_err(), "planned failure");
        assert!(search.finish(0.0).is_err() && search.export_root(0, 1).is_err());
        assert_eq!(search.rng_state(), (0, 2));      // the failed search still counts (its streams were used)
        search.begin(1).unwrap();
        assert!(search.search_native(&ok, vec![()]).unwrap_err().contains("stepwise"));
    }

    #[test]
    fn bad_inputs_fail_loudly() {
        let mut search = BatchSearch::new(cfg(2, 0.0), 0).unwrap();
        assert!(search.select().is_err());
        search.begin(1).unwrap();
        assert!(search.submit(&[0.0; 3], &[0.5; 6], &[f64::NAN; 6]).is_err());
        let mut search = BatchSearch::new(cfg(2, 0.0), 0).unwrap();
        search.begin(1).unwrap();
        assert!(search.submit(&[0.0; 3], &[-0.1, 1.1, 0.5, 0.5, 0.5, 0.5], &[0.0; 6]).is_err());
        assert!(BatchSearch::new(TreeConfig { observation_prune: 0.5, ..cfg(1, 0.0) }, 0).is_err());
    }
}
