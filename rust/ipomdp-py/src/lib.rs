// ABSOLUTE PATH: rust/ipomdp-py/src/lib.rs
// ==============================================================================
// PYTHON BINDINGS OF ipomdp-core (MODULE ipomdp._core, BUILT BY MATURIN)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Conversions only: every algorithm is in rust/ipomdp-core; this file turns numpy arrays into slices and
//    results into numpy arrays and dicts, and core errors into ValueError.
// 2. Arrays cross the boundary as contiguous float64 / int64 numpy arrays (zero-copy on the way in, one copy on
//    the way out). A non-contiguous or wrongly typed array is an error, never silently copied or cast, so a
//    caller cannot hand over float32 network outputs by accident (the tree's arithmetic is float64).
// 3. The GIL is released while Rust works (`Python::detach`), so a Python thread (telemetry, the system monitor)
//    is never blocked by a search step.
// 4. Wumpus (ipomdp-core/src/wumpus.rs): hunter states cross as int64 rows (cell, heading, arrow, alive, done),
//    layouts as indices into the table of domain/wumpus.py (same order), actions and observations as int64; every
//    value is range-checked here, so a wrong index raises instead of wrapping.
// 5. Finite POMDPs: the tables cross as contiguous float64 arrays of the shapes of domain/pomdp.py ((A, S, S),
//    (A, S, O), (A, S), (S,)); beliefs as (B, S) float64, actions and observations as int64 (B,). Since phase 5
//    the exact search model (ExactBeliefModel, ipomdp-core/src/exact_model.rs) expands beliefs for
//    planning/search_model.py's ExactSearchModel, and TreeSearch.search_exact searches it without returning to
//    Python (tree.rs, section 4). Beliefs are copied before the GIL is released, so no other Python thread can
//    change them under the search.
// 6. Thread count: the tree's rayon pool takes RAYON_NUM_THREADS from the environment (default: every core). On
//    the shared machine the queue stages set it (runs/week/STAGE_TEMPLATE.sh).
// 7. The solver, HSVI, the information relaxation, the policy graphs and the two-agent folds are bound in bounds.rs
//    (migration phase 4); Bayes-adaptive POMCP in ba_pomcp.rs, the exact Wumpus belief and the reference agent in
//    wumpus_belief.rs (phase 5).
// ==============================================================================

mod ba_pomcp;
mod bounds;
mod wumpus_belief;

use ipomdp_core::env::BatchedEnv;
use ipomdp_core::exact_model::ExactBeliefModel;
use ipomdp_core::pomdp::FinitePOMDP;
use ipomdp_core::rng::Rng;
use ipomdp_core::tiger::build_tiger;
use ipomdp_core::tree::{BatchSearch, NodeExport, SearchResult, TreeConfig};
use ipomdp_core::wumpus::{self, ExactWumpusModel, ExactWumpusPlanner, Hunter, Leaf, Mask, WumpusWorld};
use numpy::ndarray::{Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
            PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(crate) fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

fn contiguous<'a>(array: &'a PyReadonlyArrayDyn<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a C-contiguous float64 array")))
}

pub(crate) fn matrix<'py>(py: Python<'py>, rows: usize, cols: usize, data: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Array2::from_shape_vec((rows, cols), data)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| value_error(format!("internal shape error: {e}")))
}

fn node_dict<'py>(py: Python<'py>, node: &NodeExport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("visits", node.visits)?;
    d.set_item("value", node.value)?;
    match &node.edges {
        None => d.set_item("edges", py.None())?,
        Some(edges) => {
            let list = PyList::empty(py);
            for e in edges {
                let ed = PyDict::new(py);
                ed.set_item("visits", e.visits)?;
                ed.set_item("q", e.q)?;
                ed.set_item("reward", e.reward)?;
                ed.set_item("observations", e.observations.clone())?;
                ed.set_item("probabilities", e.probabilities.clone())?;
                let children = PyList::empty(py);
                for c in &e.children {
                    children.append(node_dict(py, c)?)?;
                }
                ed.set_item("children", children)?;
                list.append(ed)?;
            }
            d.set_item("edges", list)?;
        }
    }
    Ok(d)
}

/// Stepwise batched belief-tree search (ipomdp-core/src/tree.rs, section 4); driven by planning/mcts.py.
#[pyclass(module = "ipomdp._core")]
struct TreeSearch {
    inner: BatchSearch,
}

#[pymethods]
impl TreeSearch {
    #[new]
    #[pyo3(signature = (num_actions, num_observations, discount, num_simulations, c_puct, dirichlet_alpha,
                        dirichlet_epsilon, observation_prune, seed))]
    #[allow(clippy::too_many_arguments)]
    fn new(num_actions: usize, num_observations: usize, discount: f64, num_simulations: usize, c_puct: f64,
           dirichlet_alpha: f64, dirichlet_epsilon: f64, observation_prune: f64, seed: u64) -> PyResult<Self> {
        let cfg = TreeConfig { num_actions, num_observations, discount, num_simulations, c_puct, dirichlet_alpha,
                               dirichlet_epsilon, observation_prune };
        Ok(TreeSearch { inner: BatchSearch::new(cfg, seed).map_err(value_error)? })
    }

    /// Starts a search over num_roots roots (state handles 0 .. num_roots - 1).
    fn begin(&mut self, num_roots: usize) -> PyResult<()> {
        self.inner.begin(num_roots).map_err(value_error)
    }

    /// One leaf per root: int64 state handles, in root order.
    fn select<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let inner = &mut self.inner;
        let handles = py.detach(|| inner.select()).map_err(value_error)?;
        Ok(handles.into_iter().map(|h| h as i64).collect::<Vec<_>>().into_pyarray(py))
    }

    /// Expansion of the pending nodes: rewards (R, A), probabilities and child values (R, A, O), float64.
    /// Returns (first_handle, kept flat rows into the (R, A, O) block as int64, finished).
    fn submit<'py>(&mut self, py: Python<'py>, rewards: PyReadonlyArrayDyn<'py, f64>,
                   probabilities: PyReadonlyArrayDyn<'py, f64>, values: PyReadonlyArrayDyn<'py, f64>)
                   -> PyResult<(u64, Bound<'py, PyArray1<i64>>, bool)> {
        let r = contiguous(&rewards, "rewards")?;
        let p = contiguous(&probabilities, "probabilities")?;
        let v = contiguous(&values, "values")?;
        let inner = &mut self.inner;
        let (first, kept, finished) = py.detach(|| inner.submit(r, p, v)).map_err(value_error)?;
        Ok((first, kept.into_iter().map(|k| k as i64).collect::<Vec<_>>().into_pyarray(py), finished))
    }

    /// Root results: dict with policy, visit_counts, q_values ((R, A) float64), mean_depth, max_depth,
    /// max_pruned_mass.
    fn finish<'py>(&self, py: Python<'py>, temperature: f64) -> PyResult<Bound<'py, PyDict>> {
        let res = self.inner.finish(temperature).map_err(value_error)?;
        result_dict(py, self.inner.num_roots(), self.inner.cfg.num_actions, res)
    }

    /// A whole search through the exact model of a finite POMDP without returning to Python (tree.rs, section 4;
    /// exact_model.rs): roots (R, S) float64 beliefs, keyed as begin() keys them. finish(), export_root() and
    /// check_invariants() then read its trees, as after a stepwise search.
    fn search_exact(&mut self, py: Python<'_>, model: PyRef<'_, PyExactBeliefModel>, roots: PyReadonlyArray2<'_, f64>)
                    -> PyResult<()> {
        let m = &model.inner;
        let (p, cfg) = (&m.pomdp, &self.inner.cfg);
        if (cfg.num_actions, cfg.num_observations) != (p.num_actions, p.num_observations) || cfg.discount != p.discount {
            return Err(value_error(format!(
                "the tree is set up for |A| = {}, |O| = {}, gamma = {}; the model has {}, {}, {}", cfg.num_actions,
                cfg.num_observations, cfg.discount, p.num_actions, p.num_observations, p.discount)));
        }
        let s = p.num_states;
        if roots.shape()[1] != s {
            return Err(value_error(format!("roots must have shape (R, {s}), got {:?}", roots.shape())));
        }
        let data = roots.as_slice().map_err(|_| value_error("roots must be a C-contiguous float64 array".into()))?;
        let nodes: Vec<Vec<f64>> = data.chunks_exact(s).map(|b| b.to_vec()).collect();
        for b in &nodes { m.check_belief(b).map_err(value_error)?; }
        let inner = &mut self.inner;
        py.detach(|| inner.search_native(m, nodes)).map_err(value_error)
    }

    /// Nested dict of root i's subtree to `depth` decision levels (telemetry/visualizers.py).
    fn export_root<'py>(&self, py: Python<'py>, index: usize, depth: usize) -> PyResult<Bound<'py, PyDict>> {
        node_dict(py, &self.inner.export_root(index, depth).map_err(value_error)?)
    }

    /// (seed, searches started): the planner's whole random state (tree.rs, section 2).
    fn rng_state(&self) -> (u64, u64) {
        self.inner.rng_state()
    }

    fn set_rng_state(&mut self, seed: u64, searches: u64) -> PyResult<()> {
        self.inner.set_rng_state(seed, searches).map_err(value_error)
    }

    /// Expectimax invariants of every root tree (tests).
    fn check_invariants(&self) -> PyResult<()> {
        self.inner.check_invariants().map_err(value_error)
    }
}

fn result_dict<'py>(py: Python<'py>, rows: usize, cols: usize, res: SearchResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("policy", matrix(py, rows, cols, res.policy)?)?;
    d.set_item("visit_counts", matrix(py, rows, cols, res.visit_counts)?)?;
    d.set_item("q_values", matrix(py, rows, cols, res.q_values)?)?;
    d.set_item("mean_depth", res.mean_depth)?;
    d.set_item("max_depth", res.max_depth)?;
    d.set_item("max_pruned_mass", res.max_pruned_mass)?;
    Ok(d)
}

pub(crate) fn small(value: i64, bound: i64, name: &str) -> PyResult<u8> {
    if (0..bound).contains(&value) { Ok(value as u8) } else {
        Err(value_error(format!("{name} {value} out of range [0, {bound})")))
    }
}

fn flag(value: i64, name: &str) -> PyResult<bool> {
    match value { 0 => Ok(false), 1 => Ok(true), _ => Err(value_error(format!("{name} must be 0 or 1, got {value}"))) }
}

pub(crate) fn hunter_from(row: &[i64]) -> PyResult<Hunter> {
    Ok(Hunter { cell: small(row[0], 16, "cell")?, heading: small(row[1], 4, "heading")?, arrow: flag(row[2], "arrow")?,
                alive: flag(row[3], "alive")?, done: flag(row[4], "done")? })
}

pub(crate) fn hunter_row(h: &Hunter) -> [i64; 5] {
    [h.cell as i64, h.heading as i64, h.arrow as i64, h.alive as i64, h.done as i64]
}

pub(crate) fn codes(array: &PyReadonlyArray1<'_, i64>, bound: i64, name: &str) -> PyResult<Vec<u8>> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a contiguous int64 array")))?
        .iter().map(|&v| small(v, bound, name)).collect()
}

/// The layout table (pit bitmask uint16, wumpus cell, gold cell), in domain/wumpus.py's order.
#[pyfunction]
fn wumpus_layouts<'py>(py: Python<'py>) -> PyResult<(Bound<'py, PyArray1<u16>>, Bound<'py, PyArray1<u8>>,
                                                    Bound<'py, PyArray1<u8>>)> {
    let world = WumpusWorld::new(0.5).map_err(value_error)?;
    let (mut pit, mut wumpus, mut gold) = (Vec::new(), Vec::new(), Vec::new());
    for l in 0..world.num_layouts() {
        let (p, w, g) = world.layout(l);
        pit.push(p);
        wumpus.push(w);
        gold.push(g);
    }
    Ok((pit.into_pyarray(py), wumpus.into_pyarray(py), gold.into_pyarray(py)))
}

/// One step of the rules for N (layout, hunter state (N, 5), action): (next states (N, 5), observations, rewards).
#[pyfunction]
fn wumpus_step<'py>(py: Python<'py>, layouts: PyReadonlyArray1<'py, i64>, hunters: PyReadonlyArray2<'py, i64>,
                    actions: PyReadonlyArray1<'py, i64>)
                    -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let world = WumpusWorld::new(0.5).map_err(value_error)?;
    let layouts = layouts.as_slice().map_err(|_| value_error("layouts must be a contiguous int64 array".into()))?;
    let hunters = hunters.as_array();
    let actions = codes(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
    if hunters.shape() != [layouts.len(), 5] || actions.len() != layouts.len() {
        return Err(value_error(format!("need layouts (N,), hunters (N, 5), actions (N,); got {}, {:?}, {}",
                                       layouts.len(), hunters.shape(), actions.len())));
    }
    let (mut next, mut obs, mut rew) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..layouts.len() {
        let l = layouts[i];
        if !(0..world.num_layouts() as i64).contains(&l) { return Err(value_error(format!("layout {l} out of range"))); }
        let row: Vec<i64> = hunters.row(i).to_vec();
        let (n, o, r) = world.step(l as usize, hunter_from(&row)?, actions[i]);
        next.extend_from_slice(&hunter_row(&n));
        obs.push(o as i64);
        rew.push(r);
    }
    Ok((Array2::from_shape_vec((layouts.len(), 5), next).map_err(|e| value_error(e.to_string()))?.into_pyarray(py),
        obs.into_pyarray(py), rew.into_pyarray(py)))
}

/// V_k(l, h) (horizon + 1, L, 257) float32, the full-information values of planning/wumpus_exact_model.py.
#[pyfunction]
fn wumpus_full_information_values<'py>(py: Python<'py>, discount: f64, horizon: usize)
                                       -> PyResult<Bound<'py, PyArray3<f32>>> {
    let world = WumpusWorld::new(discount).map_err(value_error)?;
    let table = py.detach(|| world.full_information_values(&world.outcomes(), horizon).to_klh());
    Array3::from_shape_vec((horizon + 1, world.num_layouts(), wumpus::HUNTER_STATES), table)
        .map(|a| a.into_pyarray(py)).map_err(|e| value_error(e.to_string()))
}

/// The exact-belief Wumpus planner of a batch of games (ipomdp-core/src/wumpus.rs, section 3).
#[pyclass(module = "ipomdp._core")]
struct WumpusExactPlanner {
    inner: ExactWumpusPlanner,
}

#[pymethods]
impl WumpusExactPlanner {
    #[new]
    #[pyo3(signature = (discount, max_steps, leaf, rollouts, num_simulations, c_puct, dirichlet_alpha,
                        dirichlet_epsilon, observation_prune, seed))]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python<'_>, discount: f64, max_steps: u16, leaf: &str, rollouts: u32, num_simulations: usize,
           c_puct: f64, dirichlet_alpha: f64, dirichlet_epsilon: f64, observation_prune: f64, seed: u64)
           -> PyResult<Self> {
        let leaf = Leaf::parse(leaf, rollouts).map_err(value_error)?;
        let world = WumpusWorld::new(discount).map_err(value_error)?;
        let model = py.detach(|| ExactWumpusModel::new(world, leaf, max_steps)).map_err(value_error)?;
        let cfg = TreeConfig { num_actions: wumpus::NUM_ACTIONS, num_observations: wumpus::NUM_OBSERVATIONS, discount,
                               num_simulations, c_puct, dirichlet_alpha, dirichlet_epsilon, observation_prune };
        Ok(WumpusExactPlanner { inner: ExactWumpusPlanner::new(model, cfg, seed).map_err(value_error)? })
    }

    #[getter]
    fn num_games(&self) -> usize { self.inner.num_games() }

    #[getter]
    fn steps_left(&self) -> u16 { self.inner.steps_left() }

    /// New games from their initial observations o_0 (int64, (B,)).
    fn reset(&mut self, observations: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let obs = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
        self.inner.reset(&obs).map_err(value_error)
    }

    /// One exact filter step of every game (int64 actions and observations, (B,)).
    fn update(&mut self, py: Python<'_>, actions: PyReadonlyArray1<'_, i64>, observations: PyReadonlyArray1<'_, i64>)
              -> PyResult<()> {
        let a = codes(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
        let o = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
        let inner = &mut self.inner;
        py.detach(|| inner.update(&a, &o)).map_err(value_error)
    }

    /// One search per running game: the dict of TreeSearch.finish plus "searched" (bool, (B,)).
    fn search<'py>(&mut self, py: Python<'py>, temperature: f64) -> PyResult<Bound<'py, PyDict>> {
        let inner = &mut self.inner;
        let decision = py.detach(|| inner.search(temperature)).map_err(value_error)?;
        let d = result_dict(py, decision.searched.len(), wumpus::NUM_ACTIONS, decision.result)?;
        d.set_item("searched", decision.searched.into_pyarray(py))?;
        Ok(d)
    }

    /// Game i's consistent layouts (bool, (L,)) and hunter state (5,).
    fn game<'py>(&self, py: Python<'py>, i: usize) -> PyResult<(Bound<'py, PyArray1<bool>>, Vec<i64>)> {
        let (mask, h) = self.inner.game(i).map_err(value_error)?;
        let bits: Vec<bool> = (0..self.inner.model.world.num_layouts()).map(|l| mask.get(l)).collect();
        Ok((bits.into_pyarray(py), hunter_row(&h).to_vec()))
    }

    /// The model's expansion of a belief (bool mask (L,), hunter state (5,), steps left): rewards (A,),
    /// probabilities and values (A, O), child hunter states (A, O, 5). Rollouts draw from the stream `key`.
    fn expand<'py>(&self, py: Python<'py>, mask: PyReadonlyArray1<'py, bool>, hunter: Vec<i64>, steps: u16, key: u64)
                   -> PyResult<Bound<'py, PyDict>> {
        let bits = mask.as_slice().map_err(|_| value_error("mask must be a contiguous bool array".into()))?;
        let world = &self.inner.model.world;
        if bits.len() != world.num_layouts() || hunter.len() != 5 {
            return Err(value_error(format!("need a mask of {} layouts and a hunter row of 5", world.num_layouts())));
        }
        let mut m = Mask::empty();
        for (l, &b) in bits.iter().enumerate() { if b { m.set(l); } }
        let h = hunter_from(&hunter)?;
        let mut rng = Rng::from_key(&[key]);
        let e = self.inner.model.expand_mask(&m, h, steps, &mut rng).map_err(value_error)?;
        let (na, no) = (wumpus::NUM_ACTIONS, wumpus::NUM_OBSERVATIONS);
        let hunters: Vec<i64> = e.hunters.iter().flat_map(hunter_row).collect();
        let d = PyDict::new(py);
        d.set_item("rewards", e.rewards.into_pyarray(py))?;
        d.set_item("probabilities", matrix(py, na, no, e.probs)?)?;
        d.set_item("values", matrix(py, na, no, e.values)?)?;
        d.set_item("hunters", Array3::from_shape_vec((na, no, 5), hunters).map_err(|e| value_error(e.to_string()))?
            .into_pyarray(py))?;
        Ok(d)
    }

    fn rng_state(&self) -> (u64, u64) { self.inner.rng_state() }

    fn set_rng_state(&mut self, seed: u64, searches: u64) { self.inner.set_rng_state(seed, searches) }
}

/// B Wumpus games in lock-step with device-independent layout draws (ipomdp-core/src/wumpus.rs, section 6).
#[pyclass(module = "ipomdp._core", name = "WumpusSimulator")]
struct WumpusSim {
    inner: wumpus::WumpusSimulator,
}

#[pymethods]
impl WumpusSim {
    #[new]
    fn new(batch_size: usize, max_steps: u16, seed: u64) -> PyResult<Self> {
        Ok(WumpusSim { inner: wumpus::WumpusSimulator::new(batch_size, max_steps, seed).map_err(value_error)? })
    }

    /// New layouts in every row; o_0 (int64, (B,)).
    fn reset<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.reset().into_iter().map(|o| o as i64).collect::<Vec<_>>().into_pyarray(py)
    }

    /// One step of every row: (o_{t+1} int64 (B,), r_t float32 (B,), truncated).
    fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i64>)
                 -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>, bool)> {
        let a = codes(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
        let out = self.inner.step(&a).map_err(value_error)?;
        Ok((out.observations.into_iter().map(|o| o as i64).collect::<Vec<_>>().into_pyarray(py),
            out.rewards.into_iter().map(|r| r as f32).collect::<Vec<_>>().into_pyarray(py), out.truncated))
    }

    /// Hidden state (B, 6) int64: layout, cell, heading, arrow, wumpus alive, done (WumpusState.as_tensor).
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let rows: Vec<i64> = self.inner.layouts.iter().zip(&self.inner.hunters)
            .flat_map(|(&l, h)| std::iter::once(l as i64).chain(hunter_row(h))).collect();
        Array2::from_shape_vec((self.inner.batch_size(), 6), rows).map(|a| a.into_pyarray(py))
            .map_err(|e| value_error(e.to_string()))
    }

    #[getter]
    fn elapsed(&self) -> u16 { self.inner.elapsed }

    fn rng_state(&self) -> (u64, u64) { self.inner.rng_state() }

    /// Restores (seed, resets), the hidden state (B, 6) and the steps elapsed.
    fn restore(&mut self, seed: u64, resets: u64, state: PyReadonlyArray2<'_, i64>, elapsed: u16) -> PyResult<()> {
        let state = state.as_array();
        if state.shape() != [self.inner.batch_size(), 6] {
            return Err(value_error(format!("state must be ({}, 6), got {:?}", self.inner.batch_size(), state.shape())));
        }
        let mut layouts = Vec::new();
        let mut hunters = Vec::new();
        for row in state.rows() {
            let row = row.to_vec();
            if !(0..u16::MAX as i64).contains(&row[0]) { return Err(value_error(format!("layout {} out of range", row[0]))); }
            layouts.push(row[0] as u16);
            hunters.push(hunter_from(&row[1..])?);
        }
        self.inner.restore(seed, resets, layouts, hunters, elapsed).map_err(value_error)
    }
}

pub(crate) fn shaped<'a>(array: &'a PyReadonlyArrayDyn<'_, f64>, shape: &[usize], name: &str) -> PyResult<&'a [f64]> {
    if array.shape() != shape {
        return Err(value_error(format!("{name} must have shape {shape:?}, got {:?}", array.shape())));
    }
    contiguous(array, name)
}

fn indices(array: &PyReadonlyArray1<'_, i64>, bound: usize, name: &str) -> PyResult<Vec<usize>> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a contiguous int64 array")))?.iter()
        .map(|&v| if v >= 0 && (v as usize) < bound { Ok(v as usize) } else {
            Err(value_error(format!("{name} values must lie in [0, {bound}), got {v}")))
        }).collect()
}

/// The exact search model of a finite POMDP (ipomdp-core/src/exact_model.rs): planning/search_model.py's
/// ExactSearchModel expands through it, and TreeSearch.search_exact searches it natively.
#[pyclass(module = "ipomdp._core", name = "ExactBeliefModel")]
pub(crate) struct PyExactBeliefModel {
    inner: ExactBeliefModel,
}

/// Rewards (N, A), probabilities (N, A, O), children (N, A, O, S) and values (N, A, O) of an expansion.
type ExpansionArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray4<f64>>,
                             Bound<'py, PyArray3<f64>>);

#[pymethods]
impl PyExactBeliefModel {
    /// The model of a FinitePOMDP with leaf vectors (K, S) float64, or None for leaf values 0.
    #[new]
    #[pyo3(signature = (model, leaf_vectors))]
    fn new(model: PyRef<'_, PyPOMDP>, leaf_vectors: Option<PyReadonlyArray2<'_, f64>>) -> PyResult<Self> {
        let s = model.inner.num_states;
        let leaf = match &leaf_vectors {
            None => None,
            Some(v) => {
                if v.shape()[1] != s {
                    return Err(value_error(format!("leaf_vectors must have shape (K, {s}), got {:?}", v.shape())));
                }
                Some(v.as_slice().map_err(|_| value_error("leaf_vectors must be a C-contiguous float64 array".into()))?
                    .to_vec())
            }
        };
        Ok(PyExactBeliefModel { inner: ExactBeliefModel::new(model.inner.clone(), leaf).map_err(value_error)? })
    }

    /// The expansion of beliefs (N, S) float64 (planning/search_model.py, section 2): rewards (N, A), probabilities
    /// (N, A, O), children (N, A, O, S) and leaf values (N, A, O), float64.
    fn expand<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>) -> PyResult<ExpansionArrays<'py>> {
        let p = &self.inner.pomdp;
        let (n, s, na, no) = (beliefs.shape()[0], p.num_states, p.num_actions, p.num_observations);
        if beliefs.shape()[1] != s {
            return Err(value_error(format!("beliefs must have shape (N, {s}), got {:?}", beliefs.shape())));
        }
        let b = beliefs.as_slice().map_err(|_| value_error("beliefs must be a C-contiguous float64 array".into()))?
            .to_vec();
        let inner = &self.inner;
        let e = py.detach(|| inner.expand_batch(&b)).map_err(value_error)?;
        let shape_error = |e: numpy::ndarray::ShapeError| value_error(format!("internal shape error: {e}"));
        Ok((matrix(py, n, na, e.rewards)?,
            Array3::from_shape_vec((n, na, no), e.probs).map_err(shape_error)?.into_pyarray(py),
            Array4::from_shape_vec((n, na, no, s), e.children).map_err(shape_error)?.into_pyarray(py),
            Array3::from_shape_vec((n, na, no), e.values).map_err(shape_error)?.into_pyarray(py)))
    }
}

/// A validated finite POMDP and its exact Bayes filter (ipomdp-core/src/pomdp.rs).
#[pyclass(module = "ipomdp._core", name = "FinitePOMDP")]
pub(crate) struct PyPOMDP {
    pub(crate) inner: FinitePOMDP,
}

impl PyPOMDP {
    /// Beliefs (B, S) and actions (B,) checked against the model.
    fn batch<'a>(&self, beliefs: &'a PyReadonlyArray2<'_, f64>, actions: &PyReadonlyArray1<'_, i64>)
                 -> PyResult<(&'a [f64], Vec<usize>)> {
        let s = self.inner.num_states;
        let b = beliefs.as_slice().map_err(|_| value_error("beliefs must be a C-contiguous float64 array".into()))?;
        let a = indices(actions, self.inner.num_actions, "action")?;
        if beliefs.shape() != [a.len(), s] {
            return Err(value_error(format!("beliefs must have shape ({}, {s}), got {:?}", a.len(), beliefs.shape())));
        }
        Ok((b, a))
    }
}

#[pymethods]
impl PyPOMDP {
    #[new]
    fn new(transition: PyReadonlyArrayDyn<'_, f64>, observation: PyReadonlyArrayDyn<'_, f64>,
           reward: PyReadonlyArrayDyn<'_, f64>, initial_belief: PyReadonlyArrayDyn<'_, f64>, discount: f64,
           num_actions: usize, num_states: usize, num_observations: usize) -> PyResult<Self> {
        let (a, s, o) = (num_actions, num_states, num_observations);
        let t = shaped(&transition, &[a, s, s], "transition")?.to_vec();
        let z = shaped(&observation, &[a, s, o], "observation")?.to_vec();
        let r = shaped(&reward, &[a, s], "reward")?.to_vec();
        let b = shaped(&initial_belief, &[s], "initial_belief")?.to_vec();
        Ok(PyPOMDP { inner: FinitePOMDP::new(a, s, o, t, z, r, b, discount).map_err(value_error)? })
    }

    /// b^a (B, S).
    fn predict_state<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>,
                          actions: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (b, a) = self.batch(&beliefs, &actions)?;
        let s = self.inner.num_states;
        let mut out = vec![0.0; b.len()];
        for (i, &ai) in a.iter().enumerate() { self.inner.predict(&b[i * s..(i + 1) * s], ai, &mut out[i * s..(i + 1) * s]); }
        matrix(py, a.len(), s, out)
    }

    /// P(o | b, a) (B, O).
    fn observation_distribution<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>,
                                     actions: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (b, a) = self.batch(&beliefs, &actions)?;
        let (s, no) = (self.inner.num_states, self.inner.num_observations);
        let (mut pred, mut out) = (vec![0.0; s], vec![0.0; a.len() * no]);
        for (i, &ai) in a.iter().enumerate() {
            self.inner.predict(&b[i * s..(i + 1) * s], ai, &mut pred);
            self.inner.observation_distribution(&pred, ai, &mut out[i * no..(i + 1) * no]);
        }
        matrix(py, a.len(), no, out)
    }

    /// tau(b, a, o) (B, S); an observation of probability 0 raises.
    fn belief_update<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>,
                          actions: PyReadonlyArray1<'py, i64>, observations: PyReadonlyArray1<'py, i64>)
                          -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (b, a) = self.batch(&beliefs, &actions)?;
        let o = indices(&observations, self.inner.num_observations, "observation")?;
        if o.len() != a.len() { return Err(value_error("actions and observations differ in length".into())); }
        let s = self.inner.num_states;
        let (mut pred, mut out) = (vec![0.0; s], vec![0.0; b.len()]);
        for i in 0..a.len() {
            self.inner.predict(&b[i * s..(i + 1) * s], a[i], &mut pred);
            self.inner.update(&pred, a[i], o[i], &mut out[i * s..(i + 1) * s]).map_err(value_error)?;
        }
        matrix(py, a.len(), s, out)
    }
}

/// The canonical Tiger tables (ipomdp-core/src/tiger.rs): transition, observation, reward, initial_belief, discount.
#[pyfunction]
fn tiger_tables<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let t = build_tiger();
    let (a, s, o) = (t.num_actions, t.num_states, t.num_observations);
    let d = PyDict::new(py);
    d.set_item("transition", Array3::from_shape_vec((a, s, s), t.transition).map_err(|e| value_error(e.to_string()))?
        .into_pyarray(py))?;
    d.set_item("observation", Array3::from_shape_vec((a, s, o), t.observation)
        .map_err(|e| value_error(e.to_string()))?.into_pyarray(py))?;
    d.set_item("reward", matrix(py, a, s, t.reward)?)?;
    d.set_item("initial_belief", t.initial_belief.into_pyarray(py))?;
    d.set_item("discount", t.discount)?;
    Ok(d)
}

/// B episodes of a finite POMDP in lock-step, one keyed stream per row (ipomdp-core/src/env.rs).
#[pyclass(module = "ipomdp._core", name = "BatchedEnv")]
struct PyEnv {
    inner: BatchedEnv,
}

#[pymethods]
impl PyEnv {
    #[new]
    fn new(model: PyRef<'_, PyPOMDP>, batch_size: usize, max_steps: u32, seed: u64) -> PyResult<Self> {
        Ok(PyEnv { inner: BatchedEnv::new(model.inner.clone(), batch_size, max_steps, seed).map_err(value_error)? })
    }

    fn reset_rows(&mut self, mask: PyReadonlyArray1<'_, bool>) -> PyResult<()> {
        let m = mask.as_slice().map_err(|_| value_error("mask must be a contiguous bool array".into()))?;
        self.inner.reset_rows(m).map_err(value_error)
    }

    /// (o_{t+1} int64 (B,), r_t float32 (B,), truncated bool (B,)).
    fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i64>)
                 -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<bool>>)> {
        let a = indices(&actions, self.inner.model.num_actions, "action")?;
        let out = self.inner.step(&a).map_err(value_error)?;
        Ok((out.observations.into_iter().map(|o| o as i64).collect::<Vec<_>>().into_pyarray(py),
            out.rewards.into_iter().map(|r| r as f32).collect::<Vec<_>>().into_pyarray(py),
            out.truncated.into_pyarray(py)))
    }

    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.state.iter().map(|&s| s as i64).collect::<Vec<_>>().into_pyarray(py)
    }

    fn elapsed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.elapsed.iter().map(|&e| e as i64).collect::<Vec<_>>().into_pyarray(py)
    }

    /// The rows' generator states (B, 4) uint64.
    fn rng_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>> {
        let flat: Vec<u64> = self.inner.rng_states().into_iter().flatten().collect();
        Array2::from_shape_vec((self.inner.batch_size(), 4), flat).map(|a| a.into_pyarray(py))
            .map_err(|e| value_error(e.to_string()))
    }

    fn restore(&mut self, rngs: PyReadonlyArray2<'_, u64>, state: PyReadonlyArray1<'_, i64>,
               elapsed: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let r = rngs.as_array();
        if r.shape() != [self.inner.batch_size(), 4] {
            return Err(value_error(format!("rngs must be ({}, 4), got {:?}", self.inner.batch_size(), r.shape())));
        }
        let rows = r.rows().into_iter().map(|row| [row[0], row[1], row[2], row[3]]).collect();
        let s = indices(&state, self.inner.model.num_states, "state")?.into_iter().map(|v| v as u32).collect();
        let e = indices(&elapsed, self.inner.max_steps as usize + 1, "elapsed")?.into_iter().map(|v| v as u32)
            .collect();
        self.inner.restore(rows, s, e).map_err(value_error)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TreeSearch>()?;
    m.add_class::<WumpusExactPlanner>()?;
    m.add_class::<WumpusSim>()?;
    m.add_class::<PyPOMDP>()?;
    m.add_class::<PyExactBeliefModel>()?;
    m.add_class::<PyEnv>()?;
    m.add_function(wrap_pyfunction!(tiger_tables, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_layouts, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_step, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_full_information_values, m)?)?;
    bounds::register(m)?;
    ba_pomcp::register(m)?;
    wumpus_belief::register(m)?;
    Ok(())
}
