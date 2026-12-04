// ABSOLUTE PATH: rust/ipomdp-py/src/bounds.rs
// ==============================================================================
// PYTHON BINDINGS OF THE SOLVER, THE BOUNDS, THE POLICY GRAPHS AND THE INTERACTIVE FOLDS (MIGRATION PHASE 4)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Conversions only, as in lib.rs: alpha-vector sets cross as (vectors (K, S) float64, actions (K,) int64); policy
//    graphs as a validated PolicyGraph class built from (psi (N, A), eta (N, A, O, N), initial law (N,)); results as
//    numpy arrays, tuples and dicts. Every algorithm is in rust/ipomdp-core (solver, hsvi, relaxation, policy_graph,
//    interactive).
// 2. Inputs are copied into owned vectors before the GIL is released (the solves run for seconds to hours), so no
//    borrowed numpy buffer is read while Python runs.
// 3. Hsvi is a stateful class: bounds.py drives its trials, checkpoints (state() / restore()) and progress reports,
//    so the checkpoint file format and the trial loop of bounds.py, section 7, stay where they were.
// ==============================================================================

use ipomdp_core::hsvi::{Hsvi, HsviState};
use ipomdp_core::interactive::{self as ia, AgentView};
use ipomdp_core::policy_graph::{self as pg, PolicyGraph};
use ipomdp_core::relaxation;
use ipomdp_core::solver::{self, AlphaSet, SeedBeliefs};
use numpy::ndarray::{Array2, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
            PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::{matrix, value_error, PyPOMDP};

fn slice2<'a>(array: &'a PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<(usize, usize, &'a [f64])> {
    let shape = array.shape();
    let data = array.as_slice().map_err(|_| value_error(format!("{name} must be a C-contiguous float64 array")))?;
    Ok((shape[0], shape[1], data))
}

fn slice1<'a>(array: &'a PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a contiguous float64 array")))
}

fn ints(array: &PyReadonlyArray1<'_, i64>, name: &str) -> PyResult<Vec<usize>> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a contiguous int64 array")))?.iter()
        .map(|&v| usize::try_from(v).map_err(|_| value_error(format!("{name} values must be >= 0, got {v}"))))
        .collect()
}

/// The seed beliefs of every prune (solver.rs, section 2b), (n, S) float64.
fn seed_beliefs(seeds: &PyReadonlyArray2<'_, f64>) -> PyResult<SeedBeliefs> {
    let (_, s, data) = slice2(seeds, "seeds")?;
    SeedBeliefs::new(s, data.to_vec()).map_err(value_error)
}

fn alpha_set(vectors: &PyReadonlyArray2<'_, f64>, actions: &PyReadonlyArray1<'_, i64>) -> PyResult<AlphaSet> {
    let (k, s, data) = slice2(vectors, "vectors")?;
    let tags = ints(actions, "actions")?;
    if tags.len() != k {
        return Err(value_error(format!("{k} vectors but {} actions", tags.len())));
    }
    AlphaSet::new(s, data.to_vec(), tags).map_err(value_error)
}

type SetArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>);

fn set_arrays<'py>(py: Python<'py>, set: AlphaSet) -> PyResult<SetArrays<'py>> {
    let k = set.len();
    let actions: Vec<i64> = set.actions.iter().map(|&a| a as i64).collect();
    Ok((matrix(py, k, set.num_states, set.vectors)?, actions.into_pyarray(py)))
}

fn usize_array<'py>(py: Python<'py>, values: &[usize]) -> Bound<'py, PyArray1<i64>> {
    values.iter().map(|&v| v as i64).collect::<Vec<i64>>().into_pyarray(py)
}

// ---------------------------------------------------------------------------------------------- solver.rs

/// The epsilon-pruned subset (solver.rs, section 2), in input order.
#[pyfunction]
pub fn prune<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>, actions: PyReadonlyArray1<'py, i64>,
                  epsilon: f64, seeds: PyReadonlyArray2<'py, f64>) -> PyResult<SetArrays<'py>> {
    let set = alpha_set(&vectors, &actions)?;
    let seeds = seed_beliefs(&seeds)?;
    let kept = py.detach(|| solver::prune(&set, epsilon, &seeds)).map_err(value_error)?;
    set_arrays(py, kept)
}

/// The witness LP of a candidate against a set: (lower, upper, belief) (lp.rs, section 3).
#[pyfunction]
pub fn witness<'py>(py: Python<'py>, candidate: PyReadonlyArray1<'py, f64>, envelope: PyReadonlyArray2<'py, f64>)
                    -> PyResult<(f64, f64, Bound<'py, PyArray1<f64>>)> {
    let c = slice1(&candidate, "candidate")?.to_vec();
    let (_, s, rows) = slice2(&envelope, "envelope")?;
    if s != c.len() {
        return Err(value_error(format!("the candidate has {} states, the set {s}", c.len())));
    }
    let rows = rows.to_vec();
    let g = py.detach(|| solver::witness(&c, &rows, s)).map_err(value_error)?;
    Ok((g.lower, g.upper, g.belief.into_pyarray(py)))
}

/// The per-action sets of Q (solver.rs, section 1).
#[pyfunction]
pub fn action_value_functions<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, vectors: PyReadonlyArray2<'py, f64>,
                                   actions: PyReadonlyArray1<'py, i64>, epsilon: f64,
                                   seeds: PyReadonlyArray2<'py, f64>) -> PyResult<Vec<SetArrays<'py>>> {
    let set = alpha_set(&vectors, &actions)?;
    let seeds = seed_beliefs(&seeds)?;
    let m = &model.inner;
    let sets = py.detach(|| solver::action_value_functions(m, &set, epsilon, &seeds)).map_err(value_error)?;
    sets.into_iter().map(|q| set_arrays(py, q)).collect()
}

/// One backup Gamma_h -> Gamma_{h+1}.
#[pyfunction]
pub fn backup<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, vectors: PyReadonlyArray2<'py, f64>,
                   actions: PyReadonlyArray1<'py, i64>, epsilon: f64, seeds: PyReadonlyArray2<'py, f64>)
                   -> PyResult<SetArrays<'py>> {
    let set = alpha_set(&vectors, &actions)?;
    let seeds = seed_beliefs(&seeds)?;
    let m = &model.inner;
    let next = py.detach(|| solver::backup(m, &set, epsilon, &seeds)).map_err(value_error)?;
    set_arrays(py, next)
}

/// [Gamma_1, ..., Gamma_horizon]; `discount` replaces the model's for this finite-horizon sum (1 allowed).
#[pyfunction]
pub fn solve_finite_horizon<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, horizon: usize, discount: f64,
                                 seeds: PyReadonlyArray2<'py, f64>) -> PyResult<Vec<SetArrays<'py>>> {
    let m = solver::finite_horizon_model(&model.inner, discount).map_err(value_error)?;
    let seeds = seed_beliefs(&seeds)?;
    let sets = py.detach(|| solver::solve_finite_horizon(&m, horizon, &seeds)).map_err(value_error)?;
    sets.into_iter().map(|g| set_arrays(py, g)).collect()
}

/// (vectors, actions, iterations, error bound) of value iteration to a certified tolerance (solver.rs, section 3).
#[pyfunction]
pub fn solve_infinite_horizon<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, tolerance: f64, prune_epsilon: f64,
                                   max_iterations: usize, seeds: PyReadonlyArray2<'py, f64>)
                                   -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>, usize, f64)> {
    let m = &model.inner;
    let seeds = seed_beliefs(&seeds)?;
    let solution = py.detach(|| solver::solve_infinite_horizon(m, tolerance, prune_epsilon, max_iterations, &seeds))
        .map_err(value_error)?;
    let (v, a) = set_arrays(py, solution.value_function)?;
    Ok((v, a, solution.iterations, solution.error_bound))
}

/// Exact || V_first - V_second ||_inf (the LPs' upper bounds).
#[pyfunction]
pub fn sup_norm_distance(py: Python<'_>, first: PyReadonlyArray2<'_, f64>, second: PyReadonlyArray2<'_, f64>)
                         -> PyResult<f64> {
    let (k1, s1, d1) = slice2(&first, "first")?;
    let (k2, s2, d2) = slice2(&second, "second")?;
    if s1 != s2 {
        return Err(value_error(format!("the sets have {s1} and {s2} states")));
    }
    let a = AlphaSet::new(s1, d1.to_vec(), vec![0; k1]).map_err(value_error)?;
    let b = AlphaSet::new(s2, d2.to_vec(), vec![0; k2]).map_err(value_error)?;
    py.detach(|| solver::sup_norm_distance(&a, &b)).map_err(value_error)
}

/// (V(b), first maximiser) at every belief (B, S) (solver.rs, section 4).
#[pyfunction]
pub fn best_vectors<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>, beliefs: PyReadonlyArray2<'py, f64>)
                         -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let (_, s, v) = slice2(&vectors, "vectors")?;
    let (_, sb, b) = slice2(&beliefs, "beliefs")?;
    if s != sb {
        return Err(value_error(format!("the vectors have {s} states, the beliefs {sb}")));
    }
    let (values, best) = py.detach(|| solver::best_vectors(v, s, b)).map_err(value_error)?;
    Ok((values.into_pyarray(py), usize_array(py, &best)))
}

/// The value and the first maximiser of every set (each (K_g, S)) at every belief (B, S), in one pass over all their
/// vectors: (B, G) values and (B, G) maximisers, each an index into its own set (solver.rs, section 4).
#[pyfunction]
pub fn best_in_sets<'py>(py: Python<'py>, sets: Vec<PyReadonlyArray2<'py, f64>>, beliefs: PyReadonlyArray2<'py, f64>)
                         -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>)> {
    let (rows, s, b) = slice2(&beliefs, "beliefs")?;
    let mut slices = Vec::with_capacity(sets.len());
    for (g, set) in sets.iter().enumerate() {
        let (_, sg, data) = slice2(set, &format!("set {g}"))?;
        if sg != s {
            return Err(value_error(format!("set {g} has {sg} states, the beliefs {s}")));
        }
        slices.push(data);
    }
    let groups = slices.len();
    let (values, best) = py.detach(|| solver::best_in_sets(&slices, s, b)).map_err(value_error)?;
    let values = Array2::from_shape_vec((rows, groups), values).map_err(|e| value_error(e.to_string()))?;
    let best = Array2::from_shape_vec((rows, groups), best.into_iter().map(|k| k as i64).collect())
        .map_err(|e| value_error(e.to_string()))?;
    Ok((values.into_pyarray(py), best.into_pyarray(py)))
}

// ---------------------------------------------------------------------------------------------- hsvi.rs

/// The fast informed bound's corner values (hsvi.rs, section 3).
#[pyfunction]
pub fn fast_informed_bound<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = &model.inner;
    Ok(py.detach(|| ipomdp_core::hsvi::fast_informed_bound(m)).map_err(value_error)?.into_pyarray(py))
}

/// One HSVI search (ipomdp-core/src/hsvi.rs); bounds.py drives the trials.
#[pyclass(module = "ipomdp._core", name = "Hsvi")]
pub struct PyHsvi {
    inner: Hsvi,
}

#[pymethods]
impl PyHsvi {
    #[new]
    #[pyo3(signature = (model, epsilon, corners=None, point_beliefs=None, point_values=None))]
    fn new(py: Python<'_>, model: PyRef<'_, PyPOMDP>, epsilon: f64, corners: Option<PyReadonlyArray1<'_, f64>>,
           point_beliefs: Option<PyReadonlyArray2<'_, f64>>, point_values: Option<PyReadonlyArray1<'_, f64>>)
           -> PyResult<Self> {
        let corners = corners.as_ref().map(|c| slice1(c, "corners").map(|x| x.to_vec())).transpose()?;
        let points = match (&point_beliefs, &point_values) {
            (Some(b), Some(v)) => Some((slice2(b, "point_beliefs")?.2.to_vec(), slice1(v, "point_values")?.to_vec())),
            (None, None) => None,
            _ => return Err(value_error("seed points need both their beliefs and their values".into())),
        };
        let m = &model.inner;
        let inner = py.detach(|| Hsvi::new(m, epsilon, corners.as_deref(),
                                           points.as_ref().map(|(b, v)| (b.as_slice(), v.as_slice()))))
            .map_err(value_error)?;
        Ok(PyHsvi { inner })
    }

    /// One trial from b0 toward width `epsilon` (hsvi.rs, section 4).
    fn trial(&mut self, py: Python<'_>, epsilon: f64) {
        let inner = &mut self.inner;
        py.detach(|| inner.trial(epsilon));
    }

    fn back_up_corners(&mut self, py: Python<'_>) {
        let inner = &mut self.inner;
        py.detach(|| inner.back_up_corners());
    }

    /// (L(b0), U(b0)).
    fn bounds(&self) -> (f64, f64) {
        self.inner.bounds_at_initial_belief()
    }

    fn initial_node(&self) -> usize {
        self.inner.initial_node()
    }

    fn max_depth(&self) -> i64 {
        self.inner.max_depth()
    }

    fn num_vectors(&self) -> usize {
        self.inner.state().actions.len()
    }

    fn num_points(&self) -> usize {
        self.inner.state().values.len()
    }

    /// L at beliefs (n, S).
    fn lower<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (_, s, b) = slice2(&beliefs, "beliefs")?;
        if s != self.inner.num_states {
            return Err(value_error(format!("beliefs must have {} states", self.inner.num_states)));
        }
        let queries: Vec<&[f64]> = b.chunks(s).collect();
        Ok(self.inner.lower(&queries).into_pyarray(py))
    }

    /// U at beliefs (n, S).
    fn upper<'py>(&self, py: Python<'py>, beliefs: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (_, s, b) = slice2(&beliefs, "beliefs")?;
        if s != self.inner.num_states {
            return Err(value_error(format!("beliefs must have {} states", self.inner.num_states)));
        }
        let queries: Vec<&[f64]> = b.chunks(s).collect();
        Ok(self.inner.upper(&queries).into_pyarray(py))
    }

    /// Every mutable array (hsvi.rs, section 7).
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.state();
        let (s, z) = (self.inner.num_states, self.inner.num_observations);
        let d = PyDict::new(py);
        d.set_item("vectors", matrix(py, st.actions.len(), s, st.vectors.clone())?)?;
        d.set_item("actions", usize_array(py, &st.actions))?;
        let successors: Vec<i64> = st.successors.iter().map(|&n| n as i64).collect();
        d.set_item("successors", Array2::from_shape_vec((st.actions.len(), z), successors)
            .map_err(|e| value_error(format!("internal shape error: {e}")))?.into_pyarray(py))?;
        d.set_item("points", matrix(py, st.values.len(), s, st.points.clone())?)?;
        d.set_item("inverse", matrix(py, st.values.len(), s, st.inverse.clone())?)?;
        d.set_item("excess", st.excess.clone().into_pyarray(py))?;
        d.set_item("values", st.values.clone().into_pyarray(py))?;
        d.set_item("corner", st.corner.clone().into_pyarray(py))?;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore(&mut self, vectors: PyReadonlyArray2<'_, f64>, actions: PyReadonlyArray1<'_, i64>,
               successors: PyReadonlyArray2<'_, i64>, points: PyReadonlyArray2<'_, f64>,
               inverse: PyReadonlyArray2<'_, f64>, excess: PyReadonlyArray1<'_, f64>, values: PyReadonlyArray1<'_, f64>,
               corner: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let successors: Vec<usize> = successors.as_slice()
            .map_err(|_| value_error("successors must be a C-contiguous int64 array".into()))?.iter()
            .map(|&v| usize::try_from(v).map_err(|_| value_error(format!("a successor is negative: {v}"))))
            .collect::<PyResult<_>>()?;
        let state = HsviState {
            vectors: slice2(&vectors, "vectors")?.2.to_vec(),
            actions: ints(&actions, "actions")?,
            successors,
            points: slice2(&points, "points")?.2.to_vec(),
            inverse: slice2(&inverse, "inverse")?.2.to_vec(),
            excess: slice1(&excess, "excess")?.to_vec(),
            values: slice1(&values, "values")?.to_vec(),
            corner: slice1(&corner, "corner")?.to_vec(),
        };
        self.inner.restore(state).map_err(value_error)
    }
}

// ---------------------------------------------------------------------------------------------- relaxation.rs

/// Histories (X, memory + 1) reachable from the roots' supports (relaxation.rs, section 1).
#[pyfunction]
pub fn relaxation_histories<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, starts: PyReadonlyArray2<'py, f64>,
                                 memory: usize) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let (_, _, b) = slice2(&starts, "starts")?;
    let rows = relaxation::relaxation_histories(&model.inner, b, memory).map_err(value_error)?;
    let flat: Vec<i64> = rows.iter().map(|&c| c as i64).collect();
    Ok(Array2::from_shape_vec((flat.len() / (memory + 1), memory + 1), flat)
        .map_err(|e| value_error(format!("internal shape error: {e}")))?.into_pyarray(py))
}

/// The relaxed bound (relaxation.rs): dict upper, root_values, beliefs (K, S), values (K,), merge_slack.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn revealed_upper_bound<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, histories: PyReadonlyArray2<'py, i64>,
                                 labels: PyReadonlyArray2<'py, i64>, starts: PyReadonlyArray2<'py, f64>,
                                 rounding: f64, max_beliefs: usize) -> PyResult<Bound<'py, PyDict>> {
    let width = histories.shape()[1];
    if width < 2 {
        return Err(value_error("histories need memory + 1 >= 2 columns".into()));
    }
    let rows: Vec<usize> = histories.as_slice().map_err(|_| value_error("histories must be contiguous int64".into()))?
        .iter().map(|&c| usize::try_from(c).map_err(|_| value_error(format!("a history holds state {c}"))))
        .collect::<PyResult<_>>()?;
    let labels: Vec<i64> = labels.as_slice().map_err(|_| value_error("labels must be contiguous int64".into()))?
        .to_vec();
    let starts = slice2(&starts, "starts")?.2.to_vec();
    let m = &model.inner;
    let bound = py.detach(|| relaxation::revealed_upper_bound(m, &rows, width - 1, &labels, &starts, rounding,
                                                              max_beliefs)).map_err(value_error)?;
    let k = bound.values.len();
    let d = PyDict::new(py);
    d.set_item("upper", bound.upper)?;
    d.set_item("root_values", bound.root_values.into_pyarray(py))?;
    d.set_item("beliefs", matrix(py, k, model.inner.num_states, bound.beliefs)?)?;
    d.set_item("values", bound.values.into_pyarray(py))?;
    d.set_item("merge_slack", bound.merge_slack)?;
    Ok(d)
}

// ---------------------------------------------------------------------------------------------- policy_graph.rs

/// A validated finite-state controller (policy_graph.rs).
#[pyclass(module = "ipomdp._core", name = "PolicyGraph")]
pub struct PyPolicyGraph {
    pub(crate) inner: PolicyGraph,
}

#[pymethods]
impl PyPolicyGraph {
    #[new]
    fn new(action_law: PyReadonlyArray2<'_, f64>, successor_law: PyReadonlyArrayDyn<'_, f64>,
           initial_law: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let (n, a, psi) = slice2(&action_law, "action_law")?;
        let shape = successor_law.shape();
        if shape.len() != 4 || shape[0] != n || shape[1] != a || shape[3] != n {
            return Err(value_error(format!("successor_law must be (N, A, O, N) with N={n}, A={a}; got {shape:?}")));
        }
        let eta = successor_law.as_slice()
            .map_err(|_| value_error("successor_law must be a C-contiguous float64 array".into()))?;
        let init = slice1(&initial_law, "initial_law")?;
        Ok(PyPolicyGraph { inner: PolicyGraph::new(n, a, shape[2], psi.to_vec(), eta.to_vec(), init.to_vec())
            .map_err(value_error)? })
    }
}

fn graph_dict<'py>(py: Python<'py>, graph: PolicyGraph, names: Option<Vec<String>>) -> PyResult<Bound<'py, PyDict>> {
    let (n, a, o) = (graph.num_nodes, graph.num_actions, graph.num_observations);
    let d = PyDict::new(py);
    d.set_item("action_law", matrix(py, n, a, graph.action_law)?)?;
    d.set_item("successor_law", Array4::from_shape_vec((n, a, o, n), graph.successor_law)
        .map_err(|e| value_error(format!("internal shape error: {e}")))?.into_pyarray(py))?;
    d.set_item("initial_law", graph.initial_law.into_pyarray(py))?;
    if let Some(names) = names {
        d.set_item("names", PyList::new(py, names)?)?;
    }
    Ok(d)
}

/// The exact value V (N, S) of a controller in a model.
#[pyfunction]
pub fn evaluate<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, graph: PyRef<'py, PyPolicyGraph>)
                     -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (m, g) = (&model.inner, &graph.inner);
    let values = py.detach(|| pg::evaluate(m, g)).map_err(value_error)?;
    matrix(py, g.num_nodes, m.num_states, values)
}

#[pyfunction]
pub fn envelope<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>, actions: PyReadonlyArray1<'py, i64>)
                     -> PyResult<SetArrays<'py>> {
    let set = alpha_set(&vectors, &actions)?;
    let kept = py.detach(|| pg::envelope(&set)).map_err(value_error)?;
    set_arrays(py, kept)
}

#[pyfunction]
pub fn witnesses<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (k, s, v) = slice2(&vectors, "vectors")?;
    let v = v.to_vec();
    let beliefs = py.detach(|| pg::witnesses(&v, s)).map_err(value_error)?;
    matrix(py, k, s, beliefs.concat())
}

#[pyfunction]
pub fn maximisers(vectors: PyReadonlyArray2<'_, f64>, belief: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<usize>> {
    let (_, s, v) = slice2(&vectors, "vectors")?;
    let b = slice1(&belief, "belief")?;
    if b.len() != s {
        return Err(value_error(format!("the belief has {} states, the vectors {s}", b.len())));
    }
    Ok(pg::maximisers(v, s, b))
}

/// The plan tree behind [Gamma_1, ..., Gamma_H] (sets as (vectors, actions) pairs); `discount` as in
/// solve_finite_horizon.
#[pyfunction]
pub fn plan_graph<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>,
                       value_functions: Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i64>)>, discount: f64)
                       -> PyResult<Bound<'py, PyDict>> {
    let sets: Vec<AlphaSet> = value_functions.iter().map(|(v, a)| alpha_set(v, a)).collect::<PyResult<_>>()?;
    let m = solver::finite_horizon_model(&model.inner, discount).map_err(value_error)?;
    let (graph, names) = py.detach(|| pg::plan_graph(&m, &sets)).map_err(value_error)?;
    graph_dict(py, graph, Some(names))
}

#[pyfunction]
pub fn stationary_graph<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>, vectors: PyReadonlyArray2<'py, f64>,
                             actions: PyReadonlyArray1<'py, i64>, prune_epsilon: f64, seeds: PyReadonlyArray2<'py, f64>)
                             -> PyResult<Bound<'py, PyDict>> {
    let set = alpha_set(&vectors, &actions)?;
    let seeds = seed_beliefs(&seeds)?;
    let m = &model.inner;
    let graph = py.detach(|| pg::stationary_graph(m, &set, prune_epsilon, &seeds)).map_err(value_error)?;
    graph_dict(py, graph, None)
}

#[pyfunction]
pub fn node_law_on_beliefs<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>, beliefs: PyReadonlyArray2<'py, f64>,
                                weights: PyReadonlyArray1<'py, f64>, offset: usize, size: usize)
                                -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (_, s, v) = slice2(&vectors, "vectors")?;
    let (_, sb, b) = slice2(&beliefs, "beliefs")?;
    if sb != s {
        return Err(value_error(format!("the beliefs have {sb} states, the vectors {s}")));
    }
    let law = pg::node_law_on_beliefs(v, s, b, slice1(&weights, "weights")?, offset, size).map_err(value_error)?;
    Ok(law.into_pyarray(py))
}

#[pyfunction]
pub fn node_law_on_segment<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>, start: PyReadonlyArray1<'py, f64>,
                                end: PyReadonlyArray1<'py, f64>, offset: usize, size: usize)
                                -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (_, s, v) = slice2(&vectors, "vectors")?;
    let (a, b) = (slice1(&start, "start")?, slice1(&end, "end")?);
    if a.len() != s || b.len() != s {
        return Err(value_error(format!("the segment's ends must have {s} states")));
    }
    Ok(pg::node_law_on_segment(v, s, a, b, offset, size).map_err(value_error)?.into_pyarray(py))
}

#[pyfunction]
pub fn segment_breakpoints(vectors: PyReadonlyArray2<'_, f64>, start: PyReadonlyArray1<'_, f64>,
                           end: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<(f64, usize)>> {
    let (_, s, v) = slice2(&vectors, "vectors")?;
    let (a, b) = (slice1(&start, "start")?, slice1(&end, "end")?);
    if a.len() != s || b.len() != s {
        return Err(value_error(format!("the segment's ends must have {s} states")));
    }
    Ok(pg::segment_breakpoints(v, s, a, b))
}

// ---------------------------------------------------------------------------------------------- interactive.rs

/// Table 1 of Gmytrasiewicz & Doshi (2005): transition (A, A, S, S), observation (2, A, A, S, O), reward (2, A, A, S),
/// initial_state (S,).
#[pyfunction]
pub fn multiagent_tiger_tables<'py>(py: Python<'py>, discount: f64) -> PyResult<Bound<'py, PyDict>> {
    let m = ia::build_multiagent_tiger(discount).map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("transition", m.transition.into_pyarray(py))?;
    d.set_item("observation", m.observation.into_pyarray(py))?;
    d.set_item("reward", m.reward.into_pyarray(py))?;
    d.set_item("initial_state", m.initial_state.into_pyarray(py))?;
    Ok(d)
}

/// The validation of a two-agent model (interactive.rs): raises ValueError on a bad table.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn check_two_agent_model(transition: PyReadonlyArrayDyn<'_, f64>, observation: PyReadonlyArrayDyn<'_, f64>,
                             reward: PyReadonlyArrayDyn<'_, f64>, initial_state: PyReadonlyArrayDyn<'_, f64>,
                             discount: f64, num_states: usize, num_actions: usize, num_observations: usize)
                             -> PyResult<()> {
    let (s, a, o) = (num_states, num_actions, num_observations);
    let t = crate::shaped(&transition, &[a, a, s, s], "transition")?.to_vec();
    let z = crate::shaped(&observation, &[2, a, a, s, o], "observation")?.to_vec();
    let r = crate::shaped(&reward, &[2, a, a, s], "reward")?.to_vec();
    let b = crate::shaped(&initial_state, &[s], "initial_state")?.to_vec();
    ia::TwoAgentModel::new(s, a, o, t, z, r, b, discount).map(|_| ()).map_err(value_error)
}

fn agent_view(transition: &PyReadonlyArrayDyn<'_, f64>, own_observation: &PyReadonlyArrayDyn<'_, f64>,
              other_observation: &PyReadonlyArrayDyn<'_, f64>, own_reward: &PyReadonlyArrayDyn<'_, f64>,
              initial_state: &PyReadonlyArray1<'_, f64>, discount: f64) -> PyResult<AgentView> {
    let shape = transition.shape();
    let observation_shape = own_observation.shape();
    if shape.len() != 4 || observation_shape.len() != 4 {
        return Err(value_error("a view's transition and observations are (A, A, S, .) arrays".into()));
    }
    let (a, s, o) = (shape[0], shape[2], observation_shape[3]);
    Ok(AgentView {
        num_states: s, num_actions: a, num_observations: o,
        transition: crate::shaped(transition, &[a, a, s, s], "transition")?.to_vec(),
        own_observation: crate::shaped(own_observation, &[a, a, s, o], "own_observation")?.to_vec(),
        other_observation: crate::shaped(other_observation, &[a, a, s, o], "other_observation")?.to_vec(),
        own_reward: crate::shaped(own_reward, &[a, a, s], "own_reward")?.to_vec(),
        initial_state: slice1(initial_state, "initial_state")?.to_vec(),
        discount,
    })
}

/// The level-0 noise model's tables: dict transition, observation, reward, initial_belief.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn noise_model<'py>(py: Python<'py>, transition: PyReadonlyArrayDyn<'py, f64>,
                        own_observation: PyReadonlyArrayDyn<'py, f64>, other_observation: PyReadonlyArrayDyn<'py, f64>,
                        own_reward: PyReadonlyArrayDyn<'py, f64>, initial_state: PyReadonlyArray1<'py, f64>,
                        discount: f64, noise: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
    let view = agent_view(&transition, &own_observation, &other_observation, &own_reward, &initial_state, discount)?;
    let m = ia::noise_model(&view, &noise).map_err(value_error)?;
    pomdp_dict(py, m)
}

fn pomdp_dict<'py>(py: Python<'py>, m: ipomdp_core::pomdp::FinitePOMDP) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("transition", m.transition.into_pyarray(py))?;
    d.set_item("observation", m.observation.into_pyarray(py))?;
    d.set_item("reward", m.reward.into_pyarray(py))?;
    d.set_item("initial_belief", m.initial_belief.into_pyarray(py))?;
    d.set_item("num_states", m.num_states)?;
    Ok(d)
}

/// (group of every observation (O,), merged observation table (A * S * G,) flat, G).
#[pyfunction]
pub fn lump_observations<'py>(py: Python<'py>, model: PyRef<'py, PyPOMDP>)
                              -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, usize)> {
    let (group, merged) = ia::lump_observations(&model.inner);
    let groups = group.iter().max().map_or(0, |g| g + 1);
    Ok((usize_array(py, &group), merged.into_pyarray(py), groups))
}

/// The fold over the reachable interactive states: the POMDP's tables plus physical_state, other_node and
/// other_previous_action (int64, (IS,)).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fold<'py>(py: Python<'py>, transition: PyReadonlyArrayDyn<'py, f64>, own_observation: PyReadonlyArrayDyn<'py, f64>,
                 other_observation: PyReadonlyArrayDyn<'py, f64>, own_reward: PyReadonlyArrayDyn<'py, f64>,
                 initial_state: PyReadonlyArray1<'py, f64>, discount: f64, other: PyRef<'py, PyPolicyGraph>,
                 initial_previous_action: usize) -> PyResult<Bound<'py, PyDict>> {
    let view = agent_view(&transition, &own_observation, &other_observation, &own_reward, &initial_state, discount)?;
    let graph = &other.inner;
    let folded = py.detach(|| ia::fold(&view, graph, initial_previous_action)).map_err(value_error)?;
    let d = pomdp_dict(py, folded.pomdp)?;
    d.set_item("physical_state", usize_array(py, &folded.physical_state))?;
    d.set_item("other_node", usize_array(py, &folded.other_node))?;
    d.set_item("other_previous_action", usize_array(py, &folded.other_previous_action))?;
    Ok(d)
}

/// A member of the declared growl-counter family: dict action_law, successor_law, initial_law, names.
#[pyfunction]
pub fn growl_counter<'py>(py: Python<'py>, threshold: i64, creak_rule: &str) -> PyResult<Bound<'py, PyDict>> {
    let (graph, names) = ia::growl_counter(threshold, creak_rule).map_err(value_error)?;
    graph_dict(py, graph, Some(names))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHsvi>()?;
    m.add_class::<PyPolicyGraph>()?;
    for f in [wrap_pyfunction!(prune, m)?, wrap_pyfunction!(witness, m)?, wrap_pyfunction!(action_value_functions, m)?,
              wrap_pyfunction!(backup, m)?, wrap_pyfunction!(solve_finite_horizon, m)?,
              wrap_pyfunction!(solve_infinite_horizon, m)?, wrap_pyfunction!(sup_norm_distance, m)?,
              wrap_pyfunction!(best_vectors, m)?, wrap_pyfunction!(best_in_sets, m)?,
              wrap_pyfunction!(fast_informed_bound, m)?,
              wrap_pyfunction!(relaxation_histories, m)?, wrap_pyfunction!(revealed_upper_bound, m)?,
              wrap_pyfunction!(evaluate, m)?, wrap_pyfunction!(envelope, m)?, wrap_pyfunction!(witnesses, m)?,
              wrap_pyfunction!(maximisers, m)?, wrap_pyfunction!(plan_graph, m)?,
              wrap_pyfunction!(stationary_graph, m)?, wrap_pyfunction!(node_law_on_beliefs, m)?,
              wrap_pyfunction!(node_law_on_segment, m)?, wrap_pyfunction!(segment_breakpoints, m)?,
              wrap_pyfunction!(multiagent_tiger_tables, m)?, wrap_pyfunction!(check_two_agent_model, m)?,
              wrap_pyfunction!(noise_model, m)?, wrap_pyfunction!(lump_observations, m)?, wrap_pyfunction!(fold, m)?,
              wrap_pyfunction!(growl_counter, m)?] {
        m.add_function(f)?;
    }
    Ok(())
}
