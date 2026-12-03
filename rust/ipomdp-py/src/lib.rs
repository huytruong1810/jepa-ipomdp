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
// 4. Thread count: the tree's rayon pool takes RAYON_NUM_THREADS from the environment (default: every core). On
//    the shared machine the queue stages set it (runs/week/STAGE_TEMPLATE.sh).
// ==============================================================================

use ipomdp_core::tree::{BatchSearch, NodeExport, TreeConfig};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

fn contiguous<'a>(array: &'a PyReadonlyArrayDyn<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a C-contiguous float64 array")))
}

fn matrix<'py>(py: Python<'py>, rows: usize, cols: usize, data: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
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
        let (rows, cols) = (self.inner.num_roots(), self.inner.cfg.num_actions);
        let d = PyDict::new(py);
        d.set_item("policy", matrix(py, rows, cols, res.policy)?)?;
        d.set_item("visit_counts", matrix(py, rows, cols, res.visit_counts)?)?;
        d.set_item("q_values", matrix(py, rows, cols, res.q_values)?)?;
        d.set_item("mean_depth", res.mean_depth)?;
        d.set_item("max_depth", res.max_depth)?;
        d.set_item("max_pruned_mass", res.max_pruned_mass)?;
        Ok(d)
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TreeSearch>()?;
    Ok(())
}
