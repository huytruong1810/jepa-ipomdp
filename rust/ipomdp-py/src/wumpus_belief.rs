// ABSOLUTE PATH: rust/ipomdp-py/src/wumpus_belief.rs
// ==============================================================================
// PYTHON BINDINGS OF THE EXACT WUMPUS BELIEF AND THE REFERENCE AGENT (MIGRATION PHASE 5)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Conversions only (lib.rs, sections 1-4): the filter, the counts, the mask conversions and the policy are in
//    rust/ipomdp-core/src/wumpus.rs (section 7) and wumpus_reference.rs. Masks cross as (B, L) bool arrays in the
//    layout order of domain/wumpus.py, hunter states as (B, 5) int64 rows (cell, heading, arrow, alive, done),
//    actions and observations as int64; every value is range-checked, so a wrong code raises ValueError.
// 2. Counts cross as int64 and are divided into float64 marginals by domain/wumpus.py (one correctly rounded
//    division per marginal, wumpus.rs section 7).
// 3. The GIL is released while Rust filters, counts or decides; the core runs the games on rayon threads.
// ==============================================================================

use crate::{codes, hunter_from, hunter_row, small, value_error};
use ipomdp_core::wumpus::{self, Counts, Hunter, Mask, WumpusWorld, NUM_CELLS};
use ipomdp_core::wumpus_reference::ReferenceAgents;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The rules only: the discount is never read.
fn rules() -> PyResult<WumpusWorld> {
    WumpusWorld::new(0.5).map_err(value_error)
}

fn shape_error(e: impl std::fmt::Display) -> PyErr {
    value_error(format!("internal shape error: {e}"))
}

/// (B, L) bool rows into masks (read with the GIL held: the rows are numpy memory).
fn masks_from(rows: &PyReadonlyArray2<'_, bool>, num_layouts: usize) -> PyResult<Vec<Mask>> {
    if rows.shape()[1] != num_layouts {
        return Err(value_error(format!("masks must have {num_layouts} columns, got shape {:?}", rows.shape())));
    }
    let flat = rows.as_slice().map_err(|_| value_error("masks must be a C-contiguous bool array".into()))?;
    Mask::from_bool_rows(flat, num_layouts).map_err(value_error)
}

/// Masks into (B, L) bool rows.
fn rows_from<'py>(py: Python<'py>, masks: &[Mask], num_layouts: usize) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let flat = py.detach(|| Mask::to_bool_rows(masks, num_layouts));
    Ok(Array2::from_shape_vec((masks.len(), num_layouts), flat).map_err(shape_error)?.into_pyarray(py))
}

fn hunters_from(rows: &PyReadonlyArray2<'_, i64>, batch: usize) -> PyResult<Vec<Hunter>> {
    let view = rows.as_array();
    if view.shape() != [batch, 5] {
        return Err(value_error(format!("hunters must have shape ({batch}, 5), got {:?}", view.shape())));
    }
    view.rows().into_iter().map(|row| hunter_from(&row.to_vec())).collect()
}

fn hunter_rows(hunters: &[Hunter]) -> Vec<i64> {
    hunters.iter().flat_map(hunter_row).collect()
}

/// (B, T) int64 codes, row-major.
fn code_rows(rows: &PyReadonlyArray2<'_, i64>, bound: i64, name: &str) -> PyResult<Vec<u8>> {
    rows.as_slice().map_err(|_| value_error(format!("{name}s must be a C-contiguous int64 array")))?
        .iter().map(|&v| small(v, bound, name)).collect()
}

/// One count field of every belief, flat (len x 16) int64.
fn count_table(counts: &[Counts], field: impl Fn(&Counts) -> [u32; NUM_CELLS]) -> Vec<i64> {
    let mut out = Vec::with_capacity(counts.len() * NUM_CELLS);
    for c in counts { out.extend(field(c).iter().map(|&v| v as i64)); }
    out
}

/// The uniform prior conditioned on o_0, per game: (B, L) bool.
#[pyfunction]
fn wumpus_initial_masks<'py>(py: Python<'py>, observations: PyReadonlyArray1<'py, i64>)
                             -> PyResult<Bound<'py, PyArray2<bool>>> {
    let world = rules()?;
    let obs = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
    let masks = py.detach(|| world.initial_masks(&obs)).map_err(value_error)?;
    rows_from(py, &masks, world.num_layouts())
}

/// One exact filter step of B games: masks (B, L) bool, hunters (B, 5), actions and observations (B,) int64 ->
/// (masks, hunters).
#[pyfunction]
fn wumpus_filter_masks<'py>(py: Python<'py>, masks: PyReadonlyArray2<'py, bool>, hunters: PyReadonlyArray2<'py, i64>,
                            actions: PyReadonlyArray1<'py, i64>, observations: PyReadonlyArray1<'py, i64>)
                            -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<i64>>)> {
    let world = rules()?;
    let m = masks_from(&masks, world.num_layouts())?;
    let h = hunters_from(&hunters, m.len())?;
    let a = codes(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
    let o = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
    let (next, hunters) = py.detach(|| world.filter_all(&m, &h, &a, &o)).map_err(value_error)?;
    let rows = Array2::from_shape_vec((hunters.len(), 5), hunter_rows(&hunters)).map_err(shape_error)?;
    Ok((rows_from(py, &next, world.num_layouts())?, rows.into_pyarray(py)))
}

/// The layout counts of B beliefs (B, L) bool: (layouts (B,), pit, wumpus, gold (B, 16)), int64.
#[pyfunction]
fn wumpus_mask_counts<'py>(py: Python<'py>, masks: PyReadonlyArray2<'py, bool>)
                           -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<i64>>,
                                        Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<i64>>)> {
    let world = rules()?;
    let m = masks_from(&masks, world.num_layouts())?;
    let counts = py.detach(|| world.counts_all(&m));
    let table = |field: fn(&Counts) -> [u32; NUM_CELLS]| -> PyResult<Bound<'py, PyArray2<i64>>> {
        Ok(Array2::from_shape_vec((counts.len(), NUM_CELLS), count_table(&counts, field)).map_err(shape_error)?
            .into_pyarray(py))
    };
    let layouts: Vec<i64> = counts.iter().map(|c| c.layouts as i64).collect();
    Ok((layouts.into_pyarray(py), table(|c| c.pit)?, table(|c| c.wumpus)?, table(|c| c.gold)?))
}

/// Exact beliefs along recorded episodes: initial observations (B,), actions and observations (B, T) ->
/// {"layouts" (B, T + 1), "pit", "wumpus", "gold" (B, T + 1, 16), "hunters" (B, T + 1, 5)}, int64.
#[pyfunction]
fn wumpus_filter_episodes<'py>(py: Python<'py>, initial: PyReadonlyArray1<'py, i64>, actions: PyReadonlyArray2<'py, i64>,
                               observations: PyReadonlyArray2<'py, i64>) -> PyResult<Bound<'py, PyDict>> {
    let world = rules()?;
    let o0 = codes(&initial, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
    let (batch, steps) = (actions.shape()[0], actions.shape()[1]);
    if batch != o0.len() || observations.shape() != actions.shape() {
        return Err(value_error(format!("need initial observations ({batch},) and actions and observations of one \
                                        shape, got {}, {:?} and {:?}", o0.len(), actions.shape(), observations.shape())));
    }
    let a = code_rows(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
    let o = code_rows(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
    let beliefs = py.detach(|| world.filter_episodes(&o0, &a, &o, steps)).map_err(value_error)?;
    let n = beliefs.steps;
    let cube = |field: fn(&Counts) -> [u32; NUM_CELLS]| -> PyResult<Bound<'py, PyArray3<i64>>> {
        Ok(Array3::from_shape_vec((batch, n, NUM_CELLS), count_table(&beliefs.counts, field)).map_err(shape_error)?
            .into_pyarray(py))
    };
    let layouts: Vec<i64> = beliefs.counts.iter().map(|c| c.layouts as i64).collect();
    let d = PyDict::new(py);
    d.set_item("layouts", Array2::from_shape_vec((batch, n), layouts).map_err(shape_error)?.into_pyarray(py))?;
    d.set_item("pit", cube(|c| c.pit)?)?;
    d.set_item("wumpus", cube(|c| c.wumpus)?)?;
    d.set_item("gold", cube(|c| c.gold)?)?;
    d.set_item("hunters", Array3::from_shape_vec((batch, n, 5), hunter_rows(&beliefs.hunters)).map_err(shape_error)?
        .into_pyarray(py))?;
    Ok(d)
}

/// B games of the exact-belief reference policy (ipomdp-core/src/wumpus_reference.rs).
#[pyclass(name = "WumpusReferenceAgents", module = "ipomdp._core")]
struct PyReferenceAgents {
    inner: ReferenceAgents,
}

#[pymethods]
impl PyReferenceAgents {
    #[new]
    fn new(batch_size: usize, risk_threshold: f64) -> PyResult<Self> {
        Ok(PyReferenceAgents { inner: ReferenceAgents::new(batch_size, risk_threshold).map_err(value_error)? })
    }

    #[getter]
    fn batch_size(&self) -> usize { self.inner.batch_size() }

    #[getter]
    fn risk_threshold(&self) -> f64 { self.inner.risk_threshold() }

    /// New games from their initial observations o_0 (int64, (B,)).
    fn reset(&mut self, py: Python<'_>, observations: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let o = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
        let inner = &mut self.inner;
        py.detach(|| inner.reset(&o)).map_err(value_error)
    }

    /// One exact filter step of every game (int64 actions and observations, (B,)).
    fn update(&mut self, py: Python<'_>, actions: PyReadonlyArray1<'_, i64>, observations: PyReadonlyArray1<'_, i64>)
              -> PyResult<()> {
        let a = codes(&actions, wumpus::NUM_ACTIONS as i64, "action")?;
        let o = codes(&observations, wumpus::NUM_OBSERVATIONS as i64, "observation")?;
        let inner = &mut self.inner;
        py.detach(|| inner.update(&a, &o)).map_err(value_error)
    }

    /// Every game's action, int64 (B,).
    fn act<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let inner = &self.inner;
        let actions = py.detach(|| inner.act()).map_err(value_error)?;
        Ok(actions.into_iter().map(|a| a as i64).collect::<Vec<_>>().into_pyarray(py))
    }

    /// The hunters' states (B, 5) int64.
    fn hunters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let hunters = self.inner.hunters();
        Ok(Array2::from_shape_vec((hunters.len(), 5), hunter_rows(hunters)).map_err(shape_error)?.into_pyarray(py))
    }

    /// The visited cells (B, 16) bool.
    fn visited<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let visited = self.inner.visited();
        let flat: Vec<bool> = visited.iter().flat_map(|&v| (0..NUM_CELLS).map(move |c| (v >> c) & 1 == 1)).collect();
        Ok(Array2::from_shape_vec((visited.len(), NUM_CELLS), flat).map_err(shape_error)?.into_pyarray(py))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReferenceAgents>()?;
    m.add_function(wrap_pyfunction!(wumpus_initial_masks, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_filter_masks, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_mask_counts, m)?)?;
    m.add_function(wrap_pyfunction!(wumpus_filter_episodes, m)?)?;
    Ok(())
}
