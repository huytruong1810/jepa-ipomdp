// ABSOLUTE PATH: rust/ipomdp-py/src/ba_pomcp.rs
// ==============================================================================
// PYTHON BINDINGS OF BAYES-ADAPTIVE POMCP (ipomdp-core/src/ba_pomcp.rs)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Conversions only (lib.rs, sections 1-3): the reward (A, S), b0 (S,) and the Dirichlet counts (A, S, S) and
//    (A, S, Z) arrive as contiguous float64 arrays; the particles' counts leave as (K, A, S, S) and (K, A, S, Z).
// 2. Checkpoints: `state()` returns a dict of plain values and numpy arrays and `from_state` rebuilds the agent with
//    every invariant checked again; src/ipomdp/baselines/ba_pomcp.py pickles through them, so a learned agent can be
//    stored and copied (the C-r campaign stores each run's post-learning agent and copies it per evaluation row).
// 3. Batches: `ba_pomcp_act_all` and `ba_pomcp_update_all` take a list of agents and run them on rayon's threads with
//    the GIL released. Each agent owns its stream, so the results do not depend on RAYON_NUM_THREADS. The same agent
//    twice in one list cannot be borrowed twice and raises.
// ==============================================================================

use ipomdp_core::ba_pomcp::{self as bp, BaPomcpAgent, BaPomcpState, DirichletPrior, Rollout};
use numpy::ndarray::{Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
            PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

fn contiguous<'a, D: numpy::ndarray::Dimension>(array: &'a numpy::PyReadonlyArray<'_, f64, D>, name: &str)
                                                -> PyResult<&'a [f64]> {
    array.as_slice().map_err(|_| value_error(format!("{name} must be a C-contiguous float64 array")))
}

fn shape_error(e: impl std::fmt::Display) -> PyErr {
    value_error(format!("internal shape error: {e}"))
}

/// One BA-POMCP learner (ipomdp-core/src/ba_pomcp.rs).
#[pyclass(name = "BaPomcpAgent", module = "ipomdp._core")]
pub struct PyBaPomcpAgent {
    pub inner: BaPomcpAgent,
}

#[pymethods]
impl PyBaPomcpAgent {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(reward: PyReadonlyArray2<'_, f64>, initial_belief: PyReadonlyArray1<'_, f64>, discount: f64,
           transition_counts: PyReadonlyArray3<'_, f64>, observation_counts: PyReadonlyArray3<'_, f64>,
           num_particles: usize, num_simulations: usize, horizon: usize, rollout: &str, seed: u64,
           rejection_cap: usize) -> PyResult<Self> {
        let t_shape = transition_counts.shape().to_vec();
        let o_shape = observation_counts.shape().to_vec();
        if t_shape[1] != t_shape[2] || t_shape[..2] != o_shape[..2] || reward.shape() != [t_shape[0], t_shape[1]] {
            return Err(value_error(format!("shapes disagree: reward {:?}, transition counts {t_shape:?}, observation \
                                            counts {o_shape:?}", reward.shape())));
        }
        let prior = DirichletPrior::new(t_shape[0], t_shape[1], o_shape[2],
                                        contiguous(&transition_counts, "transition counts")?.to_vec(),
                                        contiguous(&observation_counts, "observation counts")?.to_vec())
            .map_err(value_error)?;
        let inner = BaPomcpAgent::new(contiguous(&reward, "reward")?.to_vec(),
                                      contiguous(&initial_belief, "initial belief")?.to_vec(), discount, &prior,
                                      num_particles, num_simulations, horizon,
                                      Rollout::parse(rollout).map_err(value_error)?, seed, rejection_cap)
            .map_err(value_error)?;
        Ok(PyBaPomcpAgent { inner })
    }

    fn reseed(&mut self, seed: u64) {
        self.inner.reseed(seed);
    }

    fn redraw_states(&mut self, belief: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        self.inner.redraw_states(contiguous(&belief, "belief")?).map_err(value_error)
    }

    fn begin_episode(&mut self) -> PyResult<()> {
        self.inner.begin_episode().map_err(value_error)
    }

    fn update(&mut self, py: Python<'_>, action: usize, observation: usize) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.update(action, observation)).map_err(value_error)
    }

    fn act(&mut self, py: Python<'_>, steps_left: usize) -> PyResult<usize> {
        let inner = &mut self.inner;
        py.detach(|| inner.act(steps_left)).map_err(value_error)
    }

    /// The particle average of the expected dynamics: T (A, S, S) and O (A, S, Z).
    fn expected_dynamics<'py>(&self, py: Python<'py>)
                              -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
        let (a, s, z) = (self.inner.num_actions, self.inner.num_states, self.inner.num_observations);
        let (t, o) = self.inner.expected_dynamics();
        Ok((Array3::from_shape_vec((a, s, s), t).map_err(shape_error)?.into_pyarray(py),
            Array3::from_shape_vec((a, s, z), o).map_err(shape_error)?.into_pyarray(py)))
    }

    fn expected_mdp_policy(&self) -> PyResult<Vec<usize>> {
        self.inner.expected_mdp_policy().map_err(value_error)
    }

    #[getter]
    fn states<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.states.iter().map(|&s| s as i64).collect::<Vec<i64>>().into_pyarray(py)
    }

    #[getter]
    fn transition_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let (k, a, s) = (self.inner.num_particles, self.inner.num_actions, self.inner.num_states);
        Ok(Array4::from_shape_vec((k, a, s, s), self.inner.transition.clone()).map_err(shape_error)?.into_pyarray(py))
    }

    #[getter]
    fn observation_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let (k, a, s, z) = (self.inner.num_particles, self.inner.num_actions, self.inner.num_states,
                            self.inner.num_observations);
        Ok(Array4::from_shape_vec((k, a, s, z), self.inner.observation.clone()).map_err(shape_error)?
            .into_pyarray(py))
    }

    /// Q(root, a) of the last search, None before the first.
    #[getter]
    fn root_values(&self) -> Option<Vec<f64>> {
        if self.inner.root_values.is_empty() { None } else { Some(self.inner.root_values.clone()) }
    }

    #[getter]
    fn num_particles(&self) -> usize { self.inner.num_particles }
    #[getter]
    fn num_simulations(&self) -> usize { self.inner.num_simulations }
    #[getter]
    fn horizon(&self) -> usize { self.inner.horizon }
    #[getter]
    fn rejection_cap(&self) -> usize { self.inner.rejection_cap }
    #[getter]
    fn exploration(&self) -> f64 { self.inner.exploration }
    #[getter]
    fn rollout(&self) -> &'static str { self.inner.rollout.name() }
    #[getter]
    fn num_actions(&self) -> usize { self.inner.num_actions }
    #[getter]
    fn num_states(&self) -> usize { self.inner.num_states }
    #[getter]
    fn num_observations(&self) -> usize { self.inner.num_observations }
    #[getter]
    fn discount(&self) -> f64 { self.inner.discount }

    /// Everything the agent holds (section 2): a dict of plain values and numpy arrays.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s: BaPomcpState = self.inner.state();
        let (a, n, z) = s.prior_shape;
        let k = s.num_particles;
        let d = PyDict::new(py);
        d.set_item("shape", (a, n, z))?;
        d.set_item("reward", Array2::from_shape_vec((a, n), s.reward).map_err(shape_error)?.into_pyarray(py))?;
        d.set_item("initial_belief", s.initial_belief.into_pyarray(py))?;
        d.set_item("discount", s.discount)?;
        d.set_item("num_particles", k)?;
        d.set_item("num_simulations", s.num_simulations)?;
        d.set_item("horizon", s.horizon)?;
        d.set_item("rollout", s.rollout.name())?;
        d.set_item("rejection_cap", s.rejection_cap)?;
        d.set_item("rng", s.rng.to_vec())?;
        d.set_item("states", s.states.iter().map(|&x| x as i64).collect::<Vec<i64>>().into_pyarray(py))?;
        d.set_item("transition", Array4::from_shape_vec((k, a, n, n), s.transition).map_err(shape_error)?
            .into_pyarray(py))?;
        d.set_item("observation", Array4::from_shape_vec((k, a, n, z), s.observation).map_err(shape_error)?
            .into_pyarray(py))?;
        d.set_item("root_values", s.root_values)?;
        Ok(d)
    }

    /// An agent continuing from a state() (section 2); every invariant is checked again.
    #[staticmethod]
    fn from_state(state: &Bound<'_, PyDict>) -> PyResult<Self> {
        let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
            state.get_item(key)?.ok_or_else(|| value_error(format!("agent state without {key:?}")))
        };
        let shape: (usize, usize, usize) = get("shape")?.extract()?;
        let reward: PyReadonlyArray2<'_, f64> = get("reward")?.extract()?;
        let belief: PyReadonlyArray1<'_, f64> = get("initial_belief")?.extract()?;
        let states: PyReadonlyArray1<'_, i64> = get("states")?.extract()?;
        let transition: PyReadonlyArray4<'_, f64> = get("transition")?.extract()?;
        let observation: PyReadonlyArray4<'_, f64> = get("observation")?.extract()?;
        let rng: Vec<u64> = get("rng")?.extract()?;
        let rng: [u64; 4] = rng.try_into().map_err(|_| value_error("rng state must hold 4 words".into()))?;
        let states = states.as_slice().map_err(|_| value_error("states must be contiguous int64".into()))?.iter()
            .map(|&v| usize::try_from(v).map_err(|_| value_error(format!("negative state {v}"))))
            .collect::<PyResult<Vec<usize>>>()?;
        let rollout: String = get("rollout")?.extract()?;
        let s = BaPomcpState {
            prior_shape: shape, reward: contiguous(&reward, "reward")?.to_vec(),
            initial_belief: contiguous(&belief, "initial belief")?.to_vec(), discount: get("discount")?.extract()?,
            num_particles: get("num_particles")?.extract()?, num_simulations: get("num_simulations")?.extract()?,
            horizon: get("horizon")?.extract()?, rollout: Rollout::parse(&rollout).map_err(value_error)?,
            rejection_cap: get("rejection_cap")?.extract()?, rng, states,
            transition: contiguous(&transition, "transition")?.to_vec(),
            observation: contiguous(&observation, "observation")?.to_vec(),
            root_values: get("root_values")?.extract()?,
        };
        Ok(PyBaPomcpAgent { inner: BaPomcpAgent::from_state(s).map_err(value_error)? })
    }

    /// An independent copy (the same stream position; reseed it to give the copy its own stream).
    fn copy(&self) -> Self {
        PyBaPomcpAgent { inner: self.inner.clone() }
    }
}

/// Every agent's action with `steps_left` steps left, agents on parallel threads (section 3).
#[pyfunction]
pub fn ba_pomcp_act_all(py: Python<'_>, mut agents: Vec<PyRefMut<'_, PyBaPomcpAgent>>, steps_left: usize)
                        -> PyResult<Vec<usize>> {
    let mut refs: Vec<&mut BaPomcpAgent> = agents.iter_mut().map(|a| &mut a.inner).collect();
    py.detach(|| bp::act_all(&mut refs, steps_left)).map_err(value_error)
}

/// Every agent's belief update after its own (action, observation), agents on parallel threads (section 3).
#[pyfunction]
pub fn ba_pomcp_update_all(py: Python<'_>, mut agents: Vec<PyRefMut<'_, PyBaPomcpAgent>>, actions: Vec<usize>,
                           observations: Vec<usize>) -> PyResult<()> {
    let mut refs: Vec<&mut BaPomcpAgent> = agents.iter_mut().map(|a| &mut a.inner).collect();
    py.detach(|| bp::update_all(&mut refs, &actions, &observations)).map_err(value_error)
}

/// The inversion draw of a count row at u (ba_pomcp.rs, section 4).
#[pyfunction]
pub fn ba_pomcp_draw(row: PyReadonlyArray1<'_, f64>, u: f64) -> PyResult<usize> {
    bp::draw(contiguous(&row, "row")?, u).map_err(value_error)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBaPomcpAgent>()?;
    m.add_function(wrap_pyfunction!(ba_pomcp_act_all, m)?)?;
    m.add_function(wrap_pyfunction!(ba_pomcp_update_all, m)?)?;
    m.add_function(wrap_pyfunction!(ba_pomcp_draw, m)?)?;
    Ok(())
}
