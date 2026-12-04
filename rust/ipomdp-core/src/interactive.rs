// ABSOLUTE PATH: rust/ipomdp-core/src/interactive.rs
// ==============================================================================
// TWO-AGENT TIGER AND THE FOLD OF A FINITELY NESTED I-POMDP INTO A POMDP, RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role: the joint physics of Gmytrasiewicz & Doshi (2005), Table 1 (src/ipomdp/domain/multiagent_tiger.py keeps its
//    specification), and the constructions of src/ipomdp/domain/interactive.py and reduction.py (their headers keep
//    the design): the level-0 noise model, observation lumping, the declared growl-counter family, and the fold of
//    the other agent's controller into this agent's problem over the reachable interactive states. The Python
//    modules wrap these functions; every table is built here, as at tag python-final.
// 2. Table 1, entry by entry, from decimal literals (tiger.rs for the growl, CREAK_ACCURACY / CREAK_ERROR here):
//    the tiger stays only when both agents listen (else it is re-placed uniformly); a listener hears the growl of the
//    ARRIVAL state (0.85) times, independently, the creak of the other agent's action (0.9, each other creak 0.05);
//    an opener hears each of the six (growl, creak) pairs with 1/6; rewards follow the agent's own action on the
//    departure state. Tables are joint-action first, (a_i, a_j, ...); a view of agent J swaps the two action axes.
// 3. The fold of a controller psi, eta of the other agent into the agent's view (interactive.py, section 1):
//       T~(t, m, y | s, n, y_prev; x) = psi[n, y] T(t | s, x, y) sum_o O_other(o | t, x, y) eta[n, y, o, m],
//       O~(o | t, m, y; x) = O_own(o | t, x, y),   R~(s, n, y_prev; x) = sum_y psi[n, y] R_own(s, x, y),
//    over the grid (s, n, y) with y fastest, then the states reachable from the initial belief under any actions
//    (breadth first over the support of T~), in grid order. Products are evaluated (psi T) times the node law.
// 4. Level 0 (noise_model) averages each table separately over the other agent's fixed action law, the paper's
//    definition; lump_observations merges observations whose likelihood columns are proportional under every action
//    (absolute tolerance 1e-12 on the normalised columns, equal supports), summing their probabilities.
// ==============================================================================

use crate::policy_graph::PolicyGraph;
use crate::pomdp::FinitePOMDP;
use crate::tiger::{LISTEN_ACCURACY, LISTEN_ERROR, LISTEN_REWARD, TIGER_REWARD, TREASURE_REWARD};

/// Creak accuracy (Table 1), written as literals so the products are the paper's entries to the last bit.
pub const CREAK_ACCURACY: f64 = 0.9;
pub const CREAK_ERROR: f64 = 0.05;
const TWO_AGENT_ATOL: f64 = 1e-12;
const PROPORTIONAL_ATOL: f64 = 1e-12;

pub const LISTEN: usize = 0;
pub const OPEN_LEFT: usize = 1;
pub const OPEN_RIGHT: usize = 2;
/// Growls GROWL_LEFT, GROWL_RIGHT; creaks CREAK_LEFT, CREAK_RIGHT, SILENCE; observation o = 3 growl + creak.
pub const NUM_CREAKS: usize = 3;
pub const SILENCE: usize = 2;

/// The joint physics of a two-agent POMDP (section 2).
#[derive(Clone, Debug)]
pub struct TwoAgentModel {
    pub num_states: usize,
    pub num_actions: usize,
    pub num_observations: usize,
    /// T(s' | s, a_i, a_j): A x A x S x S.
    pub transition: Vec<f64>,
    /// O_k(o | s', a_i, a_j) per agent: 2 x A x A x S x O.
    pub observation: Vec<f64>,
    /// R_k(s, a_i, a_j) per agent: 2 x A x A x S.
    pub reward: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub discount: f64,
}

fn rows_sum_to_one(name: &str, data: &[f64], width: usize, atol: f64) -> Result<(), String> {
    if data.iter().any(|v| *v < 0.0) {
        return Err(format!("{name} must be non-negative"));
    }
    for (i, row) in data.chunks(width).enumerate() {
        let sum: f64 = row.iter().sum();
        if (sum - 1.0).abs() > atol {
            return Err(format!("{name} rows must sum to 1; row {i} sums to {sum}"));
        }
    }
    Ok(())
}

impl TwoAgentModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(num_states: usize, num_actions: usize, num_observations: usize, transition: Vec<f64>,
               observation: Vec<f64>, reward: Vec<f64>, initial_state: Vec<f64>, discount: f64)
               -> Result<Self, String> {
        let (s, a, o) = (num_states, num_actions, num_observations);
        for (name, data, len) in [("transition", &transition, a * a * s * s), ("observation", &observation, 2 * a * a * s * o),
                                  ("reward", &reward, 2 * a * a * s), ("initial_state", &initial_state, s)] {
            if data.len() != len {
                return Err(format!("{name} must hold {len} entries, got {}", data.len()));
            }
            if data.iter().any(|v| !v.is_finite()) {
                return Err(format!("{name} contains non-finite entries"));
            }
        }
        rows_sum_to_one("transition", &transition, s, TWO_AGENT_ATOL)?;
        rows_sum_to_one("observation", &observation, o, TWO_AGENT_ATOL)?;
        rows_sum_to_one("initial_state", &initial_state, s, TWO_AGENT_ATOL)?;
        if !(discount > 0.0 && discount < 1.0) {
            return Err(format!("discount must lie in (0, 1), got {discount}"));
        }
        Ok(TwoAgentModel { num_states, num_actions, num_observations, transition, observation, reward, initial_state,
                           discount })
    }
}

/// O(. | s', listener, other's action) over the six (growl, creak) columns (section 2).
fn listener_observation(tiger: usize, other_action: usize) -> [f64; 6] {
    let true_creak = match other_action {
        LISTEN => SILENCE,
        OPEN_LEFT => 0,
        _ => 1,
    };
    let mut out = [0.0; 6];
    for g in 0..2 {
        let growl = if g == tiger { LISTEN_ACCURACY } else { LISTEN_ERROR };
        for c in 0..NUM_CREAKS {
            let creak = if c == true_creak { CREAK_ACCURACY } else { CREAK_ERROR };
            out[g * NUM_CREAKS + c] = growl * creak;
        }
    }
    out
}

/// The multi-agent tiger game of Gmytrasiewicz & Doshi (2005), Table 1 (section 2).
pub fn build_multiagent_tiger(discount: f64) -> Result<TwoAgentModel, String> {
    let (s_n, a_n, o_n) = (2usize, 3usize, 6usize);
    let mut transition = vec![0.0; a_n * a_n * s_n * s_n];
    let mut observation = vec![0.0; 2 * a_n * a_n * s_n * o_n];
    let mut reward = vec![0.0; 2 * a_n * a_n * s_n];
    let own_reward = |own: usize, s: usize| match (own, s) {
        (LISTEN, _) => LISTEN_REWARD,
        (OPEN_LEFT, 0) | (OPEN_RIGHT, 1) => TIGER_REWARD,
        _ => TREASURE_REWARD,
    };
    for a_i in 0..a_n {
        for a_j in 0..a_n {
            let both_listen = a_i == LISTEN && a_j == LISTEN;
            for s in 0..s_n {
                for t in 0..s_n {
                    transition[((a_i * a_n + a_j) * s_n + s) * s_n + t] =
                        if both_listen { if s == t { 1.0 } else { 0.0 } } else { 0.5 };
                }
            }
            for (agent, own, other) in [(0usize, a_i, a_j), (1usize, a_j, a_i)] {
                for s in 0..s_n {
                    let row = if own == LISTEN { listener_observation(s, other) } else { [1.0 / 6.0; 6] };
                    let start = (((agent * a_n + a_i) * a_n + a_j) * s_n + s) * o_n;
                    observation[start..start + o_n].copy_from_slice(&row);
                    reward[((agent * a_n + a_i) * a_n + a_j) * s_n + s] = own_reward(own, s);
                }
            }
        }
    }
    TwoAgentModel::new(s_n, a_n, o_n, transition, observation, reward, vec![0.5, 0.5], discount)
}

/// The joint tables from one agent's side, own action first (section 2).
#[derive(Clone, Debug)]
pub struct AgentView {
    pub num_states: usize,
    pub num_actions: usize,
    pub num_observations: usize,
    /// (own, other, s, s').
    pub transition: Vec<f64>,
    /// (own, other, s', o).
    pub own_observation: Vec<f64>,
    pub other_observation: Vec<f64>,
    /// (own, other, s).
    pub own_reward: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub discount: f64,
}

impl TwoAgentModel {
    /// Agent 0 (I) or 1 (J): own action first.
    pub fn view(&self, agent: usize) -> Result<AgentView, String> {
        if agent > 1 {
            return Err(format!("agent must be 0 (I) or 1 (J), got {agent}"));
        }
        let (s, a, o) = (self.num_states, self.num_actions, self.num_observations);
        // Swap the two action axes of a (A, A, rest) block for agent J.
        let swap = |data: &[f64], rest: usize| -> Vec<f64> {
            if agent == 0 {
                return data.to_vec();
            }
            let mut out = vec![0.0; data.len()];
            for x in 0..a {
                for y in 0..a {
                    out[(x * a + y) * rest..(x * a + y + 1) * rest]
                        .copy_from_slice(&data[(y * a + x) * rest..(y * a + x + 1) * rest]);
                }
            }
            out
        };
        let block = a * a * s * o;
        Ok(AgentView {
            num_states: s, num_actions: a, num_observations: o,
            transition: swap(&self.transition, s * s),
            own_observation: swap(&self.observation[agent * block..(agent + 1) * block], s * o),
            other_observation: swap(&self.observation[(1 - agent) * block..(2 - agent) * block], s * o),
            own_reward: swap(&self.reward[agent * a * a * s..(agent + 1) * a * a * s], s),
            initial_state: self.initial_state.clone(),
            discount: self.discount,
        })
    }
}

/// The paper's level-0 problem: the other agent's actions averaged into each table separately (section 4).
pub fn noise_model(view: &AgentView, noise: &[f64]) -> Result<FinitePOMDP, String> {
    let (s_n, a_n, o_n) = (view.num_states, view.num_actions, view.num_observations);
    if noise.len() != a_n {
        return Err(format!("the noise law needs {a_n} probabilities, got {}", noise.len()));
    }
    let average = |data: &[f64], rest: usize| -> Vec<f64> {
        let mut out = vec![0.0; a_n * rest];
        for x in 0..a_n {
            for (i, v) in out[x * rest..(x + 1) * rest].iter_mut().enumerate() {
                *v = (0..a_n).map(|y| noise[y] * data[(x * a_n + y) * rest + i]).sum();
            }
        }
        out
    };
    FinitePOMDP::new(a_n, s_n, o_n, average(&view.transition, s_n * s_n), average(&view.own_observation, s_n * o_n),
                     average(&view.own_reward, s_n), view.initial_state.clone(), view.discount)
}

/// Groups of observations with proportional likelihoods under every action and the merged observation table
/// (section 4): (group of every original observation, A x S x G).
pub fn lump_observations(model: &FinitePOMDP) -> (Vec<usize>, Vec<f64>) {
    let (a_n, s_n, o_n) = (model.num_actions, model.num_states, model.num_observations);
    let column = |o: usize| -> (Vec<bool>, Vec<f64>) {
        let mut support = vec![false; a_n];
        let mut evidence = vec![0.0; a_n * s_n];
        for a in 0..a_n {
            let total: f64 = (0..s_n).map(|s| model.o(a, s)[o]).sum();
            support[a] = total > 0.0;
            for s in 0..s_n {
                evidence[a * s_n + s] = if total > 0.0 { model.o(a, s)[o] / total } else { 0.0 };
            }
        }
        (support, evidence)
    };
    let mut representatives: Vec<(Vec<bool>, Vec<f64>)> = Vec::new();
    let mut group = vec![0usize; o_n];
    for (o, g) in group.iter_mut().enumerate() {
        let (support, evidence) = column(o);
        match representatives.iter().position(|(rs, re)| {
            *rs == support && re.iter().zip(&evidence).all(|(x, y)| (x - y).abs() <= PROPORTIONAL_ATOL)
        }) {
            Some(r) => *g = r,
            None => {
                *g = representatives.len();
                representatives.push((support, evidence));
            }
        }
    }
    let g_n = representatives.len();
    let mut merged = vec![0.0; a_n * s_n * g_n];
    for a in 0..a_n {
        for s in 0..s_n {
            for o in 0..o_n {
                merged[(a * s_n + s) * g_n + group[o]] += model.o(a, s)[o];
            }
        }
    }
    (group, merged)
}

/// A folded problem over the reachable interactive states (section 3).
#[derive(Clone, Debug)]
pub struct Folded {
    pub pomdp: FinitePOMDP,
    pub physical_state: Vec<usize>,
    pub other_node: Vec<usize>,
    pub other_previous_action: Vec<usize>,
}

/// The agent of `view` facing the other agent executing `other` (section 3).
pub fn fold(view: &AgentView, other: &PolicyGraph, initial_previous_action: usize) -> Result<Folded, String> {
    let (s_n, a_n, o_n) = (view.num_states, view.num_actions, view.num_observations);
    let (n_n, y_n) = (other.num_nodes, other.num_actions);
    if (other.num_actions, other.num_observations) != (a_n, o_n) {
        return Err("the controller's actions and observations must be the other agent's".into());
    }
    if initial_previous_action >= y_n {
        return Err(format!("the initial previous action {initial_previous_action} is out of range"));
    }
    let size = s_n * n_n * y_n;
    let grid = |s: usize, n: usize, y: usize| (s * n_n + n) * y_n + y;
    let psi = |n: usize, y: usize| other.action_law[n * y_n + y];
    let eta = |n: usize, y: usize, o: usize, m: usize| other.successor_law[((n * y_n + y) * o_n + o) * n_n + m];
    // node[x, y, t, n, m] = sum_o O_other(o | t, x, y) eta[n, y, o, m].
    let mut node = vec![0.0; a_n * y_n * s_n * n_n * n_n];
    for x in 0..a_n {
        for y in 0..y_n {
            for t in 0..s_n {
                let obs = &view.other_observation[((x * y_n + y) * s_n + t) * o_n..((x * y_n + y) * s_n + t + 1) * o_n];
                for n in 0..n_n {
                    for m in 0..n_n {
                        node[(((x * y_n + y) * s_n + t) * n_n + n) * n_n + m] =
                            (0..o_n).map(|o| obs[o] * eta(n, y, o, m)).sum();
                    }
                }
            }
        }
    }
    let mut transition = vec![0.0; a_n * size * size];
    for x in 0..a_n {
        for s in 0..s_n {
            for n in 0..n_n {
                for y in 0..y_n {
                    let p = psi(n, y);
                    for t in 0..s_n {
                        let pt = p * view.transition[((x * y_n + y) * s_n + s) * s_n + t];
                        for m in 0..n_n {
                            let v = pt * node[(((x * y_n + y) * s_n + t) * n_n + n) * n_n + m];
                            for y_prev in 0..y_n {
                                transition[(x * size + grid(s, n, y_prev)) * size + grid(t, m, y)] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut observation = vec![0.0; a_n * size * o_n];
    let mut reward = vec![0.0; a_n * size];
    for x in 0..a_n {
        for s in 0..s_n {
            for n in 0..n_n {
                let r: f64 = (0..y_n).map(|y| psi(n, y) * view.own_reward[(x * y_n + y) * s_n + s]).sum();
                for y in 0..y_n {
                    let i = grid(s, n, y);
                    observation[(x * size + i) * o_n..(x * size + i + 1) * o_n]
                        .copy_from_slice(&view.own_observation[((x * y_n + y) * s_n + s) * o_n..((x * y_n + y) * s_n + s + 1) * o_n]);
                    reward[x * size + i] = r;
                }
            }
        }
    }
    let mut initial = vec![0.0; size];
    for s in 0..s_n {
        for n in 0..n_n {
            initial[grid(s, n, initial_previous_action)] = view.initial_state[s] * other.initial_law[n];
        }
    }
    // Breadth-first reachability over the support of T~ under any action.
    let mut reachable: Vec<bool> = initial.iter().map(|&p| p > 0.0).collect();
    let mut frontier: Vec<usize> = (0..size).filter(|&i| reachable[i]).collect();
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for &i in &frontier {
            for j in 0..size {
                if !reachable[j] && (0..a_n).any(|x| transition[(x * size + i) * size + j] > 0.0) {
                    reachable[j] = true;
                    next.push(j);
                }
            }
        }
        frontier = next;
    }
    let keep: Vec<usize> = (0..size).filter(|&i| reachable[i]).collect();
    let k_n = keep.len();
    let mut t_kept = vec![0.0; a_n * k_n * k_n];
    let mut o_kept = vec![0.0; a_n * k_n * o_n];
    let mut r_kept = vec![0.0; a_n * k_n];
    for x in 0..a_n {
        for (i, &gi) in keep.iter().enumerate() {
            for (j, &gj) in keep.iter().enumerate() {
                t_kept[(x * k_n + i) * k_n + j] = transition[(x * size + gi) * size + gj];
            }
            o_kept[(x * k_n + i) * o_n..(x * k_n + i + 1) * o_n]
                .copy_from_slice(&observation[(x * size + gi) * o_n..(x * size + gi + 1) * o_n]);
            r_kept[x * k_n + i] = reward[x * size + gi];
        }
    }
    let b0: Vec<f64> = keep.iter().map(|&i| initial[i]).collect();
    let pomdp = FinitePOMDP::new(a_n, k_n, o_n, t_kept, o_kept, r_kept, b0, view.discount)?;
    Ok(Folded {
        pomdp,
        physical_state: keep.iter().map(|&i| i / (n_n * y_n)).collect(),
        other_node: keep.iter().map(|&i| (i / y_n) % n_n).collect(),
        other_previous_action: keep.iter().map(|&i| i % y_n).collect(),
    })
}

/// What a growl counter does with a heard creak (interactive.py, section 7).
pub const CREAK_RULES: [&str; 4] = ["ignore", "restart", "restart_from_growl", "one_step_back"];

/// A member of the declared tiger family (interactive.py, section 7) and its node names.
pub fn growl_counter(threshold: i64, creak_rule: &str) -> Result<(PolicyGraph, Vec<String>), String> {
    if threshold < 1 || !CREAK_RULES.contains(&creak_rule) {
        return Err(format!("a growl counter needs a threshold >= 1 and a rule in {CREAK_RULES:?}, got {threshold}, \
                            {creak_rule}"));
    }
    let (a_n, o_n) = (3usize, 6usize);
    let counts: Vec<i64> = (-threshold..=threshold).collect();
    let n_n = counts.len();
    let node = |d: i64| (d + threshold) as usize;
    let mut action_law = vec![0.0; n_n * a_n];
    let mut eta = vec![0.0; n_n * a_n * o_n * n_n];
    for &d in &counts {
        for x in 0..a_n * o_n {
            eta[(node(d) * a_n * o_n + x) * n_n + node(d)] = 1.0;
        }
    }
    for &d in &counts {
        let action = if d >= threshold { OPEN_RIGHT } else if d <= -threshold { OPEN_LEFT } else { LISTEN };
        action_law[node(d) * a_n + action] = 1.0;
        for o in 0..o_n {
            let start = ((node(d) * a_n + action) * o_n + o) * n_n;
            eta[start..start + n_n].fill(0.0);
            let (growl, creak) = (o / NUM_CREAKS, o % NUM_CREAKS);
            let step: i64 = if growl == 0 { 1 } else { -1 };
            let next = if action != LISTEN {
                0
            } else if creak == SILENCE || creak_rule == "ignore" {
                d + step
            } else if creak_rule == "restart" {
                0
            } else if creak_rule == "restart_from_growl" {
                step
            } else {
                d - (d > 0) as i64 + (d < 0) as i64 + step
            };
            eta[start + node(next.clamp(-threshold, threshold))] = 1.0;
        }
    }
    let mut initial = vec![0.0; n_n];
    initial[node(0)] = 1.0;
    let names = counts.iter().map(|d| format!("t{threshold}.{creak_rule}.d{d:+}")).collect();
    Ok((PolicyGraph::new(n_n, a_n, o_n, action_law, eta, initial)?, names))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy_graph::evaluate;

    #[test]
    fn a_listening_other_agent_leaves_the_canonical_tiger() {
        let physics = build_multiagent_tiger(0.95).unwrap();
        let view = physics.view(0).unwrap();
        let listen = PolicyGraph::new(1, 3, 6, vec![1.0, 0.0, 0.0], vec![1.0; 18], vec![1.0]).unwrap();
        let folded = fold(&view, &listen, LISTEN).unwrap();
        assert_eq!(folded.pomdp.num_states, 2);
        // Growl-major columns: merging the creaks gives the canonical Tiger's tables.
        let (group, merged) = lump_observations(&folded.pomdp);
        assert_eq!(group, vec![0, 0, 0, 1, 1, 1]);
        let tiger = crate::tiger::build_tiger();
        assert!(merged.iter().zip(&tiger.observation).all(|(x, y)| (x - y).abs() < 1e-15));
        // To round-off: the transition sums j's six observation probabilities times its self-loops back to 1.
        assert!(folded.pomdp.transition.iter().zip(&tiger.transition).all(|(x, y)| (x - y).abs() < 1e-15));
        assert_eq!(folded.pomdp.reward, tiger.reward);
    }

    #[test]
    fn the_threshold_two_counter_is_worth_its_canonical_value() {
        // Against an always-listening other agent the fold is the canonical Tiger with pure-noise creaks, where
        // "open after two net growls" is optimal: the counter that ignores creaks is worth V*(b0) = 19.3713.
        let physics = build_multiagent_tiger(0.95).unwrap();
        let listen = PolicyGraph::new(1, 3, 6, vec![1.0, 0.0, 0.0], vec![1.0; 18], vec![1.0]).unwrap();
        let folded = fold(&physics.view(0).unwrap(), &listen, LISTEN).unwrap();
        let (counter, names) = growl_counter(2, "ignore").unwrap();
        assert_eq!(names, vec!["t2.ignore.d-2", "t2.ignore.d-1", "t2.ignore.d+0", "t2.ignore.d+1", "t2.ignore.d+2"]);
        let values = evaluate(&folded.pomdp, &counter).unwrap();
        let v0 = 0.5 * values[2 * 2] + 0.5 * values[2 * 2 + 1];
        assert!((v0 - 19.3713).abs() < 2e-4, "{v0}");
    }
}
