// ABSOLUTE PATH: rust/ipomdp-core/src/wumpus_reference.rs
// ==============================================================================
// THE EXACT-BELIEF WUMPUS REFERENCE AGENT (A HAND-WRITTEN POLICY, A LOWER BOUND ON V*) IN RUST
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. The policy is src/ipomdp/agents/wumpus_reference.py's (section 2 there), statement for statement: rules a-e
//    in priority order on the exact belief (wumpus.rs, section 7), with a breadth-first search over (cell, heading)
//    through provably safe cells whose discovery order (FORWARD, TURN_LEFT, TURN_RIGHT from each node) decides
//    every tie between equally near goals.
//      a. glitter here (every consistent layout has the gold in the hunter's cell): GRAB;
//      b. walk to the nearest reachable cell that holds the gold in every consistent layout, else to the nearest
//         provably safe unvisited cell;
//      c. with the arrow and a living wumpus: SHOOT from the nearest (safe cell, heading) whose cell ahead is
//         unvisited, pit-free and may hold the wumpus;
//      d. step into the frontier cell of lowest death probability (then the nearest stepping-off node) if that
//         probability is at most risk_threshold;
//      e. TURN_LEFT (there is no Climb).
//    A finished game takes TURN_LEFT (every action pays 0 there).
// 2. Exact tests: every probability the rules test is a ratio of layout counts, so "P = 0" is `count == 0`, "P = 1"
//    is `count == layouts`, and a cell's death probability is (pit[c] + wumpus[c] while the wumpus lives) / layouts
//    (pits and the wumpus never share a cell, so the two counts add). The implementation of tag python-final
//    tested float marginals against 1e-12, which decides the same zero and one tests (a nonzero probability is at
//    least 1 / 16,380). It compared dangers as floats, though: two frontier cells of EXACTLY equal danger could be
//    ordered by rounding noise there, and a danger exactly equal to the threshold could fall on either side of it.
//    Here equal dangers go to the nearer stepping-off node, the documented tie rule, and the gamble test is the
//    count ratio rounded once to the nearest float64 against risk_threshold.
// 3. Batches: B games act and update on rayon threads, each from its own belief, so the actions do not depend on
//    the thread count. The policy draws no random number.
// ==============================================================================

use crate::wumpus::{cell_ahead, Counts, Hunter, Mask, WumpusWorld, FORWARD, GRAB, NUM_CELLS, SHOOT, TURN_LEFT,
                    TURN_RIGHT};
use rayon::prelude::*;

/// A node of the breadth-first search: (cell, heading) and the first action of a shortest path to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node {
    cell: u8,
    heading: u8,
    first: u8,
}

/// Breadth-first search over (cell, heading) through the cells of `passable` (python: _first_actions): every node
/// reachable from the start except the start itself, in discovery order, each with the first action of a shortest
/// path to it. Discovery order is distance order.
fn first_actions(cell: u8, heading: u8, passable: u16) -> Vec<Node> {
    let index = |c: u8, h: u8| c as usize * 4 + h as usize;
    let mut seen = [false; NUM_CELLS * 4];
    let mut first_of = [0u8; NUM_CELLS * 4];
    let mut queue = [(0u8, 0u8); NUM_CELLS * 4];
    let (mut head, mut tail) = (0, 1);
    let mut nodes = Vec::with_capacity(NUM_CELLS * 4);
    seen[index(cell, heading)] = true;
    queue[0] = (cell, heading);
    while head < tail {
        let (c, h) = queue[head];
        head += 1;
        let forward = cell_ahead(c, h).filter(|&t| (passable >> t) & 1 == 1).map(|t| (t, h));
        for (action, next) in [(FORWARD, forward), (TURN_LEFT, Some((c, (h + 1) % 4))), (TURN_RIGHT, Some((c, (h + 3) % 4)))] {
            let Some((nc, nh)) = next else { continue };
            let i = index(nc, nh);
            if seen[i] { continue; }
            seen[i] = true;
            let first = if (c, h) == (cell, heading) { action } else { first_of[index(c, h)] };
            first_of[i] = first;
            nodes.push(Node { cell: nc, heading: nh, first });
            queue[tail] = (nc, nh);
            tail += 1;
        }
    }
    nodes
}

/// The first action towards the nearest node satisfying `goal` (python: _towards).
fn towards(nodes: &[Node], goal: impl Fn(u8, u8) -> bool) -> Result<u8, String> {
    nodes.iter().find(|n| goal(n.cell, n.heading)).map(|n| n.first)
        .ok_or_else(|| "towards() called without a reachable goal node".to_string())
}

#[inline]
fn has(set: u16, cell: u8) -> bool {
    (set >> cell) & 1 == 1
}

/// Rules a-e of section 1 for one running game, from its hunter state, its belief's counts and its visited cells.
pub fn decide(hunter: Hunter, counts: &Counts, visited: u16, risk_threshold: f64) -> Result<u8, String> {
    let n = counts.layouts;
    if n == 0 { return Err("a belief without a consistent layout".into()); }
    if hunter.done { return Err("decide() needs a running game".into()); }
    let here = hunter.cell;
    if counts.gold[here as usize] == n { return Ok(GRAB); }                                               // (a)
    let danger = |c: u8| counts.pit[c as usize] + if hunter.alive { counts.wumpus[c as usize] } else { 0 };
    let cells = || 0..NUM_CELLS as u8;
    let safe = cells().filter(|&c| danger(c) == 0).fold(0u16, |s, c| s | 1 << c);
    let nodes = first_actions(here, hunter.heading, safe);
    let reachable = nodes.iter().fold(1u16 << here, |s, node| s | 1 << node.cell);
    let known_gold = cells().filter(|&c| counts.gold[c as usize] == n).fold(0u16, |s, c| s | 1 << c) & reachable;
    let targets = if known_gold != 0 { known_gold } else { safe & !visited & reachable };
    if targets != 0 { return towards(&nodes, |c, _| has(targets, c)); }                                 // (b)
    if hunter.arrow && hunter.alive {                                                                    // (c)
        let shooting_spot = |c: u8, h: u8| cell_ahead(c, h).is_some_and(|t| {
            !has(visited, t) && counts.wumpus[t as usize] > 0 && counts.pit[t as usize] == 0
        });
        if shooting_spot(here, hunter.heading) { return Ok(SHOOT); }
        if nodes.iter().any(|node| shooting_spot(node.cell, node.heading)) { return towards(&nodes, shooting_spot); }
    }
    // (d) The lowest danger, then the nearest stepping-off node (BFS order; the current node is the nearest).
    let start = Node { cell: here, heading: hunter.heading, first: FORWARD };
    let mut best: Option<(u32, usize, Node)> = None;
    for (distance, node) in std::iter::once(start).chain(nodes.iter().copied()).enumerate() {
        let Some(t) = cell_ahead(node.cell, node.heading) else { continue };
        if has(visited, t) || has(safe, t) { continue; }
        if best.is_none_or(|(d, _, _)| danger(t) < d) { best = Some((danger(t), distance, node)); }
    }
    if let Some((d, distance, node)) = best {
        if d as f64 / n as f64 <= risk_threshold {
            return if distance == 0 { Ok(FORWARD) } else {
                towards(&nodes, |c, h| (c, h) == (node.cell, node.heading))
            };
        }
    }
    Ok(TURN_LEFT)                                                                                        // (e)
}

/// B games of the reference policy, each with its exact belief and its visited cells (python: WumpusReferenceAgent).
pub struct ReferenceAgents {
    world: WumpusWorld,
    risk_threshold: f64,
    batch_size: usize,
    masks: Vec<Mask>,
    hunters: Vec<Hunter>,
    visited: Vec<u16>,
}

impl ReferenceAgents {
    pub fn new(batch_size: usize, risk_threshold: f64) -> Result<Self, String> {
        if batch_size < 1 { return Err(format!("batch_size must be >= 1, got {batch_size}")); }
        if !(0.0..=1.0).contains(&risk_threshold) {
            return Err(format!("risk_threshold must lie in [0, 1], got {risk_threshold}"));
        }
        // The rules only: the discount is never read.
        Ok(ReferenceAgents { world: WumpusWorld::new(0.5)?, risk_threshold, batch_size, masks: Vec::new(),
                             hunters: Vec::new(), visited: Vec::new() })
    }

    pub fn batch_size(&self) -> usize { self.batch_size }

    pub fn risk_threshold(&self) -> f64 { self.risk_threshold }

    fn check(&self, len: usize, started: bool) -> Result<(), String> {
        if len != self.batch_size { return Err(format!("need {} entries, got {len}", self.batch_size)); }
        if started && self.masks.len() != self.batch_size { return Err("call reset() first".into()); }
        Ok(())
    }

    /// New games from their initial observations o_0: the start cell is the only visited one.
    pub fn reset(&mut self, observations: &[u8]) -> Result<(), String> {
        self.check(observations.len(), false)?;
        self.masks = self.world.initial_masks(observations)?;
        self.hunters = vec![Hunter::START; self.batch_size];
        self.visited = vec![1u16 << Hunter::START.cell; self.batch_size];
        Ok(())
    }

    /// One exact filter step of every game with (a_t, o_{t+1}); the hunter's new cell becomes visited.
    pub fn update(&mut self, actions: &[u8], observations: &[u8]) -> Result<(), String> {
        self.check(actions.len(), true)?;
        self.check(observations.len(), true)?;
        let world = &self.world;
        self.masks.par_iter_mut().zip(self.hunters.par_iter_mut()).zip(self.visited.par_iter_mut())
            .zip(actions.par_iter().zip(observations.par_iter()))
            .try_for_each(|(((mask, hunter), visited), (&a, &o))| {
                let (next, h) = world.filter(mask, *hunter, a, o)?;
                (*mask, *hunter) = (next, h);
                *visited |= 1 << h.cell;
                Ok(())
            })
    }

    /// Every game's action (section 1).
    pub fn act(&self) -> Result<Vec<u8>, String> {
        self.check(self.batch_size, true)?;
        (0..self.batch_size).into_par_iter().map(|i| {
            let h = self.hunters[i];
            if h.done { Ok(TURN_LEFT) } else {
                decide(h, &self.world.counts(&self.masks[i]), self.visited[i], self.risk_threshold)
            }
        }).collect()
    }

    /// The hunters' states and their visited cells (bit c set: cell c visited), for diagnostics and tests.
    pub fn hunters(&self) -> &[Hunter] { &self.hunters }

    pub fn visited(&self) -> &[u16] { &self.visited }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn layout_index(world: &WumpusWorld, pits: (usize, usize), wumpus: u8, gold: u8) -> usize {
        let pit = (1u16 << pits.0) | (1u16 << pits.1);
        (0..world.num_layouts()).find(|&l| world.layout(l) == (pit, wumpus, gold)).unwrap()
    }

    /// Plays one layout for `steps` steps; returns (action, observation, reward) per step.
    fn play(world: &WumpusWorld, layout: usize, risk: f64, steps: usize) -> Vec<(u8, u8, f64)> {
        let mut agents = ReferenceAgents::new(1, risk).unwrap();
        agents.reset(&[world.initial_observation(layout)]).unwrap();
        let mut h = Hunter::START;
        let mut out = vec![];
        for _ in 0..steps {
            let a = agents.act().unwrap()[0];
            let (n, o, r) = world.step(layout, h, a);
            agents.update(&[a], &[o]).unwrap();
            h = n;
            out.push((a, o, r));
        }
        out
    }

    #[test]
    fn walks_to_visible_gold_and_shoots_a_possible_wumpus() {
        // tests/test_wumpus.py, TestReferenceAgent: the same two layouts.
        let world = WumpusWorld::new(0.99).unwrap();
        let gold_ahead = layout_index(&world, (10, 11), 15, 4);
        let steps = play(&world, gold_ahead, 0.0, 2);
        assert_eq!((steps[0].0, steps[1].0, steps[1].2), (FORWARD, GRAB, 999.0));
        let wumpus_ahead = layout_index(&world, (10, 11), 4, 14);
        let steps = play(&world, wumpus_ahead, 0.0, 2);
        assert_eq!((steps[0].0, steps[0].1, steps[0].2), (SHOOT, 1 | 16, -10.0));
        assert_eq!((steps[1].0, steps[1].2), (FORWARD, -1.0));
    }

    #[test]
    fn never_dies_without_gambling() {
        let world = WumpusWorld::new(0.99).unwrap();
        let mut rng = Rng::from_key(&[3]);
        let mut wins = 0;
        for _ in 0..200 {
            let layout = rng.below(16_380) as usize;
            let steps = play(&world, layout, 0.0, 50);
            assert!(steps.iter().all(|s| s.2 > -1000.0));
            wins += steps.iter().any(|s| s.2 > 0.0) as usize;
        }
        assert!(wins > 60, "{wins} wins in 200 games");
    }

    #[test]
    fn a_batch_does_not_depend_on_the_thread_count() {
        let world = WumpusWorld::new(0.99).unwrap();
        let mut rng = Rng::from_key(&[9]);
        let layouts: Vec<usize> = (0..64).map(|_| rng.below(16_380) as usize).collect();
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let mut agents = ReferenceAgents::new(layouts.len(), 0.4).unwrap();
                let obs: Vec<u8> = layouts.iter().map(|&l| world.initial_observation(l)).collect();
                agents.reset(&obs).unwrap();
                let mut hunters = vec![Hunter::START; layouts.len()];
                let mut all = vec![];
                for _ in 0..50 {
                    let actions = agents.act().unwrap();
                    let mut observations = vec![];
                    for (i, &l) in layouts.iter().enumerate() {
                        let (n, o, _) = world.step(l, hunters[i], actions[i]);
                        hunters[i] = n;
                        observations.push(o);
                    }
                    agents.update(&actions, &observations).unwrap();
                    all.extend(actions);
                }
                all
            })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn gambles_only_within_the_threshold() {
        // Rule d at risk 0.4: every step into an unvisited, not provably safe cell has an exact death probability of
        // at most 0.4 at the moment of the decision (an independent filter recomputes it).
        let world = WumpusWorld::new(0.99).unwrap();
        let mut rng = Rng::from_key(&[7]);
        let mut gambles = 0;
        for _ in 0..200 {
            let layout = rng.below(16_380) as usize;
            let mut agents = ReferenceAgents::new(1, 0.4).unwrap();
            let o0 = world.initial_observation(layout);
            agents.reset(&[o0]).unwrap();
            let (mut mask, mut h) = (world.initial_mask(o0).unwrap(), Hunter::START);
            let mut visited = 1u16;
            for _ in 0..50 {
                let a = agents.act().unwrap()[0];
                if !h.done && a == FORWARD {
                    if let Some(t) = cell_ahead(h.cell, h.heading) {
                        let c = world.counts(&mask);
                        let d = c.pit[t as usize] + if h.alive { c.wumpus[t as usize] } else { 0 };
                        if !has(visited, t) && d > 0 {
                            gambles += 1;
                            assert!(d as f64 / c.layouts as f64 <= 0.4);
                        }
                    }
                }
                let (n, o, _) = world.step(layout, h, a);
                agents.update(&[a], &[o]).unwrap();
                let (m, hn) = world.filter(&mask, h, a, o).unwrap();
                (mask, h) = (m, hn);
                assert_eq!(h, n);
                visited |= 1 << h.cell;
            }
        }
        assert!(gambles > 0);
    }
}
