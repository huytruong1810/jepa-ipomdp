// ABSOLUTE PATH: rust/ipomdp-core/src/wumpus.rs
// ==============================================================================
// WUMPUS WORLD RULES, EXACT LAYOUT-ENUMERATION BELIEF AND THE EXACT-BELIEF PLANNING MODEL (RUST CORE)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. The rules are those of src/ipomdp/domain/wumpus.py (sections 1-3 there), reimplemented statement for
//    statement for ONE (layout, hunter) pair at a time:
//    - 4x4 grid, cell c = x + 4 y, start c = 0 facing North; 2 pits, 1 wumpus, 1 gold on distinct non-start cells,
//      16,380 equally likely layouts, enumerated in the SAME order as `_enumerate_layouts` (pit pairs in
//      lexicographic order, then the wumpus cell, then the gold cell), so layout indices agree between the two.
//    - Actions FORWARD, TURN_LEFT, TURN_RIGHT, GRAB, SHOOT; rewards -1 per action, -10 for a shot with the arrow,
//      +1000 for grabbing the gold, -1000 for entering a pit or the live wumpus's cell; a finished game is
//      absorbing (reward 0, observation GAME_OVER).
//    - Observation = STENCH + 2 BREEZE + 4 GLITTER + 8 BUMP + 16 SCREAM, GAME_OVER = 32.
//    - tests/test_rust_wumpus.py checks every (layout, hunter state, action) against domain/wumpus.py.
// 2. Exact belief = a bitset over the 16,380 layouts (256 u64 words, 2 KB) plus the hunter's own state, which every
//    consistent layout shares (domain/wumpus.py, section 5). A filter step keeps the layouts whose predicted
//    observation equals the real one; an empty result is an error (simulator and filter disagree).
// 3. The planning model is planning/wumpus_exact_model.py's (its header, sections 2-4), as a NativeModel
//    (tree.rs, section 4): R(b, a) = mean reward over the consistent layouts, P(o | b, a) = their share emitting o,
//    one child per o whose belief is materialised from its parent's only when the search expands it (lazy, as the
//    Python registry). The steps left k are part of the node: k = 0 pays 0 for every action; a child is LIVE when
//    its branch has a consistent layout, the child's game is not over and k - 1 > 0. Leaf values of live children:
//    - "full_info": the posterior mean over the branch's layouts of V_{k-1}(layout, hunter'), the exact
//      finite-horizon value with the layout known (hindsight optimisation; the frozen reference configuration);
//    - "zero": 0;
//    - "rollout": the mean discounted return of `rollouts` default-policy plays from layouts drawn uniformly from
//      the branch (POMCP's estimator; the default policy is uniform over FORWARD, TURN_LEFT, TURN_RIGHT, plus GRAB
//      on glitter and SHOOT with the arrow).
//    Non-live children are worth 0.
// 4. The full-information table V_k(l, h), k = 0..max_steps, l < 16,380, h < 257 (hunter index
//    cell * 16 + heading * 4 + arrow * 2 + alive, 256 = game over), is computed by backward induction in float64
//    and stored as float32, exactly as the torch `full_information_values` of tag python-final (same operations,
//    same rounding; equal bit for bit, reports/2026-12-02_rust_migration/compare_wumpus.py). It is stored
//    (k, h, l) (FullInfo), so a branch's consistent layouts, visited in increasing order, read contiguous memory
//    instead of one cache miss each. At max_steps = 50 it holds 858 MB.
// 5. Speed: a node's hunter state h and an action a fix everything except the layout, so the outcome of every
//    (running h, a, l) (next hunter index, observation, reward code) is precomputed once in a u32 table stored
//    (h, a, l) (Outcomes, 84 MB, ~1 s). An expansion then streams one row per action over the consistent layouts
//    in increasing order, and reads V_{k-1}(l, n) from the (k, h, l) value table in the same order; a lazy child's
//    mask is the parent's layouts whose observation in that row equals the branch's. The value iteration of
//    section 4 runs over the same table. Measured (one thread, 1000 simulations from the start of a game,
//    reports/2026-12-02_rust_migration/README.md): 1.39 s per decision with one rules call per (layout, action),
//    0.31 s with the table (zero leaves: 0.82 and 0.25 s). Every root's search runs on its own rayon thread
//    (tree.rs, search_native).
// 6. The simulator (WumpusSimulator) plays B games with these rules. Row i's layout at its r-th reset is drawn
//    uniformly from the keyed stream (seed, r, i), so the games depend on the seed only: never on the device,
//    the thread count or the batch's other rows (domain/wumpus.py's torch simulator drew them from its device's
//    generator, so a CPU and a GPU analysis of one seed saw different games).
// 7. Belief counts and batched filtering (migration phase 5; domain/wumpus.py, WumpusBeliefTracker, and the
//    reference agent of wumpus_reference.rs). A belief's marginals are counts over its consistent layouts (Counts:
//    how many layouts there are, and how many put a pit, the wumpus and the gold on each cell), so P(pit at c) =
//    pit[c] / layouts is an exact rational that the caller divides once into the nearest float64. The torch tracker
//    of tag python-final summed float64 weights 1/n over the layouts instead, which differs by a few ulps
//    (reports/2026-12-02_rust_migration/compare_wumpus_belief.py). `filter_episodes` filters recorded episodes row
//    by row on rayon threads; the rows are independent, so the result does not depend on the thread count. Masks
//    cross to Python as (B, L) bool rows (Mask::from_bools and Mask::write_bools).
// ==============================================================================

use crate::rng::Rng;
use crate::tree::{combine, search_native_root, NativeExpansion, NativeModel, RootSummary, SearchResult, TreeConfig};
use rayon::prelude::*;

pub const GRID: i32 = 4;
pub const NUM_CELLS: usize = 16;
pub const NUM_ACTIONS: usize = 5;
pub const GAME_OVER: u8 = 32;
pub const NUM_OBSERVATIONS: usize = 33;
pub const HUNTER_STATES: usize = 257;
pub const FORWARD: u8 = 0;
pub const TURN_LEFT: u8 = 1;
pub const TURN_RIGHT: u8 = 2;
pub const GRAB: u8 = 3;
pub const SHOOT: u8 = 4;
pub const START_HEADING: u8 = 1; // North
const DELTA: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)]; // E, N, W, S
pub const MASK_WORDS: usize = 256; // 16,384 bits >= 16,380 layouts

/// The hunter's own state (shared by every consistent layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hunter {
    pub cell: u8,
    pub heading: u8,
    pub arrow: bool,
    pub alive: bool,
    pub done: bool,
}

impl Hunter {
    pub const START: Hunter = Hunter { cell: 0, heading: START_HEADING, arrow: true, alive: true, done: false };

    /// 0..255 for a running game, 256 for a finished one (section 4).
    #[inline]
    pub fn index(&self) -> usize {
        if self.done { HUNTER_STATES - 1 } else {
            self.cell as usize * 16 + self.heading as usize * 4 + self.arrow as usize * 2 + self.alive as usize
        }
    }

    /// Inverse of index() for running games.
    pub fn from_index(h: usize) -> Hunter {
        Hunter { cell: (h / 16) as u8, heading: ((h / 4) % 4) as u8, arrow: (h / 2) % 2 == 1, alive: h % 2 == 1,
                 done: false }
    }
}

/// The cell in front of a hunter at `cell` facing `heading`, or None at a wall.
#[inline]
pub fn cell_ahead(cell: u8, heading: u8) -> Option<u8> {
    let (dx, dy) = DELTA[heading as usize];
    let (x, y) = ((cell % 4) as i32 + dx, (cell / 4) as i32 + dy);
    ((0..GRID).contains(&x) && (0..GRID).contains(&y)).then(|| (x + GRID * y) as u8)
}

/// Layout counts of a belief (section 7): the consistent layouts, and how many of them put a pit, the wumpus and
/// the gold on each cell. A marginal is a count divided by `layouts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub layouts: u32,
    pub pit: [u32; NUM_CELLS],
    pub wumpus: [u32; NUM_CELLS],
    pub gold: [u32; NUM_CELLS],
}

/// Exact beliefs along B recorded episodes of T steps (section 7): counts and hunter states after o_0, ..., o_T,
/// row-major (B, T + 1).
pub struct EpisodeBeliefs {
    pub steps: usize,
    pub counts: Vec<Counts>,
    pub hunters: Vec<Hunter>,
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    pit: u16,
    wumpus: u8,
    gold: u8,
    breeze: u16,
    stench: u16,
}

/// The layout table and the rules (section 1).
pub struct WumpusWorld {
    layouts: Vec<Layout>,
    pub discount: f64,
}

fn neighbours(c: usize) -> u16 {
    let (x, y) = ((c % 4) as i32, (c / 4) as i32);
    let mut bits = 0u16;
    for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
        if (0..GRID).contains(&nx) && (0..GRID).contains(&ny) {
            bits |= 1 << (nx + GRID * ny);
        }
    }
    bits
}

impl WumpusWorld {
    pub fn new(discount: f64) -> Result<Self, String> {
        if !(discount > 0.0 && discount < 1.0) {
            return Err(format!("discount must lie in (0, 1), got {discount}"));
        }
        let mut layouts = Vec::with_capacity(16_380);
        for p1 in 1..NUM_CELLS {
            for p2 in p1 + 1..NUM_CELLS {
                for w in 1..NUM_CELLS {
                    if w == p1 || w == p2 { continue; }
                    for g in 1..NUM_CELLS {
                        if g == p1 || g == p2 || g == w { continue; }
                        let pit = (1u16 << p1) | (1u16 << p2);
                        let breeze = neighbours(p1) | neighbours(p2);
                        let stench = neighbours(w) | (1u16 << w);
                        layouts.push(Layout { pit, wumpus: w as u8, gold: g as u8, breeze, stench });
                    }
                }
            }
        }
        debug_assert_eq!(layouts.len(), 16_380);
        Ok(WumpusWorld { layouts, discount })
    }

    pub fn num_layouts(&self) -> usize { self.layouts.len() }

    /// (pit bitmask, wumpus cell, gold cell) of a layout.
    pub fn layout(&self, l: usize) -> (u16, u8, u8) {
        let x = &self.layouts[l];
        (x.pit, x.wumpus, x.gold)
    }

    #[inline]
    fn percepts(&self, l: usize, h: &Hunter, bump: bool, scream: bool) -> u8 {
        if h.done { return GAME_OVER; }
        let x = &self.layouts[l];
        let c = h.cell;
        ((x.stench >> c) & 1) as u8 + 2 * ((x.breeze >> c) & 1) as u8 + 4 * (x.gold == c) as u8
            + 8 * bump as u8 + 16 * scream as u8
    }

    /// o_0: the percepts of the start cell.
    pub fn initial_observation(&self, l: usize) -> u8 {
        self.percepts(l, &Hunter::START, false, false)
    }

    /// One step of the rules (section 1): (next hunter, observation o_{t+1}, reward r_t).
    #[inline]
    pub fn step(&self, l: usize, h: Hunter, action: u8) -> (Hunter, u8, f64) {
        if h.done { return (h, GAME_OVER, 0.0); }
        let lay = &self.layouts[l];
        let (x, y) = ((h.cell % 4) as i32, (h.cell / 4) as i32);
        let (dx, dy) = DELTA[h.heading as usize];
        let forward = action == FORWARD;
        let (nx, ny) = (x + dx, y + dy);
        let inside = (0..GRID).contains(&nx) && (0..GRID).contains(&ny);
        let bump = forward && !inside;
        let cell = if forward && inside { (nx + GRID * ny) as u8 } else { h.cell };
        let heading = match action {
            TURN_LEFT => (h.heading + 1) % 4,
            TURN_RIGHT => (h.heading + 3) % 4,
            _ => h.heading,
        };
        let shoot = action == SHOOT && h.arrow;
        let (wx, wy) = ((lay.wumpus % 4) as i32, (lay.wumpus / 4) as i32);
        let ahead = (dx != 0 && wy == y && (wx - x) * dx > 0) || (dy != 0 && wx == x && (wy - y) * dy > 0);
        let scream = shoot && h.alive && ahead;
        let alive = h.alive && !scream;
        let death = forward && (((lay.pit >> cell) & 1) == 1 || (alive && lay.wumpus == cell));
        let win = action == GRAB && lay.gold == h.cell;
        let reward = (if shoot { -10.0 } else { -1.0 }) + 1000.0 * win as u8 as f64 - 1000.0 * death as u8 as f64;
        let next = Hunter { cell, heading, arrow: h.arrow && !shoot, alive, done: death || win };
        let obs = self.percepts(l, &next, bump, scream);
        (next, obs, reward)
    }

    /// The uniform prior conditioned on o_0 (section 2).
    pub fn initial_mask(&self, observation: u8) -> Result<Mask, String> {
        let mut mask = Mask::empty();
        for l in 0..self.num_layouts() {
            if self.initial_observation(l) == observation { mask.set(l); }
        }
        if mask.is_empty() { return Err(format!("no layout emits the initial observation {observation}")); }
        Ok(mask)
    }

    /// One exact filter step with (a, o): the consistent layouts and the shared next hunter state.
    pub fn filter(&self, mask: &Mask, h: Hunter, action: u8, observation: u8) -> Result<(Mask, Hunter), String> {
        let mut next = Mask::empty();
        let mut hunter = None;
        for l in mask.iter() {
            let (n, o, _) = self.step(l, h, action);
            if o == observation {
                next.set(l);
                hunter.get_or_insert(n);
            }
        }
        match hunter {
            Some(n) => Ok((next, n)),
            None => Err(format!("observation {observation} after action {action} is inconsistent with every layout: \
                                 simulator and filter disagree")),
        }
    }

    /// The initial masks of B games (section 7), on rayon threads.
    pub fn initial_masks(&self, observations: &[u8]) -> Result<Vec<Mask>, String> {
        observations.par_iter().enumerate()
            .map(|(i, &o)| self.initial_mask(o).map_err(|e| format!("game {i}: {e}")))
            .collect()
    }

    /// One exact filter step of B games (section 7), on rayon threads; an error names its game.
    pub fn filter_all(&self, masks: &[Mask], hunters: &[Hunter], actions: &[u8], observations: &[u8])
                      -> Result<(Vec<Mask>, Vec<Hunter>), String> {
        let batch = masks.len();
        if hunters.len() != batch || actions.len() != batch || observations.len() != batch {
            return Err(format!("need {batch} hunters, actions and observations, got {}, {} and {}", hunters.len(),
                               actions.len(), observations.len()));
        }
        let next: Vec<(Mask, Hunter)> = (0..batch).into_par_iter()
            .map(|i| self.filter(&masks[i], hunters[i], actions[i], observations[i])
                .map_err(|e| format!("game {i}: {e}")))
            .collect::<Result<_, String>>()?;
        Ok(next.into_iter().unzip())
    }

    /// The layout counts of B beliefs (section 7), on rayon threads.
    pub fn counts_all(&self, masks: &[Mask]) -> Vec<Counts> {
        masks.par_iter().map(|m| self.counts(m)).collect()
    }

    /// The layout counts of a belief (section 7).
    pub fn counts(&self, mask: &Mask) -> Counts {
        let mut c = Counts { layouts: 0, pit: [0; NUM_CELLS], wumpus: [0; NUM_CELLS], gold: [0; NUM_CELLS] };
        for l in mask.iter() {
            let x = &self.layouts[l];
            c.layouts += 1;
            let mut pits = x.pit;
            while pits != 0 {
                c.pit[pits.trailing_zeros() as usize] += 1;
                pits &= pits - 1;
            }
            c.wumpus[x.wumpus as usize] += 1;
            c.gold[x.gold as usize] += 1;
        }
        c
    }

    /// Exact beliefs along recorded episodes (section 7): initial observations (B,), actions and observations
    /// (B, T) row-major. Rows are filtered on rayon threads; an inconsistent observation is an error naming its row
    /// and step.
    pub fn filter_episodes(&self, initial: &[u8], actions: &[u8], observations: &[u8], steps: usize)
                           -> Result<EpisodeBeliefs, String> {
        let batch = initial.len();
        if actions.len() != batch * steps || observations.len() != batch * steps {
            return Err(format!("need actions and observations of {batch} x {steps}, got {} and {}", actions.len(),
                               observations.len()));
        }
        let rows: Vec<Vec<(Counts, Hunter)>> = (0..batch).into_par_iter().map(|i| {
            let mut mask = self.initial_mask(initial[i]).map_err(|e| format!("episode {i}: {e}"))?;
            let mut hunter = Hunter::START;
            let mut out = Vec::with_capacity(steps + 1);
            out.push((self.counts(&mask), hunter));
            for t in 0..steps {
                let (next, h) = self.filter(&mask, hunter, actions[i * steps + t], observations[i * steps + t])
                    .map_err(|e| format!("episode {i}, step {t}: {e}"))?;
                (mask, hunter) = (next, h);
                out.push((self.counts(&mask), hunter));
            }
            Ok(out)
        }).collect::<Result<_, String>>()?;
        let (counts, hunters) = rows.into_iter().flatten().unzip();
        Ok(EpisodeBeliefs { steps: steps + 1, counts, hunters })
    }

    /// The outcome of every (running hunter state h, action a, layout l), section 5.
    pub fn outcomes(&self) -> Outcomes {
        let num_l = self.num_layouts();
        let mut data = vec![0u32; (HUNTER_STATES - 1) * NUM_ACTIONS * num_l];
        data.par_chunks_mut(NUM_ACTIONS * num_l).enumerate().for_each(|(h, chunk)| {
            let hunter = Hunter::from_index(h);
            for a in 0..NUM_ACTIONS {
                for l in 0..num_l {
                    let (n, o, r) = self.step(l, hunter, a as u8);
                    let code = REWARDS.iter().position(|&v| v == r)
                        .unwrap_or_else(|| panic!("reward {r} is not one of the rules' rewards {REWARDS:?}"));
                    chunk[a * num_l + l] = n.index() as u32 | (o as u32) << 9 | (code as u32) << 15;
                }
            }
        });
        Outcomes { num_layouts: num_l, data }
    }

    /// V_k(l, h) for k = 0..horizon (section 4), by backward induction over the outcome table.
    pub fn full_information_values(&self, outcomes: &Outcomes, horizon: usize) -> FullInfo {
        let num_l = self.num_layouts();
        let running = HUNTER_STATES - 1;
        let plane = HUNTER_STATES * num_l;
        let mut values = vec![0f32; (horizon + 1) * plane];
        let (mut value, mut next) = (vec![0f64; plane], vec![0f64; plane]);   // (h, l); the game-over row stays 0
        for k in 1..=horizon {
            next.par_chunks_mut(num_l).enumerate().for_each(|(h, out)| {
                if h == running { return; }
                out.fill(f64::NEG_INFINITY);
                for a in 0..NUM_ACTIONS {
                    let row = outcomes.row(Hunter::from_index(h), a as u8);
                    for (l, (o, &e)) in out.iter_mut().zip(row).enumerate() {
                        let (n, _, r) = Outcomes::decode(e);
                        let q = r + self.discount * value[n * num_l + l];
                        if q > *o { *o = q; }
                    }
                }
            });
            std::mem::swap(&mut value, &mut next);
            for (o, v) in values[k * plane..(k + 1) * plane].iter_mut().zip(&value) { *o = *v as f32; }
        }
        FullInfo { horizon, num_layouts: num_l, values }
    }
}

/// Every reward the rules pay (section 1): game over, step, shot, win (step + gold), death (step + death).
const REWARDS: [f64; 5] = [0.0, -1.0, -10.0, 999.0, -1001.0];

/// The outcome table (section 5): (next hunter index, observation, reward code) of every (running hunter state,
/// action, layout), packed in a u32 (bits 0-8, 9-14, 15-17), stored (h, a, l): 84 MB.
pub struct Outcomes {
    num_layouts: usize,
    data: Vec<u32>,
}

impl Outcomes {
    /// The outcomes of a running hunter state and an action over all layouts.
    #[inline]
    pub fn row(&self, h: Hunter, a: u8) -> &[u32] {
        debug_assert!(!h.done);
        let start = (h.index() * NUM_ACTIONS + a as usize) * self.num_layouts;
        &self.data[start..start + self.num_layouts]
    }

    /// (next hunter index, observation, reward).
    #[inline]
    pub fn decode(e: u32) -> (usize, usize, f64) {
        ((e & 0x1ff) as usize, ((e >> 9) & 0x3f) as usize, REWARDS[(e >> 15) as usize])
    }
}

/// The full-information values V_k(l, h) (section 4), float32, stored (k, h, l): for one k and one next hunter
/// state, a branch's consistent layouts (increasing l) read contiguous memory.
pub struct FullInfo {
    pub horizon: usize,
    num_layouts: usize,
    values: Vec<f32>,
}

impl FullInfo {
    #[inline]
    pub fn get(&self, k: usize, l: usize, h: usize) -> f32 {
        self.values[(k * HUNTER_STATES + h) * self.num_layouts + l]
    }

    /// V_k as a (257, L) row-major slice.
    #[inline]
    pub fn plane(&self, k: usize) -> &[f32] {
        let size = HUNTER_STATES * self.num_layouts;
        &self.values[k * size..(k + 1) * size]
    }

    /// The table in planning/wumpus_exact_model.py's former order (k, l, h), flat (differential tests).
    pub fn to_klh(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.values.len());
        for k in 0..=self.horizon {
            for l in 0..self.num_layouts {
                for h in 0..HUNTER_STATES { out.push(self.get(k, l, h)); }
            }
        }
        out
    }
}

/// A set of layouts (section 2).
#[derive(Clone, PartialEq, Eq)]
pub struct Mask(Box<[u64; MASK_WORDS]>);

impl Mask {
    pub fn empty() -> Self { Mask(Box::new([0u64; MASK_WORDS])) }
    #[inline]
    pub fn set(&mut self, l: usize) { self.0[l >> 6] |= 1u64 << (l & 63); }
    #[inline]
    pub fn get(&self, l: usize) -> bool { (self.0[l >> 6] >> (l & 63)) & 1 == 1 }
    pub fn count(&self) -> u32 { self.0.iter().map(|w| w.count_ones()).sum() }
    pub fn is_empty(&self) -> bool { self.0.iter().all(|&w| w == 0) }
    /// The mask of a (L,) bool row (section 7); a row longer than the mask's capacity is an error.
    pub fn from_bools(row: &[bool]) -> Result<Mask, String> {
        if row.len() > MASK_WORDS * 64 {
            return Err(format!("a mask row holds at most {} layouts, got {}", MASK_WORDS * 64, row.len()));
        }
        let mut m = Mask::empty();
        for (w, chunk) in row.chunks(64).enumerate() {
            m.0[w] = chunk.iter().enumerate().fold(0u64, |word, (b, &set)| word | (set as u64) << b);
        }
        Ok(m)
    }

    /// Writes the mask into a (L,) bool row (section 7).
    pub fn write_bools(&self, row: &mut [bool]) {
        for (l, out) in row.iter_mut().enumerate() { *out = self.get(l); }
    }

    /// Masks of B bool rows of `num_layouts` entries, row-major (section 7), on rayon threads.
    pub fn from_bool_rows(flat: &[bool], num_layouts: usize) -> Result<Vec<Mask>, String> {
        if num_layouts == 0 || flat.len() % num_layouts != 0 {
            return Err(format!("{} entries are not whole rows of {num_layouts} layouts", flat.len()));
        }
        flat.par_chunks(num_layouts).map(Mask::from_bools).collect()
    }

    /// B bool rows of `num_layouts` entries, row-major (section 7), on rayon threads.
    pub fn to_bool_rows(masks: &[Mask], num_layouts: usize) -> Vec<bool> {
        let mut flat = vec![false; masks.len() * num_layouts];
        if num_layouts > 0 {
            flat.par_chunks_mut(num_layouts).zip(masks.par_iter()).for_each(|(row, m)| m.write_bools(row));
        }
        flat
    }

    /// Indices of the set layouts in increasing order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(i, &word)| {
            let mut w = word;
            std::iter::from_fn(move || {
                if w == 0 { return None; }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(i * 64 + b)
            })
        })
    }
}

/// Leaf estimator of the exact model (section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    FullInfo,
    Zero,
    Rollout(u32),
}

impl Leaf {
    /// From planning/wumpus_exact_model.py's names: "full_info", "zero", "rollout" (rollouts > 0 exactly then).
    pub fn parse(name: &str, rollouts: u32) -> Result<Leaf, String> {
        match (name, rollouts) {
            ("full_info", 0) => Ok(Leaf::FullInfo),
            ("zero", 0) => Ok(Leaf::Zero),
            ("rollout", k) if k > 0 => Ok(Leaf::Rollout(k)),
            _ => Err(format!("leaf must be full_info, zero or rollout, with rollouts > 0 exactly for rollout; \
                              got {name}, {rollouts}")),
        }
    }
}

/// A belief node: its layouts (materialised lazily from the parent's), the hunter's state and the steps left.
pub struct BeliefNode {
    pub mask: Option<Mask>,
    pub hunter: Hunter,
    pub steps: u16,
    parent: u32,
    action: u8,
    observation: u8,
}

impl BeliefNode {
    pub fn root(mask: Mask, hunter: Hunter, steps: u16) -> Self {
        BeliefNode { mask: Some(mask), hunter, steps, parent: u32::MAX, action: 0, observation: 0 }
    }
}

/// One expansion's exact quantities (section 3), also exposed for the differential tests.
pub struct Expanded {
    pub rewards: Vec<f64>,        // (A,)
    pub probs: Vec<f64>,          // (A, O)
    pub values: Vec<f64>,         // (A, O)
    pub hunters: Vec<Hunter>,     // (A, O); the parent's hunter on empty branches
}

/// The exact-belief planning model (section 3).
pub struct ExactWumpusModel {
    pub world: WumpusWorld,
    pub leaf: Leaf,
    outcomes: Outcomes,
    full_info: Option<FullInfo>,
    pub max_steps: u16,
}

impl ExactWumpusModel {
    pub fn new(world: WumpusWorld, leaf: Leaf, max_steps: u16) -> Result<Self, String> {
        if max_steps < 1 { return Err(format!("max_steps must be >= 1, got {max_steps}")); }
        let outcomes = world.outcomes();
        let full_info = (leaf == Leaf::FullInfo).then(|| world.full_information_values(&outcomes, max_steps as usize));
        Ok(ExactWumpusModel { world, leaf, outcomes, full_info, max_steps })
    }

    pub fn full_info(&self) -> Option<&FullInfo> { self.full_info.as_ref() }

    /// Mean discounted return of the default policy (section 3) from `hunter` with `horizon` steps, over layouts.
    fn rollout(&self, layouts: &[u16], hunter: Hunter, horizon: u16, rng: &mut Rng) -> f64 {
        let mut total = 0.0;
        for &l in layouts {
            let l = l as usize;
            let (_, _, gold) = self.world.layout(l);
            let (mut h, mut weight, mut ret) = (hunter, 1.0, 0.0);
            for _ in 0..horizon {
                if h.done { break; }
                let mut allowed = [FORWARD, TURN_LEFT, TURN_RIGHT, 0, 0];
                let mut n = 3;
                if gold == h.cell { allowed[n] = GRAB; n += 1; }
                if h.arrow { allowed[n] = SHOOT; n += 1; }
                let a = allowed[rng.below(n as u64) as usize];
                let (next, _, r) = self.world.step(l, h, a);
                ret += weight * r;
                weight *= self.world.discount;
                h = next;
            }
            total += ret;
        }
        total / layouts.len() as f64
    }

    /// R(b, a), P(o | b, a), the children's leaf values and hunter states of a node with layouts `mask`
    /// (section 3).
    pub fn expand_mask(&self, mask: &Mask, hunter: Hunter, steps: u16, rng: &mut Rng) -> Result<Expanded, String> {
        if steps > self.max_steps {
            return Err(format!("a node has {steps} steps left, more than the window of {}", self.max_steps));
        }
        let count = mask.count();
        if count == 0 { return Err("a node has no consistent layout".into()); }
        let count = count as f64;
        let in_window = steps > 0;
        let child_steps = steps.saturating_sub(1);
        let mut e = Expanded { rewards: Vec::with_capacity(NUM_ACTIONS),
                               probs: Vec::with_capacity(NUM_ACTIONS * NUM_OBSERVATIONS),
                               values: Vec::with_capacity(NUM_ACTIONS * NUM_OBSERVATIONS),
                               hunters: Vec::with_capacity(NUM_ACTIONS * NUM_OBSERVATIONS) };
        if hunter.done {
            // Absorbing (section 1): every layout gives (the same state, GAME_OVER, 0) under every action.
            for _ in 0..NUM_ACTIONS {
                e.rewards.push(0.0);
                for o in 0..NUM_OBSERVATIONS {
                    e.probs.push(if o == GAME_OVER as usize { 1.0 } else { 0.0 });
                    e.values.push(0.0);
                    e.hunters.push(hunter);
                }
            }
            return Ok(e);
        }
        let mut per_obs: Vec<Vec<u16>> = vec![Vec::new(); NUM_OBSERVATIONS];
        let plane = self.full_info.as_ref().map(|t| t.plane(child_steps as usize));
        for a in 0..NUM_ACTIONS as u8 {
            let row = self.outcomes.row(hunter, a);
            let mut branch = [0u32; NUM_OBSERVATIONS];
            let mut value_sum = [0f64; NUM_OBSERVATIONS];
            let mut first = [u32::MAX; NUM_OBSERVATIONS];
            let mut reward_sum = 0.0;
            for v in per_obs.iter_mut() { v.clear(); }
            for l in mask.iter() {
                let (n, o, r) = Outcomes::decode(row[l]);
                reward_sum += r;
                branch[o] += 1;
                if first[o] == u32::MAX { first[o] = l as u32; }
                if let Some(values) = plane { value_sum[o] += values[n * self.world.num_layouts() + l] as f64; }
                if let Leaf::Rollout(_) = self.leaf { per_obs[o].push(l as u16); }
            }
            e.rewards.push(if in_window { reward_sum / count } else { 0.0 });
            for o in 0..NUM_OBSERVATIONS {
                e.probs.push(branch[o] as f64 / count);
                // Every layout of a branch gives the same next hunter state (section 2): the smallest one's.
                let child = if branch[o] > 0 { self.world.step(first[o] as usize, hunter, a).0 } else { hunter };
                let live = branch[o] > 0 && !child.done && child_steps > 0;
                let value = if !live { 0.0 } else {
                    match self.leaf {
                        Leaf::FullInfo => value_sum[o] / branch[o] as f64,
                        Leaf::Zero => 0.0,
                        Leaf::Rollout(k) => {
                            let pool = &per_obs[o];
                            let draws: Vec<u16> = (0..k).map(|_| pool[rng.below(pool.len() as u64) as usize]).collect();
                            self.rollout(&draws, child, child_steps, rng)
                        }
                    }
                };
                e.values.push(value);
                e.hunters.push(child);
            }
        }
        Ok(e)
    }
}

impl NativeModel for ExactWumpusModel {
    type Node = BeliefNode;

    fn expand(&self, nodes: &mut Vec<BeliefNode>, handle: usize, rng: &mut Rng,
              out: &mut NativeExpansion<BeliefNode>) -> Result<(), String> {
        if nodes[handle].mask.is_none() {
            let (p, a, o) = (nodes[handle].parent as usize, nodes[handle].action, nodes[handle].observation);
            let parent_mask = nodes[p].mask.as_ref().ok_or("a lazy node's parent has no materialised mask")?;
            let mask = if nodes[p].hunter.done {
                parent_mask.clone()     // absorbing: the only branch is GAME_OVER with every layout
            } else {
                let row = self.outcomes.row(nodes[p].hunter, a);
                let mut m = Mask::empty();
                for l in parent_mask.iter() { if Outcomes::decode(row[l]).1 == o as usize { m.set(l); } }
                m
            };
            if mask.is_empty() { return Err("an expanded node has no consistent layout".into()); }
            nodes[handle].mask = Some(mask);
        }
        let node = &nodes[handle];
        let e = self.expand_mask(node.mask.as_ref().expect("materialised above"), node.hunter, node.steps, rng)?;
        let child_steps = node.steps.saturating_sub(1);
        out.children.clear();
        for (row, &hunter) in e.hunters.iter().enumerate() {
            out.children.push(Some(BeliefNode { mask: None, hunter, steps: child_steps, parent: handle as u32,
                                                action: (row / NUM_OBSERVATIONS) as u8,
                                                observation: (row % NUM_OBSERVATIONS) as u8 }));
        }
        out.rewards = e.rewards;
        out.probs = e.probs;
        out.values = e.values;
        Ok(())
    }
}

/// The exact-belief planner of a batch of games (section 3): the exact filter of every game and one search per
/// decision over all of them (tree.rs, search_native; keyed streams (seed, search, game)).
pub struct ExactWumpusPlanner {
    pub model: ExactWumpusModel,
    pub cfg: TreeConfig,
    seed: u64,
    searches: u64,
    games: Vec<(Mask, Hunter)>,
    steps: u16,
}

/// A decision of every game: the search result rows, and which games were searched.
pub struct Decision {
    pub result: SearchResult,
    pub searched: Vec<bool>,
}

impl ExactWumpusPlanner {
    pub fn new(model: ExactWumpusModel, cfg: TreeConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        if cfg.num_actions != NUM_ACTIONS || cfg.num_observations != NUM_OBSERVATIONS
           || cfg.discount != model.world.discount {
            return Err(format!("tree config ({}, {}, {}) does not match Wumpus ({NUM_ACTIONS}, {NUM_OBSERVATIONS}, {})",
                               cfg.num_actions, cfg.num_observations, cfg.discount, model.world.discount));
        }
        Ok(ExactWumpusPlanner { model, cfg, seed, searches: 0, games: Vec::new(), steps: 0 })
    }

    pub fn num_games(&self) -> usize { self.games.len() }
    pub fn steps_left(&self) -> u16 { self.steps }
    pub fn rng_state(&self) -> (u64, u64) { (self.seed, self.searches) }
    pub fn set_rng_state(&mut self, seed: u64, searches: u64) { self.seed = seed; self.searches = searches; }

    pub fn game(&self, i: usize) -> Result<(&Mask, Hunter), String> {
        self.games.get(i).map(|(m, h)| (m, *h)).ok_or_else(|| format!("game {i} out of range ({})", self.games.len()))
    }

    /// New games from their o_0 (steps left = the window).
    pub fn reset(&mut self, observations: &[u8]) -> Result<(), String> {
        self.games = observations.iter()
            .map(|&o| self.model.world.initial_mask(o).map(|m| (m, Hunter::START)))
            .collect::<Result<_, _>>()?;
        self.steps = self.model.max_steps;
        Ok(())
    }

    /// One exact filter step of every game.
    pub fn update(&mut self, actions: &[u8], observations: &[u8]) -> Result<(), String> {
        if actions.len() != self.games.len() || observations.len() != self.games.len() {
            return Err(format!("update needs {} actions and observations, got {} and {}", self.games.len(),
                               actions.len(), observations.len()));
        }
        if self.steps == 0 { return Err("update() past the end of the window".into()); }
        let world = &self.model.world;
        self.games = self.games.par_iter().zip(actions.par_iter().zip(observations.par_iter()))
            .map(|((m, h), (&a, &o))| {
                if a as usize >= NUM_ACTIONS { return Err(format!("action {a} out of range")); }
                world.filter(m, *h, a, o)
            })
            .collect::<Result<_, _>>()?;
        self.steps -= 1;
        Ok(())
    }

    /// One search per running game (a finished game, or one with no step left, is absorbing: it is not searched,
    /// its Q values and visit counts are 0 and its policy row is one-hot on FORWARD, an arbitrary action that the
    /// rules turn into a no-op of reward 0). mean_depth is NaN when no game was searched.
    pub fn search(&mut self, temperature: f64) -> Result<Decision, String> {
        if self.games.is_empty() { return Err("search() before reset()".into()); }
        let searched: Vec<bool> = self.games.iter().map(|(_, h)| !h.done && self.steps > 0).collect();
        let roots: Vec<BeliefNode> = self.games.iter().zip(&searched).filter(|(_, &s)| s)
            .map(|((m, h), _)| BeliefNode::root(m.clone(), *h, self.steps)).collect();
        // Keys: (seed, search, game index), so a game's stream does not depend on which other games still run.
        let index: Vec<u64> = searched.iter().enumerate().filter(|(_, &s)| s).map(|(i, _)| i as u64).collect();
        let summaries: Vec<RootSummary> = roots.into_par_iter().zip(index.into_par_iter())
            .map(|(root, i)| search_native_root(&self.cfg, &self.model, root, [self.seed, self.searches, i]))
            .collect::<Result<_, _>>()?;
        self.searches += 1;
        let num_a = NUM_ACTIONS;
        let run = combine(&summaries, num_a, temperature)?;
        let mut result = SearchResult { policy: Vec::new(), visit_counts: Vec::new(), q_values: Vec::new(),
                                        mean_depth: run.mean_depth, max_depth: run.max_depth,
                                        max_pruned_mass: run.max_pruned_mass };
        let mut j = 0;
        for &s in &searched {
            if s {
                result.policy.extend_from_slice(&run.policy[j * num_a..(j + 1) * num_a]);
                result.visit_counts.extend_from_slice(&run.visit_counts[j * num_a..(j + 1) * num_a]);
                result.q_values.extend_from_slice(&run.q_values[j * num_a..(j + 1) * num_a]);
                j += 1;
            } else {
                result.policy.extend((0..num_a).map(|a| if a == FORWARD as usize { 1.0 } else { 0.0 }));
                result.visit_counts.extend(std::iter::repeat_n(0.0, num_a));
                result.q_values.extend(std::iter::repeat_n(0.0, num_a));
            }
        }
        Ok(Decision { result, searched })
    }
}

/// B independent games in lock-step (section 6): domain/wumpus.py's WumpusSimulator with device-independent draws.
pub struct WumpusSimulator {
    world: WumpusWorld,
    pub max_steps: u16,
    seed: u64,
    resets: u64,
    pub layouts: Vec<u16>,
    pub hunters: Vec<Hunter>,
    pub elapsed: u16,
}

/// What one step returns: o_{t+1}, r_t and whether the window ended.
pub struct SimStep {
    pub observations: Vec<u8>,
    pub rewards: Vec<f64>,
    pub truncated: bool,
}

impl WumpusSimulator {
    pub fn new(batch_size: usize, max_steps: u16, seed: u64) -> Result<Self, String> {
        if batch_size < 1 || max_steps < 1 {
            return Err(format!("batch_size and max_steps must be >= 1, got {batch_size}, {max_steps}"));
        }
        Ok(WumpusSimulator { world: WumpusWorld::new(0.5)?, max_steps, seed, resets: 0,
                             layouts: vec![0; batch_size], hunters: vec![Hunter::START; batch_size], elapsed: 0 })
    }

    pub fn batch_size(&self) -> usize { self.layouts.len() }

    /// (seed, resets so far): with the hidden state, the simulator's whole state.
    pub fn rng_state(&self) -> (u64, u64) { (self.seed, self.resets) }

    /// New uniformly random layouts in every row (row i of reset r draws from the stream (seed, r, i)); o_0.
    pub fn reset(&mut self) -> Vec<u8> {
        let n = self.world.num_layouts() as u64;
        for (i, l) in self.layouts.iter_mut().enumerate() {
            *l = Rng::from_key(&[self.seed, self.resets, i as u64]).below(n) as u16;
        }
        self.resets += 1;
        self.hunters.iter_mut().for_each(|h| *h = Hunter::START);
        self.elapsed = 0;
        self.layouts.iter().map(|&l| self.world.initial_observation(l as usize)).collect()
    }

    /// Advances every row by one step; finished games stay absorbed.
    pub fn step(&mut self, actions: &[u8]) -> Result<SimStep, String> {
        if actions.len() != self.batch_size() {
            return Err(format!("need {} actions, got {}", self.batch_size(), actions.len()));
        }
        if let Some(a) = actions.iter().find(|&&a| a as usize >= NUM_ACTIONS) {
            return Err(format!("action {a} out of range [0, {NUM_ACTIONS})"));
        }
        if self.elapsed >= self.max_steps { return Err("step() called after max_steps; call reset() first".into()); }
        let (mut observations, mut rewards) = (Vec::with_capacity(actions.len()), Vec::with_capacity(actions.len()));
        for ((h, &l), &a) in self.hunters.iter_mut().zip(&self.layouts).zip(actions) {
            let (n, o, r) = self.world.step(l as usize, *h, a);
            *h = n;
            observations.push(o);
            rewards.push(r);
        }
        self.elapsed += 1;
        Ok(SimStep { observations, rewards, truncated: self.elapsed >= self.max_steps })
    }

    /// Restores a state written by rng_state() and the public fields.
    pub fn restore(&mut self, seed: u64, resets: u64, layouts: Vec<u16>, hunters: Vec<Hunter>, elapsed: u16)
                   -> Result<(), String> {
        if layouts.len() != self.batch_size() || hunters.len() != self.batch_size() || elapsed > self.max_steps
           || layouts.iter().any(|&l| l as usize >= self.world.num_layouts()) {
            return Err("simulator state does not match this simulator".into());
        }
        (self.seed, self.resets, self.layouts, self.hunters, self.elapsed) = (seed, resets, layouts, hunters, elapsed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_table_matches_the_domain() {
        let world = WumpusWorld::new(0.99).unwrap();
        assert_eq!(world.num_layouts(), 16_380);
        // The first layouts of _enumerate_layouts: pits (1, 2), wumpus 3, gold 4, 5, ...
        assert_eq!(world.layout(0), ((1 << 1) | (1 << 2), 3, 4));
        assert_eq!(world.layout(1), ((1 << 1) | (1 << 2), 3, 5));
        assert_eq!(world.layout(16_379), ((1 << 14) | (1 << 15), 13, 12));
    }

    #[test]
    fn mask_iteration_is_ordered_and_complete() {
        let mut m = Mask::empty();
        for l in [0, 63, 64, 1000, 16_379] { m.set(l); }
        assert_eq!(m.iter().collect::<Vec<_>>(), vec![0, 63, 64, 1000, 16_379]);
        assert_eq!(m.count(), 5);
    }

    #[test]
    fn filtering_never_loses_the_true_layout() {
        let world = WumpusWorld::new(0.99).unwrap();
        let mut rng = Rng::from_key(&[11]);
        for _ in 0..50 {
            let truth = rng.below(16_380) as usize;
            let mut mask = world.initial_mask(world.initial_observation(truth)).unwrap();
            let mut h = Hunter::START;
            for _ in 0..30 {
                let a = rng.below(5) as u8;
                let (n, o, _) = world.step(truth, h, a);
                let (m, hn) = world.filter(&mask, h, a, o).unwrap();
                assert!(m.get(truth));
                assert_eq!(hn, n);
                mask = m;
                h = n;
            }
        }
    }

    #[test]
    fn counts_are_the_layout_tallies() {
        let world = WumpusWorld::new(0.99).unwrap();
        let mut all = Mask::empty();
        for l in 0..world.num_layouts() { all.set(l); }
        let c = world.counts(&all);
        assert_eq!(c.layouts, 16_380);
        assert_eq!((c.pit[0], c.wumpus[0], c.gold[0]), (0, 0, 0));       // nothing on the start cell
        // By symmetry every other cell holds a pit in 2/15, the wumpus and the gold in 1/15 of the layouts.
        for cell in 1..NUM_CELLS {
            assert_eq!((c.pit[cell], c.wumpus[cell], c.gold[cell]), (2_184, 1_092, 1_092));
        }
        let quiet = world.initial_mask(0).unwrap();
        let q = world.counts(&quiet);
        assert_eq!(q.layouts, quiet.count());
        assert_eq!((q.pit[1], q.pit[4], q.wumpus[1], q.wumpus[4]), (0, 0, 0, 0));   // no breeze, no stench at c = 0
    }

    #[test]
    fn bool_rows_round_trip() {
        let mut m = Mask::empty();
        for l in [0, 5, 63, 64, 127, 8_000, 16_379] { m.set(l); }
        let mut row = vec![false; 16_380];
        m.write_bools(&mut row);
        assert_eq!(row.iter().filter(|&&b| b).count(), 7);
        assert!(Mask::from_bools(&row).unwrap() == m);
        assert!(Mask::from_bools(&vec![false; MASK_WORDS * 64 + 1]).is_err());
    }

    #[test]
    fn episode_filter_equals_the_step_by_step_filter() {
        let world = WumpusWorld::new(0.99).unwrap();
        let (batch, steps) = (12, 25);
        let mut rng = Rng::from_key(&[5]);
        let (mut initial, mut actions, mut observations, mut expected) = (vec![], vec![], vec![], vec![]);
        for _ in 0..batch {
            let truth = rng.below(16_380) as usize;
            let o0 = world.initial_observation(truth);
            initial.push(o0);
            let mut mask = world.initial_mask(o0).unwrap();
            let mut h = Hunter::START;
            expected.push((world.counts(&mask), h));
            for _ in 0..steps {
                let a = rng.below(5) as u8;
                let (n, o, _) = world.step(truth, h, a);
                actions.push(a);
                observations.push(o);
                let (m, hn) = world.filter(&mask, h, a, o).unwrap();
                (mask, h) = (m, hn);
                expected.push((world.counts(&mask), h));
                assert_eq!(h, n);
            }
        }
        let got = world.filter_episodes(&initial, &actions, &observations, steps).unwrap();
        assert_eq!(got.steps, steps + 1);
        assert_eq!(got.counts, expected.iter().map(|e| e.0).collect::<Vec<_>>());
        assert_eq!(got.hunters, expected.iter().map(|e| e.1).collect::<Vec<_>>());
        // An observation no layout emits names its row and step.
        let mut bad = observations.clone();
        bad[3 * steps + 2] = GAME_OVER - 1;
        let err = world.filter_episodes(&initial, &actions, &bad, steps).err().unwrap();
        assert!(err.starts_with("episode 3, step 2"), "{err}");
    }
}
