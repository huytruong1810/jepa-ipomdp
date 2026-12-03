# ABSOLUTE PATH: src/ipomdp/domain/tiger.py
# ==============================================================================
# CANONICAL TIGER POMDP (Kaelbling, Littman & Cassandra, 1998)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Verbatim Reproduction of the Reference Specification:
#    - The model below reproduces Cassandra's reference file `tiger.95.POMDP`
#      (https://www.pomdp.org/examples/tiger.95.POMDP) entry for entry:
#         discount: 0.95
#         start:    0.5 0.5
#         T:listen      identity      O:listen      [[0.85, 0.15], [0.15, 0.85]]
#         T:open-left   uniform       O:open-left   uniform
#         T:open-right  uniform       O:open-right  uniform
#         R:listen -1 ; R:open-<door> +10 if the tiger is behind the other door, -100 otherwise.
#    - Nothing may be added to or changed in this domain: published optimal values
#      (V*(b0) = 19.37 for gamma = 0.95) are only comparable for the exact model.
#    - Since the Rust migration (2026-12) the tables are written once, in rust/ipomdp-core/src/tiger.rs, and this
#      module wraps them; tests/test_domain.py checks them against the reference file entry for entry.
#
# 2. Consequences That Earlier Iterations Got Wrong (kept here as guard rails):
#    - There is NO observation at t = 0. The agent acts first, from b0 = (0.5, 0.5).
#      Emitting a growl at reset hands the agent a free 85%-accurate observation.
#    - After OPEN_LEFT / OPEN_RIGHT the tiger is re-placed uniformly AND the observation is
#      uniform, i.e. carries no information. The belief after any door opening is exactly
#      b0 regardless of the observation received.
#    - The problem is continuing (infinite horizon, discounted). Opening a door is not a
#      terminal event; any episode boundary used for training is an artificial truncation.
#
# 3. The Two-Agent Game Lives Elsewhere:
#    - The multi-agent tiger game of Gmytrasiewicz & Doshi (2005) adds creak observations that depend on the other
#      agent's action. Its joint tables are domain/multiagent_tiger.py (Table 1 of the paper, entry by entry); this
#      module stays the canonical single-agent model. The two are tied by a test: folding an always-listening other
#      agent into the two-agent tables reproduces this model's values (tests/test_interactive.py).
# ==============================================================================

from enum import IntEnum

import torch

from .. import _core
from .pomdp import FinitePOMDP

# The two-agent tables (multiagent_tiger.py) read these literals until they move to Rust with the I-POMDP folds;
# build_tiger_pomdp checks them against the Rust tables, so the two copies cannot drift. Both 0.85 and 0.15 are
# written out (1 - 0.85 is 0.15000000000000002).
LISTEN_ACCURACY = 0.85
LISTEN_ERROR = 0.15
LISTEN_REWARD = -1.0
TREASURE_REWARD = 10.0
TIGER_REWARD = -100.0
DISCOUNT = 0.95


class TigerState(IntEnum):
    """Hidden tiger location."""

    TIGER_LEFT = 0
    TIGER_RIGHT = 1


class TigerAction(IntEnum):
    """Agent actions."""

    LISTEN = 0
    OPEN_LEFT = 1
    OPEN_RIGHT = 2


class TigerObservation(IntEnum):
    """Growl direction heard by the agent."""

    GROWL_LEFT = 0
    GROWL_RIGHT = 1


def build_tiger_pomdp() -> FinitePOMDP:
    """
    Builds the canonical Tiger POMDP exactly as specified in `tiger.95.POMDP`.

    Returns:
        FinitePOMDP with |S| = 2, |A| = 3, |O| = 2 and discount 0.95.
    """
    tables = _core.tiger_tables()
    listen = [[LISTEN_ACCURACY, LISTEN_ERROR], [LISTEN_ERROR, LISTEN_ACCURACY]]
    reward = [[LISTEN_REWARD] * 2, [TIGER_REWARD, TREASURE_REWARD], [TREASURE_REWARD, TIGER_REWARD]]
    if (tables["discount"] != DISCOUNT or tables["observation"][TigerAction.LISTEN].tolist() != listen
            or tables["reward"].tolist() != reward):
        raise ValueError("the Rust Tiger tables differ from this module's literals.")
    return FinitePOMDP(
        transition=torch.from_numpy(tables["transition"]),
        observation=torch.from_numpy(tables["observation"]),
        reward=torch.from_numpy(tables["reward"]),
        initial_belief=torch.from_numpy(tables["initial_belief"]),
        discount=DISCOUNT,
        state_names=tuple(s.name for s in TigerState),
        action_names=tuple(a.name for a in TigerAction),
        observation_names=tuple(o.name for o in TigerObservation),
    )
