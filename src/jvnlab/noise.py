"""Per-tick stochastic perturbations of a running world: mutation + excitation.

Shared by the interactive viewer and the headless batch runner so both apply
exactly the same noise semantics:

* **mutation** — with probability ``mutation_rate`` per cell per tick, a cell in the
  active bounding box is rewritten to a random state from ``mutation_pool``
  (optionally weighted). The most general, least structured noise.
* **excitation** — "electron injection": with probability ``excite_rate * weight`` per
  cell per tick, an excitable cell fires in place via :data:`jvnlab.states.EXCITE_MAP`
  (arrows keep their direction, confluents get the pending bit). Never rewrites
  structure — it only excites what is already there.

Both act strictly within the active bounding box so they perturb existing structure
rather than seeding isolated noise across the empty plane.
"""

from __future__ import annotations

import numpy as np

from .states import EXCITE_MAP, N_STATES


class Noise:
    def __init__(
        self,
        mutation_rate: float = 0.0,
        mutation_pool: list[int] | None = None,
        mutation_weights: list[float] | None = None,
        excite_rate: float = 0.0,
        excite_pool: list[int] | None = None,
        excite_weights: list[float] | None = None,
        seed: int | None = None,
    ):
        self.mutation_rate = mutation_rate
        self.mutation_on = mutation_rate > 0
        self.mutation_pool = np.array(
            mutation_pool if mutation_pool else list(range(N_STATES)), dtype=np.uint8
        )
        self.mutation_weights = None
        if mutation_weights is not None:
            mw = np.asarray(mutation_weights, dtype=float)
            self.mutation_weights = mw / mw.sum()

        self.excite_rate = excite_rate
        self.excite_on = excite_rate > 0
        self.excite_pool = list(excite_pool) if excite_pool else sorted(EXCITE_MAP)
        self.excite_weights = list(excite_weights) if excite_weights else None
        self._excite_p = self._build_excite_p()
        self._excite_map = np.arange(N_STATES, dtype=np.uint8)
        for src, dst in EXCITE_MAP.items():
            self._excite_map[src] = dst

        ss = np.random.SeedSequence(seed)
        self._mut_rng, self._exc_rng = map(np.random.default_rng, ss.spawn(2))

    @property
    def active(self) -> bool:
        return (self.mutation_on and self.mutation_rate > 0) or (
            self.excite_on and self.excite_rate > 0
        )

    def _build_excite_p(self) -> np.ndarray:
        """Per-state per-tick excitation probability vector (length 29): rate * weight
        for each enabled excitable state, 0 elsewhere."""
        p = np.zeros(N_STATES)
        ws = self.excite_weights or [1.0] * len(self.excite_pool)
        for s, w in zip(self.excite_pool, ws):
            p[s] = self.excite_rate * w
        return p

    def refresh_excite(self) -> None:
        """Recompute the excitation probabilities after ``excite_rate`` changed live."""
        self._excite_p = self._build_excite_p()

    def apply(self, world) -> None:
        """Apply one tick of noise (mutate, then excite) to the world in place."""
        self.mutate(world)
        self.excite(world)

    def mutate(self, world) -> None:
        if not (self.mutation_on and self.mutation_rate > 0):
            return
        bb = world.active_bbox()
        if bb.empty:
            return
        # mutate strictly within the current active box: flips existing structure without
        # seeding isolated noise in the empty margin (which would grow the grid forever).
        sub = world.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]  # view
        mask = self._mut_rng.random(sub.shape) < self.mutation_rate
        k = int(mask.sum())
        if k:
            sub[mask] = self._mut_rng.choice(
                self.mutation_pool, size=k, p=self.mutation_weights
            )

    def excite(self, world) -> None:
        if not (self.excite_on and self.excite_rate > 0):
            return
        bb = world.active_bbox()
        if bb.empty:
            return
        sub = world.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]  # view
        mask = self._exc_rng.random(sub.shape) < self._excite_p[sub]
        if mask.any():
            sub[mask] = self._excite_map[sub[mask]]
