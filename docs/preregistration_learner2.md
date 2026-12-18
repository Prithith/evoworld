# Pre-registration: learner v2 (written before any v2 result existed)

## Why a redesign
Experiment 1 (`scripts/mind_experiment.py --part change`) found the v1 learner worse
than a reactive organism at every environment change rate. Reading the mechanism, v1
has three weaknesses, none of which says anything about learning in general:

1. A region it never visits keeps its starting value forever, so there is no reason to
   explore it (apart from 10% random moves).
2. Everything it learned in the past stays as it was; nothing expires, which is wrong
   when the food patches move.
3. Ties between regions are broken by index, so every organism with equal values
   heads for the same region.

## The v2 design (mind = "learner2"), fixed now
- Optimistic start: every region starts at `learning_optimism` (1.0), roughly "one
  worthwhile meal per tick", so unvisited regions look attractive until disproven.
- Forgetting: each tick every region the organism is *not* in drifts back toward
  `learning_optimism` at `forget_rate` (0.02, a time constant of about 50 ticks), so old
  information expires and long-unvisited regions become worth re-checking.
- Ties (within 1e-9): prefer the nearest region; if still tied, the seeded RNG chooses.
- Everything else is as v1: reward = food eaten, `learning_rate` 0.2, exploration 10%,
  values are not inherited, same costs.

## What will be run, once
`scripts/mind_experiment.py --part change` with learner2 added: same environment,
same 20 seeds, same four change rates, no mind cost. Parameters (1.0, 0.02) are final.

## How the result will be judged (stated in advance)
- v2 counts as *improved* over v1 in a condition if its 95% bootstrap CI for mean
  population lies entirely above v1's.
- v2 counts as *competitive* with reactive in a condition if its CI overlaps or lies
  above reactive's.
- Whatever happens is reported. If v2 is still worse, the report says so.
- Any later change to v2 (different parameters, new mechanisms) is a new version (v3),
  and is reported as exploratory, not as a confirmation.
