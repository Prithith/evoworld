# Pre-registration: neuroevolution and Q-learning (written before any final result)

## Exploratory findings that shaped this design (4 separate seeds, 101-104)
1. A hand-coded reactive organism holds about 44 animals with `food_threshold` 1.0
   (the default used in experiments 1-2) but about 108 with 0.3. The default handicaps
   every hand-coded mind. Earlier comparisons *between* minds shared the handicap and
   stand as stated, but absolute levels do not, and they must be re-tested.
2. Networks with random starting weights evolve to a population of about 58 (h=4) in
   6000 ticks and about 94 in 12000, still rising, so evolution needs a long horizon.
3. The Q-learner survives and is roughly level with reactive at threshold 1.0.

4. At threshold 0.3 a world whose patches jump every 100 ticks is too harsh even for
   reactive (about 108 falls to about 25). Networks started from random weights go
   extinct if the world is volatile from the start, and also (4 of 4 seeds) at the
   first jump after a stable warm-up. learner2 holds about 92-94 at jump intervals of
   400-1000 ticks against about 62-66 for reactive.
Because of 4, the volatile world below jumps every 400 ticks, after a stable
warm-up of 4000 ticks (`change_start`) applied to every mind alike.

## Fixed settings for the final experiments
Patches as in experiment 1 (4 patches of 5x5, regrowth 0.3, vision 2, no vision
mutation), `food_threshold` 0.3 (any food counts: regrowth comes in steps of 0.3),
20 seeds (1-20), 8000 ticks, measured over the last 1000. Neural: weights ~ N(0, 0.5)
at the start, per-weight mutation rate 0.1, sigma 0.2, fixed network size per run.
Q-learner: alpha 0.2, gamma 0.9, epsilon 0.1, optimistic start (1.0/(1-gamma)).

## Experiments
- `compare`: reactive, memory, learner2, qlearner, neural (h=4), in a static world and
  with patches jumping every 400 ticks after a 4000-tick warm-up. No mind costs. This is also the threshold-0.3
  re-test of the earlier minds.
- `size`: neural with h in {0, 2, 4, 8} hidden neurons and neuron_cost in {0, 0.02,
  0.05} per neuron per tick,

## Predictions (stated in advance)
- P1: Q-learner is not better than reactive, because it only controls wandering and its
  value table is learned from one short life. It is not better than learner2 either.
- P2: Within 8000 ticks neural (h=4) does not beat the tuned reactive organism in the
  static world (exploration: still below at 12000).
- P3: In `size`, with neuron_cost 0 larger networks are not worse than smaller; with
  higher costs the best size shrinks.
- P3b: Neural populations go extinct, or end far below reactive, in the volatile world.
- P4: The ranking memory > reactive (static) and learner2 > reactive (jumping) found at
  threshold 1.0 may not survive at 0.3. Either outcome is reported.

## Judging
"Better" means a 95% bootstrap CI entirely above the other; "comparable" means overlap.
Population counts extinct runs as zero. Everything is reported, including results that
contradict these predictions. Later changes are new versions, reported as exploratory.
