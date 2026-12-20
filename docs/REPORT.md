# When Is a Mind Worth Its Energy?

**An artificial-life study of memory, learning and evolved neural controllers in a changing world**

*EvoWorld technical report. Code, data and the interactive demo: github.com/Prithith/evoworld*

## Abstract

We built EvoWorld, a deterministic agent-based simulation in which digital creatures forage on a wrap-around grid, pay energy for living and for thinking, reproduce and die. Each population uses one of five kinds of mind: a reactive rule, a spatial memory, a hand-coded learner, a tabular Q-learner, or a small neural network whose weights evolve. We compared them across environments where food patches are static or jump to new places, using 20 seeds per condition, bootstrap confidence intervals, shared worlds for every mind and pre-written predictions. Three results stand out. When the world changes, a learner with forgetting kept a stable population (about 86 animals against 57 for the reactive baseline), while evolved networks went extinct at the first jump. Spatial memory gave a small advantage in a static world that a modest energy price removed. With a price per neuron, the best evolved network had no hidden layer. These are findings about a small model and its parameters, not about real minds. We also report the mistakes we found in our own setup.

## 1. Question

Brains are expensive. In biology the tissue that supports a large brain is metabolically costly, so a mind only persists if its benefit exceeds its price. We ask a deliberately narrow version of this in a simulation: for a foraging creature, **when is memory, learning or a neural controller worth its energy cost, and how does the answer depend on how fast the world changes?**

The design also separates two timescales that are often blurred: *evolution* (change across generations, through inheritance and mutation) and *lifetime learning* (change within one creature's life, never inherited). This is the setting of the Baldwin-effect literature (Hinton & Nowlan, 1987).

## 2. The model

The full specification is in `docs/model_spec.md`. In brief:

**World.** A 30 x 30 grid that wraps at the edges. Each cell holds food up to a cap of 5. In *uniform* worlds food regrows everywhere. In *patch* worlds it regrows only inside four 5 x 5 patches (0.3 per tick), and the patches may jump to new random positions every N ticks. Patch positions come from a separate random stream, so for a given seed every mind faces the same sequence of worlds.

**Creatures.** Each has a position, an energy level and a vision radius. Each tick, in a shuffled order: it chooses a move (one of four neighbours or stay), pays 0.5 energy if it moved, eats all food on its cell, then pays its metabolism (0.2) plus the cost of its mind. A creature with at least 20 energy reproduces, paying 12 for a child that starts with 10 (reproduction can never create energy). A creature with no energy left is removed at the end of the tick. A cell counts as food only above a threshold.

**Minds.** All except the neural mind first go for food they can see.

| Mind | With nothing in view | Cost | Inherited |
|---|---|---|---|
| Reactive | wanders randomly | none | vision |
| Memory | walks to the nearest of up to 5 remembered food sites | per slot per tick | vision |
| Learner (v2) | heads for the region with the highest learned value | per tick | vision |
| Q-learner | epsilon-greedy over a Q-table, state = region | per tick | vision |
| Neural | feedforward network decides every move | per hidden neuron per tick | genome |

The learner keeps a value per 5 x 5 region, updated from the food eaten there (rate 0.2). Version 2 adds optimistic starting values, forgetting (unvisited regions drift back toward the optimistic value at 0.02 per tick) and nearest-first tie-breaking. The Q-learner uses discount 0.9 and 10% exploration. The network has 8 inputs (food here, in the four neighbours, the direction to the nearest food, and a bias), `h` tanh hidden neurons and 5 outputs; weights start at N(0, 0.5), and each weight mutates at birth with probability 0.1 by N(0, 0.2). Anything a creature remembers or learns is lost when it dies.

**Determinism.** One seeded random generator per run, immutable validated configurations, and pinned "golden" runs in the test suite that fail if model behaviour changes. A speed-up of the vision scan (6.5 times faster) was verified to give bit-identical output.

## 3. Methods

**Experiments.** Seeds 1 to 20 for every condition; runs are independent, so results do not depend on the number of worker processes. Early experiments use a food threshold of 1.0 and later ones 0.3 (see Section 6).

**Metric.** For population outcomes, the mean population over the last 1,000 ticks of a run, with extinct runs counted as zero. Extinct runs are never dropped, because that would hide the failures. For evolved traits such as vision, extinct runs are excluded and counted separately, and no interval is reported from fewer than five survivors.

**Statistics.** Percentile bootstrap 95% confidence intervals of the mean (10,000 resamples, fixed seed). Because conditions run on the same seeds share their worlds, we also report paired differences. These paired analyses were not pre-registered and are labelled exploratory.

**Pre-registration.** Before the final runs of the redesigned learner and of the neural and Q-learning experiments, we committed the designs, predictions and judging rules to the repository (`docs/preregistration_*.md`). "Better" meant a confidence interval entirely above the other; "comparable" meant overlap.

## 4. Results

### 4.1 Costly vision evolves smaller

In uniform worlds with heritable vision (mutation +-1 at 10% per birth), a higher cost per unit of vision gave a smaller evolved vision, from both low and high starting points. Mean evolved vision after 4,000 ticks, 20 seeds:

| vision cost | founders at 1 | founders at 8 |
|---|---|---|
| 0 | 3.52 [3.40, 3.63] | 6.81 [6.41, 7.17] |
| 0.05 | 2.25 [2.19, 2.32] | 2.54 [2.43, 2.67] (1/20 extinct) |
| 0.1 | 1.95 [1.93, 1.97] | 19/20 extinct |
| 0.2 | 1.14 [1.11, 1.16] | 20/20 extinct |

With free vision the outcome still depended on the starting point (3.5 versus 6.8), consistent with weak selection on vision, though we did not test why.

### 4.2 Which mind wins depends on how fast the world changes

Patch worlds, food threshold 1.0, no mind costs, 3,000 ticks. Mean population (extinct runs = 0):

| patches | reactive | memory | learner v1 | learner v2 |
|---|---|---|---|---|
| static | 43.3 [42.3, 44.3] | **46.2** [45.1, 47.2] | 42.1 [41.1, 43.0] | 40.7 [39.7, 41.6] |
| jump every 400 | 38.1 (1/20 extinct) | 39.3 (1/20) | 15.9 (11/20) | **40.5** (0/20) |
| jump every 200 | 33.3 (3/20) | 28.8 (6/20) | 7.0 (17/20) | **40.0** (0/20) |
| jump every 100 | 34.1 [28.4, 38.7] (3/20) | 21.3 [13.0, 29.8] (10/20) | 3.0 (18/20) | **40.1** [39.7, 40.5] (0/20) |

Memory gave a small edge only in the static world (about 7%), and was worse than reactive when patches jumped every 100 ticks (suggestive: the intervals overlap slightly). The first learner failed everywhere. Reading its mechanism, we identified three weaknesses: unvisited regions were never explored, old information never expired, and ties were broken by index. We fixed the version-2 design and the success criteria in writing before running it. It improved on version 1 in three of four conditions and was competitive with reactive in the same three. In the static world it was lower than both (40.7 against 43.3), so its robustness has a price when nothing changes.

### 4.3 The price of memory and of learning

*Memory, static world, 5 slots:* reactive 43.3; memory with no cost 46.2 [45.1, 47.2]; at 0.005 per slot 44.3 [43.2, 45.2]; at 0.01, 42.5; at 0.02, 39.4. The advantage disappears at roughly 0.005 to 0.01 per slot (0.025 to 0.05 energy per tick, 12 to 25% of the metabolism). With patches jumping every 400 ticks the benefit was already gone at zero cost (39.3 versus 38.1).

*Learning, patches jumping every 100 ticks:* reactive 34.1 [28.4, 38.7] with 3 of 20 runs extinct. Learner v2: 40.1 [39.7, 40.5] free; 38.4 [38.0, 38.7] at 0.025 per tick; 37.2 [36.8, 37.7] at 0.05; 34.5 [33.9, 35.0] at 0.1. No learner run went extinct at any price. Learning stays at least level with the reactive baseline up to a price near 0.1 per tick, about half of the basal metabolism.

### 4.4 Neural networks and Q-learning

After the exploratory work described in Section 6, these experiments use food threshold 0.3, 8,000 ticks (the last 1,000 measured) and, in the volatile world, patches that jump every 400 ticks after a stable 4,000-tick warm-up. Networks start from random weights, so they cannot survive a volatile world from the beginning; the warm-up applies to all minds alike. Mean population, 20 seeds:

| mind | static | volatile |
|---|---|---|
| reactive | 105.2 [102.7, 107.5] | 57.0 [45.9, 66.6] (2/20 extinct) |
| memory | 107.2 [104.6, 109.5] | 45.4 [34.7, 54.9] (3/20) |
| learner v2 | 105.2 [102.7, 107.5] | **85.8** [82.7, 88.7] (0/20) |
| Q-learner | 104.8 [102.3, 107.1] | 31.5 [20.7, 41.9] (7/20) |
| neural (4 hidden) | 81.9 [60.1, 102.6] (2/20) | 0.0 (20/20 extinct) |

Exploratory paired differences from reactive: memory +2.0 [1.9, 2.1] in the static world and -11.6 [-23.1, -1.5] when volatile; learner v2 +28.8 [20.4, 39.2] when volatile; Q-learner -25.5 [-37.8, -14.3] when volatile; neural -23.3 [-45.7, -1.9] in the static world.

Our predictions held: the Q-learner was not better than reactive (it only controls wandering, and its table is learned from one short life); the networks did not beat the reactive organism in the static world within 8,000 ticks; and they failed in the volatile world, where every run went extinct at the first jump. The earlier ranking survived the change of food threshold in direction: the learner wins when the world changes, and memory's static edge shrank from about 7% to about 2%.

### 4.5 Network size against neuron cost

Static world, evolved networks, 8,000 ticks, mean population [95% CI]:

| hidden neurons | cost 0 | cost 0.02 per neuron | cost 0.05 per neuron |
|---|---|---|---|
| 0 | 68.2 [50.5, 86.1] | 68.2 | 68.2 |
| 2 | 93.3 [75.2, 110.5] | 71.8 [57.3, 86.5] | 9.4 [5.3, 14.2] |
| 4 | 81.9 [60.1, 102.6] | 30.4 [21.4, 39.3] | 1.1 [0.0, 3.0] |
| 8 | 78.5 [58.3, 98.7] | 4.4 [0.6, 9.5] | 0.8 [0.0, 2.3] |

With free thinking, no size was clearly better than another. As the price rose, the best size shrank, ending at no hidden layer at all (the unaffected 0-neuron row is a sanity check that the cost applies only to neurons). A cost of 0.02 per neuron, one tenth of the metabolism, already ruined networks of four or more neurons.

## 5. Discussion

The clearest result is about timescales. An evolved network is adapted to the world it evolved in, and the population cannot re-adapt faster than the world changes; a learner that updates and forgets within a lifetime can. This is the logic behind the Baldwin effect, here seen in its negative form: evolution alone could not track the change, and lifetime learning could.

Mind matters little when food is easy to find. In static worlds all hand-coded minds were within a few percent of each other, and a mind is only worth paying for where finding food is hard. The price of a mind was low in every case: a spatial memory was worth about a tenth to a quarter of the metabolism, a learner about half, and a hidden neuron under 0.02 to 0.03 per tick.

## 6. Threats to validity, and mistakes we found

- **A badly tuned heuristic.** Our default food threshold of 1.0 handicapped every hand-coded mind: a reactive organism held about 44 animals with it and about 108 with a threshold of 0.3. The early comparisons between minds shared the handicap and stand in direction, but absolute levels do not. We re-ran the comparison at 0.3 (Section 4.4); the main conclusions survived, with memory's static edge shrinking.
- **Design after seeing failure.** Learner v2 was designed after seeing version 1 fail. We fixed the design and criteria before running it, but this is not a blind test, and "learner v2 wins" is a statement about this design.
- **Zero conflated with extinct.** An early table showed a mean vision of 0 for extinct populations, and another showed a confidence interval computed from a single survivor. Extinct runs are now explicit, and no interval is reported from fewer than five survivors.
- **A weak test.** A test meant to detect a missing seed passed even with seeding broken; we found this by deliberately breaking the code and added a pinned-value test.
- **Scope.** One family of worlds, fixed vision in the mind experiments, untuned parameters, population as the fitness proxy, and a memoryless feedforward network. Evolved networks were still improving at 8,000 ticks, so their results are a lower bound on what longer evolution could do. The Q-learner uses a simple region state. Intervals for evolved networks are wide because evolution varies a lot between seeds. We did not test why memory hurts in changing worlds (our hypothesis is stale memories) or why the learner is insensitive to the change rate.
- **Not biology.** The creatures are a model. Nothing here is a claim about real animals or brains.

## 7. Reproducing this work

Everything runs in pure Python 3.11 or newer with no runtime dependencies. After `pip install -e ".[dev]"`, the commands in the README rerun every experiment; results do not depend on the machine or the number of worker processes. Each experiment writes a manifest with its configuration, seeds, Python version and git commit. The test suite (130+ tests, including pinned golden runs) runs in continuous integration.

## References

*Please check details against the originals before citing formally.*

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1-26.
- Hinton, G. E., & Nowlan, S. J. (1987). How learning can guide evolution. *Complex Systems*, 1(3), 495-502.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279-292.
- Aiello, L. C., & Wheeler, P. (1995). The expensive-tissue hypothesis. *Current Anthropology*, 36(2), 199-221.
