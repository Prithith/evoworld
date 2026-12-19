# EvoWorld Model Specification (Stage 1 draft)

## Purpose
A minimal ecosystem with a reactive baseline organism. Stage 1 contains no
reproduction, inheritance, memory or learning.

## Entities and state
- **World**: square grid, wrapping at the edges. Each cell stores a food amount
  in [0, food_cap].
- **Organism**: id, position (x, y), energy.

## Time and order
Discrete ticks. Within a tick, organisms act one at a time in an order
shuffled with the run's seeded RNG.

## Organism rules (per tick)
1. Choose a move: one of the 4 neighbouring cells or stay. Reactive rule: if
   food is visible within the vision radius, step toward the nearest food cell;
   otherwise choose uniformly at random. Ties are broken with the seeded RNG.
2. Pay the move cost if the organism moved.
3. Eat: gain energy equal to all food on the current cell; that cell becomes 0.
4. Pay the metabolism cost.
5. If energy <= 0 after all organisms have acted, the organism is removed.

## Environment rules (per tick, after organisms act)
Each cell regrows by regrowth_rate, capped at food_cap.

## Parameters (all configurable, none hard-coded)
grid_size, food_cap, regrowth_rate, initial_organisms, initial_energy,
move_cost, metabolism_cost, vision_radius, seed.

## Reproducibility
One independent seeded RNG per run. Metrics and viewers are read-only.

## Not modelled (yet)
Reproduction, inheritance, mutation, memory, learning, communication,
environmental change.

## Coordinates and initial state
- Coordinates are (x, y): x is the column, y is the row. They wrap modulo
  grid_size, so negative values and values >= grid_size are valid inputs.
- Every cell starts full (food_cap). No randomness is used to set up food.

## Reproduction (Stage 2)
After eating and paying metabolism, an organism with energy >= reproduction_threshold
pays reproduction_cost and spawns one offspring with offspring_energy on a random
neighbouring cell. Newborns do not act in their birth tick. reproduction_cost must be
>= offspring_energy (no energy is created) and reproduction_threshold > reproduction_cost.
Births and deaths are recorded per tick. Food threshold: a cell counts as food only
if it holds at least food_threshold.
## Heritable vision (Stage 3)
Each organism has an inherited vision (Manhattan radius). Founders start at
vision_radius. At birth, with probability mutation_rate, the child's vision
differs from its parent's by +-1, clamped to [0, vision_max]. Each tick costs
metabolism_cost + vision_cost * vision. Means over an extinct population are NaN.
## Patchy environment and minds (Stage 5)
With patch_count > 0 food regrows only inside patch_count square patches of side
patch_size (wrapping); initial food exists only there. Every change_interval ticks
(0 = never) the patches jump to new random positions, drawn from an environment
stream separate from the organisms' stream. Minds: reactive (wander), memory
(go to nearest remembered food site; 5 slots, FIFO; forget sites that are empty),
learner (per-region value updated by learning_rate * (food eaten - value); head for
the best region; explore with probability exploration_rate). Memory and learned
values are not inherited. Costs: memory_cost per slot per tick, learning_cost per tick.
## Learner v2 (mind = "learner2")
Like the learner, but every region value starts at learning_optimism (1.0), regions the
organism is not in drift toward learning_optimism at forget_rate (0.02) per tick, and
ties between regions go to the nearest region, then to the seeded RNG. Defined and
fixed in docs/preregistration_learner2.md before any v2 result was produced.
## Neural and Q-learner minds (Stage 5b)
neural: feedforward net (8 inputs: food here, 4 neighbours, direction to nearest food,
bias; hidden_neurons tanh units; 5 outputs, strongest wins). Weights are the genome:
random N(0, 0.5) at the start, each weight mutates with weight_mutation_rate by
N(0, weight_mutation_sigma) at birth. Cost: neuron_cost per hidden neuron per tick.
qlearner: tabular Q-learning, state = region, 5 moves, optimistic start
learning_optimism / (1 - discount); not inherited. change_start delays the first
patch jump (a stable warm-up).