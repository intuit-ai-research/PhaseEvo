# Design

## The search

PhaseEvo evolves a **candidate**, a mapping from component names to texts. For a DSPy program the
components are the predictors' instructions. An **adapter** runs and scores candidates. PhaseEvo itself
never calls a task model.

1. **Seed.** The seed candidate gets a full validation pass. If every rollout errored, `optimize` raises,
   because the setup is broken. If the seed is already perfect, it is returned.
2. **Initial population.** Each member is paraphrased in every component, so the population doubles
   (1, 2, 4, …) up to `init_population_size`. Each variant must at least match the seed on a training
   minibatch before it gets a full pass.
3. **Rounds.** Each round picks the next component in turn and an operator from the current phase:

   | Phase | Operators | Unproductive rounds tolerated |
   |---|---|---|
   | 0, feedback | critique the failures, then rewrite from the critique | `feedback_retries` (4) |
   | 1, recombination | group `EDA_Index`, group `EDA`, cross-over `Distinct`, cross-over | 4 |
   | 2, semantic | paraphrase | 0 |

   A round is productive when it raises the best score by `improve_threshold`, relative to the old best.
   Once a phase has used up its tolerance, the next unproductive round moves to the next phase. With
   `cycle_phases=True` the schedule starts over after phase 2.
4. **Screening.** A round draws `feedback_batch_size` training examples and runs the parents on them.
   That single pass gives both the failures to reflect on and each parent's bar. A proposal is screened
   on the same examples and has to beat its own parent strictly. A proposal whose parent is already
   perfect on the batch is skipped without being run. The best `max_promotions` survivors then get a full
   validation pass. Proposals identical to anything already scored, or already screened out, are dropped
   for free.
5. **Selection.** The best mean scorer always leads. With `selection="lexicase"`, the other slots are
   filled by epsilon-lexicase on per-example validation scores, which keeps specialists alive. The
   population is always ordered best first.

## Stop rules

The search stops when one of these happens:

- the leader averages `max_score`;
- the budget can't pay for another round;
- `max_rounds` or `max_reflection_calls` is reached;
- `cycle_phases=False` and the schedule ends;
- three rounds in a row could not screen anything, because the training set fits in one batch and every population member is perfect on it;
- the reflection LM fails 10 times in a row;
- the adapter raises.

In the last two cases the best candidate so far is returned. The exception is a reflection LM that never
produced a single usable proposal: that is a configuration problem, so it raises.

## Budget

`max_metric_calls` counts rollouts and is a hard cap.

| Step | Rollouts, at most (`V` = valset, `B` = batch) |
|---|---|
| Seed | `V` |
| Initial population of `n` | `(n-1)·B` screens + `B` for the seed's bar + `(n-1)·V` |
| Feedback round (`P` parents) | `P·B` mining + `P·B` screens + `max_promotions·V` |
| Other rounds | `B` per parent that has a fresh child, the screens, then `max_promotions·V` |

The initial population never spends money that the first round needs. Reflection calls are counted
separately in `Result.reflection_calls`. A feedback mutation makes two of them.

## Differences from the paper and its reference implementation

- **Instructions only.** The paper also evolves in-context examples. Here demos are left to other optimizers.
- **Four operators.** Feedback, EDA group, distinct cross-over and semantic are implemented. Lamarckian
  mutation and the optional LLMLingua compression phase are not.
- **Meta-prompts.** The instruction text is the reference implementation's, one-shot examples included.
  Each prompt adds a task-context line, and asks for the answer in a fenced block instead of the
  original free-text endings.
- **Feedback evidence.** Up to four failures come from the round's training batch, not from the
  validation set, so validation results never reach the reflection LM (unless `feedback_batch_size=0`).
  Errored rollouts are never shown.
- **Diversity fixed, not reproduced.** The reference implementation applied its Hamming distance in
  reverse. Its EDA filter kept near-duplicates of the leader, and Distinct picked the most *similar*
  partner. Here EDA drops candidates within 0.1 of the leader, and Distinct picks the farthest one. The
  distance is the mean absolute gap between per-example scores, divided by the score range. For 0/1
  scores that is the Hamming distance.
- **Extensions, on by default.** Minibatch feedback and screening, one promotion per round, lexicase
  selection, a more patient feedback phase, and phase cycling. The reference schedule is approximated by
  `feedback_batch_size=0, max_promotions=0, population_size=8, init_population_size=8, max_rounds=10,
  selection="topk", feedback_retries=0, cycle_phases=False`.
- **Deduplication.** Identical candidates are evaluated once.

## Simplifications relative to the DSPy fork it replaces

This package replaces `dspy.experimental.PhaseEvo` from an internal DSPy 3.4 fork. That implementation
was about 2,800 lines inside a vendored copy of DSPy. This one is a small, dependency-free core plus a
DSPy 3.5 adapter. These things were dropped on purpose:

- **Validation-sample screening** (`minibatch_size`) and **subsample selection with a closing rescore**
  (`selection_sample`, `final_rescore`). Screening happens on the training batch only.
- **Error-streak accounting** (`max_failed_passes`, outage and metric-error classes). Adapters score
  failed examples themselves. The engine stops on whatever an adapter raises.
- **ChatAdapter marker neutralization and most output-cleaning heuristics.** Meta-prompts are plain text
  now, not DSPy signatures, and the answer comes back in a fence.
- **Per-predictor feedback calls are not charged to the budget**, the same as `dspy.GEPA`.
- **DSPy callbacks and usage-tracker forwarding.** Use DSPy's own tooling around `compile`.
