# TNTST recovers the temporal rules; persistent TCOlearn has a handoff cost

Three seeds, eight LTLf tasks, and fresh trace pairs disjoint from the parent teacher data. TNTST uses teacher hard predictions only. TCOlearn and the direct-oracle baseline use ground-truth labels. All held-out evaluation followed sealing of both pilots.

| Regime | Balanced error, 4–16 steps | Balanced error, 24–32 steps |
|---|---:|---:|
| Frozen transformer teacher | 0.032% | 10.932% |
| TNTST | 0.000% | 0.000% |
| TCOlearn, retained programs | 5.618% | 5.193% |
| Direct-oracle logic / fresh refit | 0.000% | 0.000% |

## What TNTST recovered

All three teachers yielded the same eight programs, totaling **26 AST nodes**. Every program matches its target after commutativity and the valid finite-trace identity `F(X(phi)) = X(F(phi))`. The post-selection recovery audit records each comparison and the identity's witness argument. No target AST enters program search or TNTST selection.

```text
p_at_start: p
next_p: X(p)
eventually_p: F(p)
always_not_r: G(not(r))
p_until_q: (p U q)
not_r_until_q: (not(r) U q)
p_strictly_before_q: F((F(X(q)) and p))
every_p_has_q_now_or_later: G((p implies F(q)))
```

TNTST has zero observed oracle error on both held-out splits. On longer episodes, it disagrees with the teacher on 7.003% of task/example labels, correcting the teacher's mistakes rather than reproducing them. This percentage is raw disagreement; the table uses class-balanced error.

The direct-oracle fit also recovers the rules with zero error. The grammar contains these task structures and all atoms are supplied. The result supports distillation into an appropriate temporal grammar, not superiority over direct supervised symbolic learning or unrestricted concept invention.

## What happened during co-learning

At round 4, with two readout channels, held-out balanced error is **20.30%** for the neural/logical predictor versus **24.89%** for the matched neural-only control.

Final logic has 90, 95, 101 AST nodes across seeds. Earlier corrections remain in the composed program. The zero-neural handoff adds another correction; it does not secretly replace the program with the labels-only refit. More retained syntax does not guarantee better final accuracy.

The original schedule is **64 → 32 → 8 → 2 → 0**. In seeds 1 and 2, logical corrections first activate at two channels, leaving no later active neural round to learn from them. Seed 3 activates earlier. This limitation motivated a separately frozen repeated-feedback follow-up before opening either test set.

![Final results and handoff trajectory](results.png)

## Boundaries, checks and preservation

This pilot freezes the transformer encoder and masks pooled readout channels. It does not remove attention heads or discover new atomic predicates. Final programs consume the supplied Boolean trace directly. The catalog has 52,356 formulas, at most seven nodes and one binary operator per candidate; accumulated XOR programs can be larger. A 64-candidate training shortlist per task limits validation selection. Extra correction rounds spend extra search compute.

The replay audit passed, including 126,976 scalar-reference formula/trace checks on all held-out traces, source/input/selection hashes, dataset regeneration, paired masks and initializations, and exact replay of the retained XOR programs. Four new conformance/integration tests passed before freezing. The vector evaluator was compared against witness semantics for all 1,628 small core formulas on all 84 short traces, at every position.

Protocol, source, input teachers, datasets, selected formulas, round states, corrections, metrics and predictions are preserved. Each completed run has a SHA-256 manifest and a verified ZIP outside OneDrive on the same machine. Earlier experiment freezes remain unchanged.

[Full report](REPORT.md) | [Metrics and audit](summary.json) | [Recovered-rule audit](recovery_audit.json) | [Protocol](protocol.json)
