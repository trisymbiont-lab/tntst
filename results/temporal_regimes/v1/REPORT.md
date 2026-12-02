# TNTST and TCOlearn: first temporal pilot

Three frozen transformer teachers; a generic, restricted LTLf catalog over supplied Boolean atoms. Fresh semantic trace pairs are disjoint from every parent-teacher split. All figures below are means over seeds.

| Regime | Split | Oracle balanced error | Teacher disagreement | Order-sensitive error |
|---|---|---:|---:|---:|
| teacher | test | 0.032% | 0.000% | 0.072% |
| teacher | longer | 10.932% | 0.000% | 15.194% |
| tntst | test | 0.000% | 0.028% | 0.000% |
| tntst | longer | 0.000% | 7.003% | 0.000% |
| tcolearn_persistent | test | 5.618% | 5.562% | 7.765% |
| tcolearn_persistent | longer | 5.193% | 11.633% | 5.123% |
| direct_oracle_refit | test | 0.000% | 0.028% | 0.000% |
| direct_oracle_refit | longer | 0.000% | 7.003% | 0.000% |

Teacher disagreement is raw label disagreement, not balanced error. TNTST fits only teacher labels; TCOlearn and the direct-oracle baseline use ground truth. These are different supervision regimes, not a matched distillation leaderboard.

## Learned programs

### Seed 1

TNTST: 26 total AST nodes.

```text
task_0: p
task_1: X(p)
task_2: F(p)
task_3: G(not(r))
task_4: (p U q)
task_5: (not(r) U q)
task_6: F((F(X(q)) and p))
task_7: G((p implies F(q)))
```

TCOlearn persistent: 90 total AST nodes.

```text
task_0: not(((p and q) iff (p and not(q))))
task_1: not(((X(p) and q) iff (X(p) and not(q))))
task_2: not(((F(p) and q) iff (F(p) and not(q))))
task_3: not(((F(r) and q) iff (F(r) implies q)))
task_4: not(((X(q) and not(q)) iff (X(q) U q)))
task_5: not((G((not(q) and not(r))) iff (F(r) implies q)))
task_6: not(((G(not(q)) and not(r)) iff F((X(X(true)) and p))))
task_7: not((G((X(e) U r)) iff G((p implies F(q)))))
```

### Seed 2

TNTST: 26 total AST nodes.

```text
task_0: p
task_1: X(p)
task_2: F(p)
task_3: G(not(r))
task_4: (p U q)
task_5: (not(r) U q)
task_6: F((F(X(q)) and p))
task_7: G((p implies F(q)))
```

TCOlearn persistent: 95 total AST nodes.

```text
task_0: not((G((not(p) and not(q))) iff p))
task_1: not((G((G(not(q)) U not(p))) iff X((F(p) implies p))))
task_2: not((X((F(q) and p)) iff X((F(p) and not(p)))))
task_3: not(((G(not(r)) and p) iff (G(not(r)) and not(p))))
task_4: not(((p and q) iff (q and not(p))))
task_5: not(((G(e) and not(p)) iff (not(r) U q)))
task_6: not(((G(not(p)) and not(r)) iff G((p implies F(q)))))
task_7: not((G((X(X(true)) implies p)) iff G((p implies F(q)))))
```

### Seed 3

TNTST: 26 total AST nodes.

```text
task_0: p
task_1: X(p)
task_2: F(p)
task_3: G(not(r))
task_4: (p U q)
task_5: (not(r) U q)
task_6: F((F(X(q)) and p))
task_7: G((p implies F(q)))
```

TCOlearn persistent: 101 total AST nodes.

```text
task_0: not(((X(G(not(e))) and p) iff (F(X(e)) and p)))
task_1: not((not((G((d U r)) iff (X(p) and p))) iff (X(p) and not(p))))
task_2: F(p)
task_3: not((not((X((F(r) and p)) iff (G(not(r)) and p))) iff (G(not(r)) and not(p))))
task_4: not(((F(q) implies p) iff (F(q) implies q)))
task_5: not((G((not(p) and not(q))) iff (not(r) U q)))
task_6: not(((X(G(not(q))) and p) iff F((F(X(q)) and p))))
task_7: not(((X(G(not(q))) and p) iff G((p implies F(q)))))
```

## Scope and accounting

The candidate grammar is restricted to at most one binary operator with bounded temporal wrappers; it includes the benchmark target structures. Final accumulated XOR programs may exceed this per-correction grammar. This tests fixed-vocabulary program identification, not unrestricted LTLf discovery or neural predicate invention. TCOlearn freezes the encoder and retires pooled readout channels in counts 64/32/8/2/0. It does not remove attention heads. At zero channels the neural branch is exactly false. Every prior logical correction remains in the composed AST; direct_oracle_refit is a separately labeled fresh-fit control. Nodes are syntactic counts, not formal MDL or total acquisition cost.

Each active round uses 300 readout updates. The masked no-logic control shares initialization, removal order and updates. All round states and training/validation corrections are saved. The report replays the accumulated XOR construction and computes held-out intermediate trajectories only after the run is sealed. Search evaluates the same catalog per fit, but co-learning performs more fits and thus uses more total search compute.

Independent scalar LTLf checks: 126,976, covering all 31 unique final formulas on both held-out splits.

[Protocol](protocol.json) | [Metrics, trajectories and audit](summary.json)
