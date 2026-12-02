# TNTST and TCOlearn: first executable temporal regimes

TNTST means Temporal Neural-to-Symbolic Transfer. TCOlearn means Temporal
Co-Learning. Both use the exact Boolean LTLf contract. This pilot builds on the
three saved transformer teachers without changing their original experiment.

TNTST fits formulas solely to frozen teacher hard predictions on fresh training
and validation traces. Ground-truth labels do not select TNTST programs. Report
teacher fidelity and oracle correctness separately, especially on longer traces.

TCOlearn initializes a linear readout from each teacher and freezes its encoder.
It randomly retires pooled feature channels through 64, 32, 8, 2, and 0 active
channels. At each nonzero stage, 300 neural updates target y XOR retained logic.
Then formula search fits y XOR neural XOR retained logic. The selected correction
is appended to the old logic by exact Boolean XOR, represented as not(iff).
At zero channels the neural branch is defined false and another correction is
appended. **There is no fresh final replacement of the accumulated program.**

A paired masked-no-logic control shares initialization, random order, minibatches,
and neural update count. A separate direct-oracle formula fit provides the fresh
refit baseline. TCOlearn uses task labels, whereas TNTST uses teacher predictions;
this supervision difference must accompany comparisons. The direct-oracle baseline
measures how much of the outcome is available from the supplied symbolic grammar.

The generic catalog uses five atoms and their negations, Boolean constants,
unary X/F/G chains, and at most one binary and/or/implies/U operator, with at most
seven nodes. One operand of a binary formula is a literal; the other may have up
to two temporal wrappers, and the result may have one further temporal wrapper.
This restricted grammar contains all eight target structures but is constructed
without reading their ASTs. Selection is bounded formula identification, not
unrestricted logic invention. All supplied atoms, including nuisance channels,
participate. A training shortlist limits validation comparisons to 64 candidates
per task. Final retained programs may contain multiple XOR-composed corrections.

All new semantic traces are disjoint, up to reversal, from each other and every
teacher-parent split. Training has 4,096 episodes, validation 1,024; ordinary test
and longer test have 2,048 each. Ordinary lengths are 4–16, longer lengths 24–32.
Logic discovery uses the first 1,024 training rows; neural readout learning uses
all training rows. Pair members stay together. The protocol fixes all choices
before observing new held-out scores.

The frozen encoder still computes every feature during co-learning. Masking reduces
readout access, not encoder FLOPs or attention-head count. Final symbolic programs
consume the supplied Boolean trace directly and need no teacher at inference.
There is no new perception model, learned atom promotion, online policy, or robot
claim. Equal candidate catalogs per fit do not imply equal total search work.

```powershell
python -m unittest discover -s tests -p 'test_temporal_regimes.py' -v
python experiments/run_temporal_regimes.py --prepare
python experiments/run_temporal_regimes.py
python experiments/run_temporal_regimes.py --report
```

Live work stays outside OneDrive. Protocols, input checkpoints, sources and selected
programs are hashed. Each round saves the neural readout state, masks, old logic,
correction and composed logic. Completed runs are never overwritten. This pilot
does not implement automatic resumption; saved round states preserve interrupted
work for inspection. A new run requires a fresh output directory.

The vectorized evaluator is checked against the reference witness semantics on
all 1,628 small core formulas and all 84 short two-atom traces, at every position,
including hostile padding. The final audit separately evaluates every unique
selected final formula using the scalar LTLf evaluator on every held-out trace.
