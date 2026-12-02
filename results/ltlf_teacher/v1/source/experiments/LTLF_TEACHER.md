# First LTLf transformer teacher

This pilot learns eight fixed Boolean LTLf properties from complete sequences of
five Boolean event channels. It deliberately supplies the atomic propositions,
isolating temporal learning before neural predicate discovery or NTST extraction.
The exact [LTLf specification](../research/ntst_colearn/LTLF_SPECIFICATION_V1.md)
and its evaluator generate labels. No FLTLf semantics are used.

The teacher has two pre-normalized transformer layers, width 64, four attention
heads, feed-forward width 128, sinusoidal positions, masked mean pooling, and
eight binary output logits. The no-position control has identical learned
parameters, initialization and training schedule. Attention is bidirectional:
this is classification of completed traces, not online prediction or control.
Each layer is independently initialized. No dropout is used.

Each trace has a paired reversal with exactly the same observations. Pair/task
labels that change under reversal form the primary order-sensitive diagnostic.
An order-invariant model incurs exactly 50% error there. Dataset pairs remain
together in each split; canonical forward/reverse semantic keys never repeat
across splits. Palindromes are rejected. Length and class prevalence are recorded.

Training/validation/test lengths are 4–16. A separate 24–32-step test evaluates
length extrapolation. Two nuisance channels have no role in any target formula.
Neither task labels nor length frequencies are artificially balanced. Weighted
BCE uses training prevalence only; validation macro balanced error selects
checkpoints, followed by weighted validation BCE and then earlier step. The
prediction threshold is fixed at zero logits. All test evaluations happen after
every selected checkpoint is sealed. Three seeds compare both models.

## Run

```powershell
python -m unittest discover -s tests -p 'test_ltlf*.py' -v
python experiments/run_ltlf_teacher.py --prepare
python experiments/run_ltlf_teacher.py
python experiments/run_ltlf_teacher.py --report
```

Live output defaults outside OneDrive to
`C:/Users/kevin/gpi-experiment-work/ltlf_teacher_v1`. Preparation refuses an
existing directory and snapshots source hashes and protocol. Training resumes
an incomplete arm from its last atomic model/optimizer/minibatch-RNG checkpoint,
written every 100 steps. A completed run is never retrained in place. Sources
must match their frozen hashes. A fresh `--output` identifies a new experiment.

The selected `best.pt` contains `model`, `step`, `selection`, `initial_hash`, and
`positional`. Restore it into `Teacher(positional=..., **protocol['model'])`.
`model.encode(x,lengths)` exposes contextual per-position representations;
`model.input(x)` exposes the local input projection. Their distinction matters
for later symbolic extraction: contextual features can already contain temporal
computation. Neither kind of representation is yet an invented Boolean predicate.

Datasets, predictions, protocols, source snapshots, selected/recovery checkpoints,
training histories and replay audits are preserved. The three seeds share one
synthetic data family; they do not establish cross-world or unseen-task behavior.
No empirical advantage is asserted until the frozen run is evaluated.
