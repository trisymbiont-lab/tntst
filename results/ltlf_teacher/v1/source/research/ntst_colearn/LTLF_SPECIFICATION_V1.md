# LTLf v1: Boolean semantics on completed finite traces

Status: normative research contract with an executable reference evaluator.
Created 2026-10-04 following the user's direction to start with precise LTLf,
before FLTLf. This is a new specification, outside the frozen GPI experiments.

This version uses classical, two-valued propositional LTL on **nonempty finite
traces**. It defines no fuzzy/quantitative truth values, learned logical operators,
attention mechanism, or semantics for an unfinished episode. Any later extension
requires its own specification and conformance relationship to this Boolean base.

## 1. Semantic domain and binding

Let AP be a fixed finite set of proposition names. A trace is
`sigma = (s_0, ..., s_(n-1))`, with `n >= 1` and `s_i subseteq AP`.
Membership means true; nonmembership means false. Positions are integers
`0 <= i < n`. There is no position n, implicit terminal observation, infinite
continuation, or repeated final frame. Whole-trace satisfaction means satisfaction
at position zero: `sigma |= phi` iff `sigma, 0 |= phi`.

One position means one declared observation step. Sampling frequency belongs to
the data protocol; temporal operators are not wall-clock duration constraints.
The full sequence, including repeated observations, is semantically significant.
All atom meanings and object bindings remain fixed throughout an episode.

The executable API represents a state as a **total mapping** from AP to Python
`bool`. Every state must supply exactly the same keys, and every formula atom
must be present. This deliberately distinguishes false from omitted/unknown.
Scores, floats, integers, None, missing columns and inconsistent alphabets raise
ValueError. A sequence containing `{}` is a valid state sequence over empty AP;
an empty sequence is rejected. This input contract is a project design choice.

## 2. Core grammar and exact satisfaction relation

The core is:

```text
phi ::= true | false | p | not(phi) | and(phi, phi) | X(phi) | U(phi, phi)
p in AP
```

The following clauses completely determine truth:

```text
sigma,i |= true              always
sigma,i |= false             never
sigma,i |= p                 iff p in s_i
sigma,i |= not(phi)           iff not (sigma,i |= phi)
sigma,i |= and(phi,psi)       iff (sigma,i |= phi) and (sigma,i |= psi)
sigma,i |= X(phi)             iff i+1 < n and sigma,i+1 |= phi
sigma,i |= U(phi,psi)         iff there exists j in [i,n-1] such that
                                  sigma,j |= psi, and
                                  for every k in [i,j), sigma,k |= phi
```

X is **strong next**. U is **strong until**, with phi on the left and psi on the
right. A witness for psi is mandatory; it may be the current position. Phi is
required strictly before the witness, not at the witness. Quantification over
`[i,i)` is vacuous. The convention follows the formal satisfaction clauses in
[De Giacomo and Vardi, IJCAI 2013, Section 2](https://www.cs.rice.edu/~vardi/papers/ijcai13.pdf).
Use those clauses rather than informal descriptions when checking operand order.

## 3. Derived operators

These are exact abbreviations, not alternative truth functions:

| Notation / AST operator | Definition |
|---|---|
| `phi or psi` / `or` | `not(and(not(phi),not(psi)))` |
| `phi -> psi` / `implies` | `or(not(phi),psi)` |
| `phi <-> psi` / `iff` | `and(implies(phi,psi),implies(psi,phi))` |
| `F phi` / `F` | `U(true,phi)` |
| `G phi` / `G` | `not(F(not(phi)))` |
| `Xw phi` / `Xw` | `not(X(not(phi)))` |
| `phi R psi` / `R` | `not(U(not(phi),not(psi)))` |
| `phi W psi` / `W` | `or(U(phi,psi),G(phi))` |
| `Last` / `last` | `not(X(true))` |

F and G include the current position. Xw is weak next, R is release, and W is
weak until. Release requires psi through and including the first phi position,
or throughout the remaining trace if phi never occurs. Weak until permits phi
throughout the remaining trace without a psi witness. The independent
[flloat implementation](https://github.com/whitemech/flloat/blob/master/flloat/ltlf.py)
also distinguishes strong and weak next and uses the negated-until release dual.
Its empty-trace conventions are outside this specification's domain.

At the final position, writing a and b for the current truth of phi and psi:

| Formula | Final-position truth |
|---|---|
| `X phi` | false |
| `Xw phi` | true |
| `F phi`, `G phi` | a |
| `phi U psi`, `phi R psi` | b |
| `phi W psi` | a or b |
| `Last` | true |

These rules also apply to a singleton trace, which is not an empty trace.

## 4. Backward evaluator and equivalences

The implementation computes each subformula at every position, working backward
for temporal operators. The following unfoldings hold at every real position:

```text
F(phi)   = phi or X(F(phi))
G(phi)   = phi and Xw(G(phi))
phi U psi = psi or (phi and X(phi U psi))
phi R psi = psi and (phi or Xw(phi R psi))
phi W psi = psi or (phi and Xw(phi W psi))
```

For backward accumulation, F/U start with a false continuation; G/R/W start with
a true continuation. These are algorithmic boundary values, not evaluations at
an invented state beyond the episode. Correctness follows by structural induction
on the formula and backward induction on positions using the witness definition
of U and the derived dualities. In particular, a U witness is either i itself or
a later witness reached after phi holds at i.

The implementation and bounded conformance checks are evidence for this contract;
they are not a machine-checked proof for all formulas or a certification of future
optimized implementations. No parser, simplifier, monitor, or automaton compiler
is implicitly certified by the evaluator tests.

An especially dangerous invalid rewrite is `not(X(phi)) = X(not(phi))`. At the
last position its left side is true and its right side is false. The valid
rewrite is `not(X(phi)) = Xw(not(phi))`. Likewise G unfolds with weak next.
Any later simplifier must preserve **finite-trace** equivalence.

## 5. Concrete temporal meanings and vacuity

These examples are design consequences of the clauses above:

- `F p`: p occurs now or later, before the episode ends.
- `F(and(p,X(F(q))))`: some p occurrence has a strictly later q occurrence.
  Simultaneous p and q in a singleton episode do not satisfy it.
- `G(implies(p,F(q)))`: every p occurrence has a q occurrence at that position
  or later. A single q may discharge several earlier p occurrences.
- `G(implies(p,X(F(q))))`: every p requires a strictly later q; a final-state
  p therefore violates the formula, even if q also holds there.
- `G(implies(grasp,U(holding,placed)))`: for each grasp, placement occurs at
  or after that position and holding is true at every intervening position
  strictly before placement. If grasp and placed coincide, no holding at that
  position is required by U. If no grasp occurs, the implication is vacuously
  true. It does not require a grasp, unique placement, or matching event counts.

Dataset protocols must decide whether vacuous positives are intended and include
counterexamples that distinguish strict order, simultaneity, absent triggers,
missing responses, and repeated triggers. Add explicit conjuncts when a task
requires occurrence or persistence beyond what the displayed formula states.

## 6. Completed traces versus unfinished episodes

This evaluator always treats its supplied trace as complete. It returns a bool.
Truncating an episode and evaluating the prefix computes truth *if it ended
there*. It does not predict the truth of the eventual episode.

Correction to the preceding conversation: "pending" is not a third LTLf truth
value. A future monitoring layer could quantify over permitted finite extensions
of an observed prefix, marking an obligation settled true, settled false, or
undetermined. It must separately specify allowed extensions and whether the
episode may end immediately. The v1 API implements none of those classifications.
For example, a prefix with no p falsifies F p if ended now, but an extension
containing p satisfies it. A currently true G p may be falsified by an extension.

Do not use future observations in an online predictor. Offline completed-trace
classification may evaluate the full trace. Which information a model may access
belongs in each experiment protocol; LTLf truth alone supplies no causal policy.

## 7. Trace handling and future neural interfaces

Batch padding is never part of a trace. Callers must slice to the declared true
length before evaluation. No API argument silently pads, truncates, smooths,
repeats the final observation, or treats a missing proposition as false.

Attention may eventually produce features or ground propositions, but it must
not silently remove time positions, change adjacency, or rebind an atom's object
identity. Next is sensitive to inserted/deleted/repeated frames. A learned
predicate's threshold, equality convention, feature support, and permitted time
context must be fixed in its experiment protocol. Their uncertainty stays outside
the Boolean evaluator. An observation model's mistake is not a change to logical
truth functions. This version does not introduce attention or predicate learning.

## 8. Executable representation and validation

Reference implementation: [src/persistent_symbolic/ltlf.py](../../src/persistent_symbolic/ltlf.py).
Conformance suite: [tests/test_ltlf.py](../../tests/test_ltlf.py).

Formulas are immutable ASTs. Atoms are tagged separately from operators, so the
atom named `X` cannot be mistaken for next. Identifiers match
`[A-Za-z_][A-Za-z0-9_]*`. Operator names and arities are exact and case-sensitive.
All binary operators have exactly two ordered children; all parentheses are
represented structurally. No textual infix grammar or precedence is assumed.

Canonical JSON-compatible form:

```json
["U", [["atom", "holding"], ["atom", "placed"]]]
```

An atom encodes as `["atom", "name"]`; every other operator encodes as
`["operator", [children...]]`, including zero-child constants and last.
Malformed ASTs, unknown operators, wrong arities and invalid names are errors.
Round-tripping does not simplify formulas or change child order.

`evaluate(formula, trace, position=0)` returns a bool. `evaluate_all(formula,
trace)` returns a tuple of n bools, one for every real position. Negative,
out-of-range, noninteger and Boolean positions are errors. The evaluator has
O(n * number-of-distinct-subformulas) table work and storage, apart from Python
AST hashing/validation overhead; it is a correctness baseline, not a throughput
benchmark. Very deep ASTs are subject to Python recursion limits.

Run from the repository root:

```powershell
python -m unittest discover -s tests -p 'test_ltlf.py' -v
```

The suite includes explicit endpoint/vacuity/order fixtures; all 1,628 core ASTs
through five nodes over p/q/true/false on all 84 traces of lengths 1..3; derived
identities on all 340 traces of lengths 1..4; and 100 seeded nested formula draws
through depth four on those 340 traces. Every position is checked against a
separate witness-quantifying oracle. These are bounded tests, with no assertion
that enumeration covers arbitrary formulas. See [validation record](LTLF_VALIDATION_V1.md).

## 9. Change control and next gate

This contract is independent of the original GPI freeze. Preserve the freeze and
its results. A change to endpoint conventions, trace domain, operator meanings,
truth-value domain or monitoring interpretation requires an explicitly versioned
specification and new conformance results. Later neural/attention experiments
must first match this evaluator on crisp Boolean traces. FLTLf is deferred; this
document does not assume which additional semantics that name will eventually
denote. No new NTST/COLearn training experiment is claimed by this specification.
