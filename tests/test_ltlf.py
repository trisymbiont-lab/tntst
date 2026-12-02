"""Endpoint fixtures and bounded exhaustive LTLf conformance checks."""
from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from persistent_symbolic.ltlf import Formula, TRUE, FALSE, atom, make, evaluate, evaluate_all


def oracle(f, trace, i):
    """Quantified witness semantics, independent of the evaluator's recurrences."""
    op = f.op
    if op == 'atom':
        return trace[i][f.name]
    if op in ('true', 'false'):
        return op == 'true'
    if op == 'last':
        return i == len(trace) - 1
    if op == 'not':
        return not oracle(f.args[0], trace, i)
    if op in ('X', 'Xw'):
        return (op == 'Xw') if i + 1 == len(trace) else oracle(f.args[0], trace, i + 1)
    if op == 'F':
        return any(oracle(f.args[0], trace, j) for j in range(i, len(trace)))
    if op == 'G':
        return all(oracle(f.args[0], trace, j) for j in range(i, len(trace)))
    a, b = f.args
    if op in ('U', 'W'):
        witnessed = any(oracle(b, trace, j) and all(oracle(a, trace, k) for k in range(i, j))
                        for j in range(i, len(trace)))
        return witnessed or (op == 'W' and all(oracle(a, trace, j) for j in range(i, len(trace))))
    if op == 'R':
        return all(oracle(b, trace, j) or any(oracle(a, trace, k) for k in range(i, j))
                   for j in range(i, len(trace)))
    x, y = oracle(a, trace, i), oracle(b, trace, i)
    return {'and': lambda: x and y, 'or': lambda: x or y,
            'implies': lambda: not x or y, 'iff': lambda: x == y}[op]()


def traces(max_length):
    states = [dict(zip(('p', 'q'), values)) for values in product((False, True), repeat=2)]
    for length in range(1, max_length + 1):
        yield from product(states, repeat=length)


def core_formulas(max_nodes):
    by_size = {1: [atom('p'), atom('q'), TRUE, FALSE]}
    for size in range(2, max_nodes + 1):
        rows = [make(op, child) for op in ('not', 'X') for child in by_size[size - 1]]
        for left_size in range(1, size - 1):
            rows.extend(make(op, a, b) for op in ('and', 'U')
                        for a in by_size[left_size] for b in by_size[size - left_size - 1])
        by_size[size] = rows
    return [f for size in by_size for f in by_size[size]]


class LTLfTests(unittest.TestCase):
    def setUp(self):
        self.p, self.q = atom('p'), atom('q')

    def test_singleton_endpoints(self):
        for p, q in product((False, True), repeat=2):
            trace = [{'p': p, 'q': q}]
            fixtures = [(make('X', self.p), False), (make('Xw', self.p), True),
                        (make('F', self.p), p), (make('G', self.p), p),
                        (make('U', self.p, self.q), q), (make('R', self.p, self.q), q),
                        (make('W', self.p, self.q), p or q), (make('last'), True)]
            for f, expected in fixtures:
                self.assertIs(evaluate(f, trace), expected)

    def test_until_requires_witness_but_not_left_at_witness(self):
        f = make('U', self.p, self.q)
        self.assertFalse(evaluate(f, [{'p': True, 'q': False}] * 3))
        self.assertTrue(evaluate(f, [{'p': True, 'q': False}, {'p': False, 'q': True}]))
        self.assertTrue(evaluate(f, [{'p': False, 'q': True}]))
        self.assertFalse(evaluate(f, [{'p': False, 'q': False}, {'p': True, 'q': True}]))

    def test_release_requires_right_at_release(self):
        f = make('R', self.p, self.q)
        self.assertFalse(evaluate(f, [{'p': True, 'q': False}]))
        self.assertTrue(evaluate(f, [{'p': True, 'q': True}, {'p': False, 'q': False}]))
        self.assertTrue(evaluate(f, [{'p': False, 'q': True}] * 3))
        self.assertFalse(evaluate(f, [{'p': False, 'q': True}, {'p': True, 'q': False}]))

    def test_strict_order_and_simultaneous_events(self):
        f = make('F', make('and', self.p, make('X', make('F', self.q))))
        ordered = [{'p': True, 'q': False}, {'p': False, 'q': True}]
        self.assertTrue(evaluate(f, ordered))
        self.assertFalse(evaluate(f, ordered[::-1]))
        self.assertFalse(evaluate(f, [{'p': True, 'q': True}]))
        self.assertTrue(evaluate(make('F', make('and', self.p, make('F', self.q))),
                                 [{'p': True, 'q': True}]))

    def test_response_vacuity_and_actual_termination(self):
        f = make('G', make('implies', self.p, make('F', self.q)))
        self.assertTrue(evaluate(f, [{'p': False, 'q': False}]))
        self.assertFalse(evaluate(f, [{'p': True, 'q': False}]))
        self.assertTrue(evaluate(f, [{'p': True, 'q': False}, {'p': False, 'q': True}]))
        self.assertTrue(evaluate(f, [{'p': True, 'q': True}]))

    def test_next_is_sensitive_to_repeated_frames(self):
        f = make('X', self.q)
        trace = [{'p': True, 'q': False}, {'p': False, 'q': True}]
        self.assertTrue(evaluate(f, trace))
        self.assertFalse(evaluate(f, [trace[0], *trace]))

    def test_known_invalid_infinite_trace_rewrite(self):
        # Negation must exchange strong and weak next on finite traces.
        trace = [{'p': True, 'q': False}]
        self.assertTrue(evaluate(make('not', make('X', self.p)), trace))
        self.assertFalse(evaluate(make('X', make('not', self.p)), trace))
        self.assertTrue(evaluate(make('Xw', make('not', self.p)), trace))

    def test_core_exhaustive_witness_agreement(self):
        formulas = core_formulas(5)
        self.assertEqual(len(formulas), 1628)
        samples = list(traces(3))
        self.assertEqual(len(samples), 84)
        for f in formulas:
            for trace in samples:
                expected = tuple(oracle(f, trace, i) for i in range(len(trace)))
                self.assertEqual(evaluate_all(f, trace), expected, (f, trace))

    def test_derived_equivalences_and_unfoldings(self):
        p, q = self.p, self.q
        neg = lambda f: make('not', f)
        pairs = [
            (make('or', p, q), neg(make('and', neg(p), neg(q)))),
            (make('implies', p, q), make('or', neg(p), q)),
            (make('iff', p, q), make('and', make('implies', p, q), make('implies', q, p))),
            (make('F', p), make('U', TRUE, p)),
            (make('G', p), neg(make('F', neg(p)))),
            (make('Xw', p), neg(make('X', neg(p)))),
            (neg(make('X', p)), make('Xw', neg(p))),
            (make('R', p, q), neg(make('U', neg(p), neg(q)))),
            (make('W', p, q), make('or', make('U', p, q), make('G', p))),
            (make('last'), neg(make('X', TRUE))),
            (make('F', p), make('or', p, make('X', make('F', p)))),
            (make('G', p), make('and', p, make('Xw', make('G', p)))),
            (make('U', p, q), make('or', q, make('and', p, make('X', make('U', p, q))))),
            (make('R', p, q), make('and', q, make('or', p, make('Xw', make('R', p, q))))),
            (make('W', p, q), make('or', q, make('and', p, make('Xw', make('W', p, q))))),
        ]
        for trace in traces(4):
            for left, right in pairs:
                self.assertEqual(evaluate_all(left, trace), evaluate_all(right, trace), (left, trace))
                self.assertEqual(evaluate_all(left, trace), tuple(oracle(left, trace, i) for i in range(len(trace))))

    def test_nested_derived_witness_agreement(self):
        rng = random.Random(20261004)
        unary = ['not', 'X', 'Xw', 'F', 'G']
        binary = ['and', 'or', 'implies', 'iff', 'U', 'R', 'W']
        def generate(depth):
            if depth == 0 or rng.random() < .25:
                return rng.choice([self.p, self.q, TRUE, FALSE, make('last')])
            if rng.random() < .5:
                return make(rng.choice(unary), generate(depth - 1))
            return make(rng.choice(binary), generate(depth - 1), generate(depth - 1))
        formulas = [generate(4) for _ in range(100)]
        for trace in traces(4):
            for f in formulas:
                self.assertEqual(evaluate_all(f, trace), tuple(oracle(f, trace, i) for i in range(len(trace))))

    def test_total_boolean_trace_contract(self):
        bad = [[], 'p', {'p': True}, [None], [{'p': 1}], [{'p': .5}], [{'p': None}],
               [{'p': True}, {}], [{'q': True}], [{'bad name': True}], [{1: True}]]
        for trace in bad:
            with self.assertRaises(ValueError, msg=repr(trace)):
                evaluate(self.p, trace)
        self.assertTrue(evaluate(TRUE, [{}]))
        for position in [-1, 1, True, .0, '0']:
            with self.assertRaises(ValueError):
                evaluate(self.p, [{'p': True}], position)

    def test_serialization_and_invalid_ast(self):
        for f in core_formulas(4) + [make('Xw', self.p), make('last'), atom('X')]:
            self.assertEqual(Formula.from_data(f.to_data()), f)
        invalid = [['X', []], ['X', [['true', []], ['false', []]]], ['unknown', []],
                   ['atom', 'bad name'], ['atom', []], ['true', None], {}, ['true'],
                   ['true', [], 'extra'], [0, []]]
        for data in invalid:
            with self.assertRaises(ValueError):
                Formula.from_data(data)
        with self.assertRaises(ValueError):
            Formula('true', name='p')
        with self.assertRaises(ValueError):
            Formula('not', [self.p])


if __name__ == '__main__':
    unittest.main()
