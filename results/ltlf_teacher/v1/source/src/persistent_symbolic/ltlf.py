"""Boolean LTLf on nonempty, completed finite traces.

Normative contract: research/ntst_colearn/LTLF_SPECIFICATION_V1.md.
No fuzzy truth, implicit missing values, padding, or prefix-monitoring semantics.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re


ARITY = {'true': 0, 'false': 0, 'last': 0, 'not': 1, 'X': 1, 'Xw': 1,
         'F': 1, 'G': 1, 'and': 2, 'or': 2, 'implies': 2, 'iff': 2,
         'U': 2, 'R': 2, 'W': 2}
IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')


@dataclass(frozen=True)
class Formula:
    op: str
    args: tuple = ()
    name: str | None = None

    def __post_init__(self):
        if type(self.op) is not str or type(self.args) is not tuple:
            raise ValueError('Operator must be a string; children must be a tuple')
        if not all(isinstance(child, Formula) for child in self.args):
            raise ValueError('Every child must be a Formula')
        if self.op == 'atom':
            if self.args or type(self.name) is not str or not IDENTIFIER.fullmatch(self.name):
                raise ValueError('Atom needs an identifier and no children')
        elif self.op not in ARITY or len(self.args) != ARITY[self.op] or self.name is not None:
            raise ValueError('Invalid operator, arity, or unexpected atom name')

    @property
    def atoms(self):
        if self.op == 'atom':
            return frozenset([self.name])
        return frozenset().union(*(child.atoms for child in self.args))

    def to_data(self):
        if self.op == 'atom':
            return ['atom', self.name]
        return [self.op, [child.to_data() for child in self.args]]

    @classmethod
    def from_data(cls, data):
        if type(data) is not list or len(data) != 2 or type(data[0]) is not str:
            raise ValueError('Expected [operator, children] or ["atom", identifier]')
        if data[0] == 'atom':
            return cls('atom', name=data[1])
        if type(data[1]) is not list:
            raise ValueError('Children must be a list')
        return cls(data[0], tuple(cls.from_data(child) for child in data[1]))


def atom(name):
    return Formula('atom', name=name)


def make(op, *args):
    return Formula(op, tuple(args))


TRUE = make('true')
FALSE = make('false')


def _validate(formula, trace):
    if not isinstance(formula, Formula):
        raise ValueError('Expected a Formula')
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)) or not trace:
        raise ValueError('Trace must be a nonempty sequence of complete Boolean states')
    alphabet = None
    for state in trace:
        if not isinstance(state, Mapping):
            raise ValueError('Each state must be a mapping from identifiers to bool')
        if any(type(key) is not str or not IDENTIFIER.fullmatch(key) for key in state):
            raise ValueError('Invalid proposition identifier')
        if any(type(value) is not bool for value in state.values()):
            raise ValueError('Truth values must be Python bool, not scores or missing values')
        if alphabet is None:
            alphabet = frozenset(state)
        if frozenset(state) != alphabet:
            raise ValueError('Every state must explicitly assign the same proposition alphabet')
    if not formula.atoms <= alphabet:
        raise ValueError('Trace is missing propositions used by the formula')


def evaluate_all(formula, trace):
    """Return truth at every real position of a completed trace, as a bool tuple."""
    _validate(formula, trace)
    n = len(trace)
    cache = {}

    def visit(f):
        if f in cache:
            return cache[f]
        op = f.op
        children = [visit(child) for child in f.args]
        if op == 'atom':
            result = tuple(state[f.name] for state in trace)
        elif op in ('true', 'false'):
            result = (op == 'true',) * n
        elif op == 'last':
            result = (False,) * (n - 1) + (True,)
        elif op == 'not':
            result = tuple(not x for x in children[0])
        elif op in ('X', 'Xw'):
            result = children[0][1:] + (op == 'Xw',)
        elif op in ('and', 'or', 'implies', 'iff'):
            a, b = children
            operations = {'and': lambda x, y: x and y, 'or': lambda x, y: x or y,
                          'implies': lambda x, y: not x or y, 'iff': lambda x, y: x == y}
            result = tuple(operations[op](x, y) for x, y in zip(a, b))
        else:
            # Boundary accumulators implement strong/weak continuation only.
            # They are not an extra state or a definition of truth on an empty trace.
            carry = op in ('G', 'R', 'W')
            values = [False] * n
            for i in range(n - 1, -1, -1):
                a = children[0][i]
                if op == 'F':
                    carry = a or carry
                elif op == 'G':
                    carry = a and carry
                elif op in ('U', 'W'):
                    carry = children[1][i] or (a and carry)
                elif op == 'R':
                    carry = children[1][i] and (a or carry)
                else:
                    raise AssertionError('Validated operator is not implemented')
                values[i] = carry
            result = tuple(values)
        cache[f] = result
        return result

    return visit(formula)


def evaluate(formula, trace, position=0):
    """Evaluate at a real position; position zero is whole-trace satisfaction."""
    values = evaluate_all(formula, trace)
    if type(position) is not int or not 0 <= position < len(values):
        raise ValueError('Position must be an integer within the nonempty trace')
    return values[position]
