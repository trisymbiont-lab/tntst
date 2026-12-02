"""Exact propositional semantics. Exponential enumeration is deliberately bounded."""
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()

    def __str__(self):
        return self.op if not self.args else f"{self.op} ( {' '.join(map(str, self.args))} )"

    @property
    def atoms(self):
        if not self.args:
            return set() if self.op in ('TRUE', 'FALSE') else {self.op}
        return set().union(*(a.atoms for a in self.args))

    @property
    def size(self):
        return 1 + sum(a.size for a in self.args)

    @property
    def depth(self):
        return 0 if not self.args else 1 + max(a.depth for a in self.args)

    def evaluate(self, values):
        if not self.args:
            return self.op == 'TRUE' if self.op in ('TRUE', 'FALSE') else values[self.op]
        xs = [a.evaluate(values) for a in self.args]
        return {'not': lambda: not xs[0], 'and': lambda: all(xs),
                'or': lambda: any(xs), 'implies': lambda: not xs[0] or xs[1],
                'iff': lambda: xs[0] == xs[1]}[self.op]()

    def encode(self):
        return [self.op, [a.encode() for a in self.args]]

    @classmethod
    def decode(cls, data):
        return cls(data[0], tuple(cls.decode(a) for a in data[1]))


def make(op, *args):
    expected = {'not': 1, 'and': 2, 'or': 2, 'implies': 2, 'iff': 2}
    if op not in expected or len(args) != expected[op]:
        raise ValueError('Invalid operator or arity')
    if op == 'not':
        a = args[0]
        if a.op == 'not':
            return a.args[0]
        if a.op in ('TRUE', 'FALSE'):
            return Expr('FALSE' if a.op == 'TRUE' else 'TRUE')
    if op in ('and', 'or', 'iff'):
        args = tuple(sorted(args, key=str))
        if args[0] == args[1]:
            return Expr('TRUE') if op == 'iff' else args[0]
    if op in ('and', 'or'):
        identity, absorbing = ('TRUE', 'FALSE') if op == 'and' else ('FALSE', 'TRUE')
        if Expr(absorbing) in args:
            return Expr(absorbing)
        if Expr(identity) in args:
            return next(a for a in args if a != Expr(identity))
    return Expr(op, tuple(args))


def assignments(atoms, max_atoms=12):
    atoms = sorted(atoms)
    if len(atoms) > max_atoms:
        raise ValueError(f'Exact solver limited to {max_atoms} atoms')
    return [dict(zip(atoms, row)) for row in product((False, True), repeat=len(atoms))]


def classify(theory, facts, query):
    """Facts are episode-local assumptions, never persistent assertions."""
    expressions = list(theory) + list(facts)
    atoms = query.atoms.union(*(e.atoms for e in expressions))
    outcomes = {query.evaluate(v) for v in assignments(atoms)
                if all(e.evaluate(v) for e in expressions)}
    if not outcomes:
        return 'INCONSISTENT'
    return 'UNKNOWN' if len(outcomes) == 2 else ('TRUE' if True in outcomes else 'FALSE')
