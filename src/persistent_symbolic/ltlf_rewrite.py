"""Finite-trace rewrites and exact, resource-bounded equivalence decisions.

Equivalence explores closure of backward subformula truth vectors over all
valuations. A completed closure covers ALL nonempty finite trace lengths.
Exhausting a resource bound returns unknown, never equivalent.
"""
from collections import deque
from functools import lru_cache
from itertools import product

from .ltlf import Formula, TRUE, FALSE, make, evaluate


def key(f):
    return (f.op, f.name or '', tuple(key(x) for x in f.args))


def size(f):
    return 1 + sum(size(x) for x in f.args)


@lru_cache(maxsize=32768)
def normalize(f):
    if not isinstance(f, Formula):
        raise ValueError('Expected a Formula')
    op = f.op
    a = tuple(normalize(x) for x in f.args)
    if not a:
        return f
    if op == 'implies':
        return normalize(make('or', make('not', a[0]), a[1]))
    if op == 'iff':
        return normalize(make('or', make('and', *a),
                              make('and', *(make('not', x) for x in a))))
    if op == 'W':
        return normalize(make('or', make('U', *a), make('G', a[0])))
    if op == 'not':
        x = a[0]
        if x == TRUE: return FALSE
        if x == FALSE: return TRUE
        if x.op == 'not': return x.args[0]
        if x.op == 'last': return make('X', TRUE)
        dual = {'and':'or', 'or':'and', 'X':'Xw', 'Xw':'X',
                'F':'G', 'G':'F', 'U':'R', 'R':'U'}
        if x.op in dual:
            return normalize(make(dual[x.op], *(make('not', c) for c in x.args)))
        return make('not', x)
    if op in ('and','or'):
        flat=[]
        def gather(x):
            if x.op == op:
                for c in x.args: gather(c)
            else: flat.append(x)
        for x in a: gather(x)
        identity, annihilator = (TRUE,FALSE) if op=='and' else (FALSE,TRUE)
        if annihilator in flat: return annihilator
        terms=set(flat)-{identity}
        if any(x.op=='not' and x.args[0] in terms for x in terms): return annihilator
        other='or' if op=='and' else 'and'
        # Boolean absorption; terms are already flattened and normalized.
        terms={x for x in terms if not (x.op==other and any(c in terms for c in x.args))}
        if not terms: return identity
        ordered=sorted(terms,key=key)
        result=ordered[-1]
        for x in reversed(ordered[:-1]): result=make(op,x,result)
        return result
    if op in ('F','G'):
        x=a[0]
        if x in (TRUE,FALSE): return x
        if x.op==op: return x
    if op=='X' and a[0]==FALSE: return FALSE
    if op=='Xw':
        if a[0]==TRUE: return TRUE
        if a[0]==FALSE: return make('last')
    if op=='U':
        left,right=a
        if right in (TRUE,FALSE): return right
        if left==FALSE or left==right: return right
        if left==TRUE: return normalize(make('F',right))
    if op=='R':
        left,right=a
        if right in (TRUE,FALSE): return right
        if left==TRUE or left==right: return right
        if left==FALSE: return normalize(make('G',right))
    return make(op,*a)


def equivalent(left, right, *, max_states=4096, max_transitions=100000, max_atoms=8):
    """Return equivalent / different (with witness) / unknown.

    No finite-length cutoff. The cap is on reachable states/transition work.
    Atoms denote a shared fixed vocabulary, with arbitrary Boolean valuations.
    """
    if min(max_states,max_transitions)<1 or max_atoms<0:
        raise ValueError('Invalid equivalence resource bounds')
    left,right=normalize(left),normalize(right)
    if left==right:
        return dict(status='equivalent',method='finite_trace_rewrite',states=0,transitions=0)
    atoms=sorted(left.atoms|right.atoms)
    if len(atoms)>max_atoms:
        return dict(status='unknown',reason='atom_budget',states=0,transitions=0)
    sub=[];indices={}
    def add(f):
        if f in indices:return
        for x in f.args:add(x)
        indices[f]=len(sub);sub.append(f)
    add(left);add(right)
    valuations=[dict(zip(atoms,v)) for v in product((False,True),repeat=len(atoms))]
    # None is a boundary marker, never an admissible trace or truth assignment.
    pending=deque([(None,())]);seen=set();transitions=0
    while pending:
        suffix,witness=pending.popleft()
        for state in valuations:
            if transitions>=max_transitions:
                return dict(status='unknown',reason='transition_budget',states=len(seen),transitions=transitions)
            values=[]
            for f in sub:
                op=f.op;c=[values[indices[x]] for x in f.args]
                nxt=lambda node, end: end if suffix is None else suffix[indices[node]]
                if op=='atom':v=state[f.name]
                elif op in ('true','false'):v=op=='true'
                elif op=='last':v=suffix is None
                elif op=='not':v=not c[0]
                elif op=='and':v=c[0] and c[1]
                elif op=='or':v=c[0] or c[1]
                elif op=='X':v=nxt(f.args[0],False)
                elif op=='Xw':v=nxt(f.args[0],True)
                elif op=='F':v=c[0] or nxt(f,False)
                elif op=='G':v=c[0] and nxt(f,True)
                elif op=='U':v=c[1] or (c[0] and nxt(f,False))
                elif op=='R':v=c[1] and (c[0] or nxt(f,True))
                else:raise AssertionError(op)
                values.append(bool(v))
            transitions+=1
            vector=tuple(values)
            trace=(state,)+witness
            if values[indices[left]]!=values[indices[right]]:
                assert evaluate(left,trace)!=evaluate(right,trace)
                return dict(status='different',counterexample=list(trace),states=len(seen),transitions=transitions)
            if vector not in seen:
                if len(seen)>=max_states:
                    return dict(status='unknown',reason='state_budget',states=len(seen),transitions=transitions)
                seen.add(vector);pending.append((vector,trace))
    return dict(status='equivalent',method='complete_backward_state_closure',states=len(seen),transitions=transitions)


def deduplicate(formulas, **limits):
    """Intern normalized subgraphs, then merge only proved-equivalent nodes.

    Returns input-aligned canonical representatives and a proof ledger. Resource
    exhaustion leaves nodes distinct. This is not a complete minimal-form solver.
    """
    normalized=[normalize(f) for f in formulas]
    all_nodes=set()
    def visit(f):
        if f in all_nodes:return
        all_nodes.add(f)
        for child in f.args:visit(child)
    for f in normalized:visit(f)
    representatives=[];mapping={};ledger=[]
    for node in sorted(all_nodes,key=lambda f:(size(f),key(f))):
        candidate=normalize(Formula(node.op,tuple(mapping[c] for c in node.args),node.name))
        for representative in representatives:
            proof=equivalent(candidate,representative,**limits)
            ledger.append(dict(candidate=candidate.to_data(),representative=representative.to_data(),**proof))
            if proof['status']=='equivalent':
                mapping[node]=representative
                break
        else:
            mapping[node]=candidate
            if candidate not in representatives:representatives.append(candidate)
    return [mapping[f] for f in normalized],ledger
