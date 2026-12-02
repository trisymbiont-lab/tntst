"""Exact vector LTLf semantics, a restricted program catalog, and residual learning."""
import json
import numpy as np
from ltlf_teacher import ATOMS
from persistent_symbolic.ltlf import Formula, TRUE, FALSE, atom, make


def size(f):
    return 1 + sum(size(a) for a in f.args)


def text(f):
    if f.op == 'atom': return f.name
    if not f.args: return f.op
    if len(f.args) == 1: return f'{f.op}({text(f.args[0])})'
    return f'({text(f.args[0])} {f.op} {text(f.args[1])})'


def xor(a, b):
    if a == FALSE: return b
    if b == FALSE: return a
    if a == b: return FALSE
    return make('not', make('iff', a, b))


def catalog(max_nodes=7):
    """Label-blind grammar: literals, unary chains, at most one binary operator."""
    literals = [TRUE, FALSE] + [v for name in ATOMS for v in (atom(name), make('not', atom(name)))]
    chains = set(literals)
    layer = set(literals)
    for _ in range(2):
        layer = {make(op, child) for op in ('X','F','G') for child in layer}
        chains.update(layer)
    programs = set(chains)
    for a in literals:
        for b in chains:
            for left, right in ((a,b),(b,a)):
                for op in ('and','or','implies','U'):
                    base = make(op,left,right)
                    for f in [base] + [make(unary,base) for unary in ('X','F','G')]:
                        if size(f) <= max_nodes: programs.add(f)
    return sorted(programs, key=lambda f:(size(f),json.dumps(f.to_data())))


def vector_truth(f, x, lengths, cache=None):
    """Truth at every real time, [time,trace]. Padding is outside the trace."""
    if x.dtype != np.bool_ or x.ndim != 3 or x.shape[2] != len(ATOMS):
        raise ValueError('Boolean [trace,time,5] input required')
    if lengths.shape != (len(x),) or not np.issubdtype(lengths.dtype,np.integer) or np.any(lengths < 1) or np.any(lengths > x.shape[1]):
        raise ValueError('Valid nonempty integer trace lengths required')
    valid = np.arange(x.shape[1])[:,None] < lengths[None,:]
    def visit(g):
        if cache is not None and g in cache: return cache[g]
        op = g.op
        children = [visit(a) for a in g.args]
        if op == 'atom': result = x[:,:,ATOMS.index(g.name)].T & valid
        elif op == 'true': result = valid.copy()
        elif op == 'false': result = np.zeros_like(valid)
        elif op == 'last': result = np.arange(x.shape[1])[:,None] == lengths[None,:]-1
        elif op == 'not': result = ~children[0] & valid
        elif op in ('X','Xw'):
            result = np.zeros_like(valid)
            result[:-1] = children[0][1:]
            if op == 'Xw': result[np.arange(x.shape[1])[:,None] == lengths[None,:]-1] = True
            result &= valid
        elif op in ('and','or','implies','iff'):
            a,b=children
            if op=='and': result=a&b
            elif op=='or': result=a|b
            elif op=='implies': result=(~a|b)&valid
            else: result=(a==b)&valid
        else:
            boundary = op in ('G','R','W')
            carry = np.full(len(x),boundary,dtype=bool)
            result = np.zeros_like(valid)
            for t in range(x.shape[1]-1,-1,-1):
                a=children[0][t]
                if op=='F': value=a|carry
                elif op=='G': value=a&carry
                elif op in ('U','W'): value=children[1][t]|(a&carry)
                elif op=='R': value=children[1][t]&(a|carry)
                else: raise ValueError('Unsupported operator: '+op)
                carry=np.where(valid[t],value,boundary)
                result[t]=carry&valid[t]
        return result
    return visit(f)


def bank(programs, x, lengths):
    # Cache only shared unary subexpressions; do not retain every full truth table.
    cache={}
    def collect(f):
        for a in f.args: collect(a)
        if len(f.args)<2 and (not f.args or f.args[0] in cache):
            cache[f]=vector_truth(f,x,lengths,cache)
    for f in programs: collect(f)
    return np.array([vector_truth(f,x,lengths,cache)[0] for f in programs],dtype=bool)


def weights(y):
    result=np.empty(y.shape,dtype=np.float64)
    for j in range(y.shape[1]):
        count=int(y[:,j].sum())
        if 0<count<len(y): result[:,j]=np.where(y[:,j],.5/count,.5/(len(y)-count))
        else: result[:,j]=1/len(y)
    return result


def fit(programs, train_bank, validation_bank, train_target, validation_target,
        train_weights=None, validation_weights=None, shortlist=64):
    """No task ASTs or held-out inputs. Validation sees only train-shortlisted candidates."""
    tw=weights(train_target) if train_weights is None else train_weights
    vw=weights(validation_target) if validation_weights is None else validation_weights
    scores=np.round(train_bank @ (tw*(1-2*train_target.astype(float))) + (tw*train_target).sum(axis=0),12)
    nodes=np.array([size(f) for f in programs]); ids=np.arange(len(programs))
    selected=[]; diagnostics=[]
    for j in range(train_target.shape[1]):
        candidates=np.lexsort((ids,nodes,scores[:,j]))[:shortlist]
        val_scores=np.round(validation_bank[candidates] @ (vw[:,j]*(1-2*validation_target[:,j].astype(float)))
                            +(vw[:,j]*validation_target[:,j]).sum(),12)
        best=min(range(len(candidates)),key=lambda k:(val_scores[k],nodes[candidates[k]],scores[candidates[k],j],candidates[k]))
        index=int(candidates[best]); selected.append(index)
        diagnostics.append(dict(index=index,train_error=float(scores[index,j]),validation_error=float(val_scores[best]),nodes=int(nodes[index])))
    return selected,diagnostics


def predictions(programs,x,lengths):
    return np.column_stack([vector_truth(f,x,lengths)[0] for f in programs])
