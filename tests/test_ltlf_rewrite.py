from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from persistent_symbolic.ltlf import TRUE,FALSE,atom,make,evaluate,evaluate_all
from persistent_symbolic.ltlf_rewrite import normalize,equivalent,deduplicate


class RewriteTests(unittest.TestCase):
    def test_strong_weak_endpoint_and_late_counterexample(self):
        p=atom('p')
        self.assertEqual(normalize(make('not',make('X',p))),make('Xw',make('not',p)))
        proof=equivalent(make('not',make('X',p)),make('X',make('not',p)))
        self.assertEqual(proof['status'],'different')
        self.assertEqual(len(proof['counterexample']),1)
        proof=equivalent(make('X',make('X',TRUE)),FALSE)
        self.assertEqual(proof['status'],'different')
        self.assertEqual(len(proof['counterexample']),3)

    def test_temporal_equivalence_beyond_syntactic_normalization(self):
        p,q=atom('p'),atom('q')
        pairs=[(make('F',make('or',p,q)),make('or',make('F',p),make('F',q))),
               (make('G',make('and',p,q)),make('and',make('G',p),make('G',q))),
               (make('U',p,q),make('or',q,make('and',p,make('X',make('U',p,q)))))]
        for a,b in pairs:
            self.assertNotEqual(normalize(a),normalize(b))
            result=equivalent(a,b)
            self.assertEqual(result['status'],'equivalent')
            self.assertEqual(result['method'],'complete_backward_state_closure')

    def test_resource_exhaustion_is_unknown(self):
        p,q=atom('p'),atom('q')
        a=make('F',make('or',p,q));b=make('or',make('F',p),make('F',q))
        self.assertEqual(equivalent(a,b,max_transitions=1)['status'],'unknown')
        self.assertEqual(equivalent(a,b,max_states=1)['status'],'unknown')
        self.assertEqual(equivalent(p,q,max_atoms=0)['status'],'unknown')

    def test_semantic_subgraphs_are_shared(self):
        p,q=atom('p'),atom('q')
        a=make('F',make('or',p,q));b=make('or',make('F',p),make('F',q))
        outputs,ledger=deduplicate([a,b,make('and',a,b)])
        self.assertEqual(outputs[0],outputs[1]);self.assertEqual(outputs[1],outputs[2])
        self.assertTrue(any(r.get('method')=='complete_backward_state_closure' for r in ledger))

    def test_rewrites_preserve_all_positions_on_exhaustive_short_traces(self):
        rng=random.Random(581)
        pool=[atom('p'),atom('q'),TRUE,FALSE,make('last')]
        unary=['not','X','Xw','F','G'];binary=['and','or','implies','iff','U','R','W']
        for _ in range(180):
            if rng.randrange(2):pool.append(make(rng.choice(unary),rng.choice(pool)))
            else:pool.append(make(rng.choice(binary),rng.choice(pool),rng.choice(pool)))
        states=[dict(zip(('p','q'),v)) for v in product((False,True),repeat=2)]
        for f in pool:
            normal=normalize(f)
            self.assertEqual(normalize(normal),normal)
            for n in (1,2,3):
                for trace in product(states,repeat=n):
                    self.assertEqual(evaluate_all(f,trace),evaluate_all(normal,trace),f)

    def test_false_temporal_equivalence_returns_valid_witness(self):
        p,q=atom('p'),atom('q')
        a=make('and',make('F',p),make('F',q));b=make('F',make('and',p,q))
        result=equivalent(a,b)
        self.assertEqual(result['status'],'different')
        self.assertNotEqual(evaluate(a,result['counterexample']),evaluate(b,result['counterexample']))


if __name__=='__main__':unittest.main()
