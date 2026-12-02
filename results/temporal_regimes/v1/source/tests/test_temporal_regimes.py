import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from temporal_regimes import vector_truth, catalog, bank, fit, xor, FALSE, atom, make
from ltlf_teacher import ATOMS
from test_ltlf import core_formulas, traces, oracle
from run_temporal_regimes import GatedReadout


class TemporalTests(unittest.TestCase):
    def test_gate_freezes_removed_columns_and_zero_means_false(self):
        head=GatedReadout()
        head.alive[:32]=0
        z=torch.randn(7,64)
        head(z).sum().backward()
        self.assertTrue(torch.equal(head.linear.weight.grad[:,:32],torch.zeros(8,32)))
        with torch.no_grad():
            head.alive[:]=0
            head.linear.bias[:]=999.
        self.assertTrue(torch.equal(head(z),torch.zeros(7,8)))

    def test_vector_semantics_exhaustive_and_padding(self):
        samples=list(traces(3)); x=np.ones((len(samples),5,5),dtype=bool)
        lengths=np.array([len(t) for t in samples])
        for i,t in enumerate(samples):
            for j,s in enumerate(t): x[i,j]=[s.get(a,False) for a in ATOMS]
        p,q=atom('p'),atom('q')
        derived=[make(op,p) for op in ('F','G','Xw')]+[make(op,p,q) for op in ('R','W','implies','iff')]+[make('last')]
        for f in core_formulas(5)+derived:
            result=vector_truth(f,x,lengths)
            for i,t in enumerate(samples):
                self.assertEqual(result[:len(t),i].tolist(),[oracle(f,t,j) for j in range(len(t))])
                self.assertFalse(result[len(t):,i].any())

    def test_catalog_has_nuisance_atoms_and_fit_uses_supplied_targets(self):
        programs=[FALSE,atom('p'),atom('d')]
        x=np.array([[[0,0,0,1,0]],[[1,0,0,0,0]],[[1,0,0,1,0]],[[0,0,0,0,0]]],dtype=bool)
        lengths=np.ones(4,dtype=int)
        b=bank(programs,x,lengths)
        selected,_=fit(programs,b,b,x[:,0,3:4],x[:,0,3:4])
        self.assertEqual(programs[selected[0]],atom('d'))
        c=catalog(); self.assertIn(atom('e'),c)
        self.assertIn(make('F',make('and',atom('p'),make('X',make('F',atom('q'))))),c)

    def test_persistent_xor_and_zero_neural_handoff(self):
        x=np.array([[[p,q,0,0,0]] for p,q in [(0,0),(0,1),(1,0),(1,1)]],dtype=bool)
        lengths=np.ones(4,dtype=int)
        accumulated=xor(atom('p'),atom('q'))
        np.testing.assert_array_equal(vector_truth(accumulated,x,lengths)[0],x[:,0,0]^x[:,0,1])
        self.assertEqual(xor(accumulated,FALSE),accumulated)
        # Removing a neural branch changes the target to y XOR the retained logic.
        y=x[:,0,1]; residual=y^vector_truth(accumulated,x,lengths)[0]
        np.testing.assert_array_equal(residual,x[:,0,0])
        np.testing.assert_array_equal(vector_truth(xor(accumulated,atom('p')),x,lengths)[0],y)


if __name__=='__main__':unittest.main()
