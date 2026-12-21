import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from s3x_all_matrix import core
from decoder_slim_nine.decoder import decode


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(126)

    def test_neighbors_exclude_future_and_overlap(self):
        idx, ok = core.build_causal_neighbors(
            ['x', 'x', 'y', 'x'], [0., 1., 1., 2.], [2., 4., 1.5, 3.])
        self.assertEqual(idx[3][ok[3] > 0].tolist(), [0])
        self.assertEqual(ok[:3].sum(), 0)

    def test_text_mask_applies_to_history(self):
        model = core.CleanCtxHead([4, 3, 2], 6).eval()
        # Exercise the context branch even before training.
        with torch.no_grad():
            model.gate.fill_(0.4)
        x = [torch.randn(4, d) for d in (4, 3, 2)]
        past = [torch.randn(4, 2, d) for d in (4, 3, 2)]
        valid = torch.ones(4, 2)
        for cond in ('AV', 'A', 'V'):
            mask = core.MODE_MASKS[cond].float().expand(4, -1)
            original = model(x, mask, past, valid)
            changed = model([x[0]*100, *x[1:]], mask, [past[0]*100, *past[1:]], valid)
            torch.testing.assert_close(original, changed, atol=0, rtol=0)
            _, local = model.encode(x, mask)
            torch.testing.assert_close(local, model(x, mask, past, valid*0))

    def test_retrieval_and_loss(self):
        n, classes, dim = 36, 6, 4
        groups = np.arange(n)//3
        def batch(size):
            x = torch.randn(size, 3, classes, dim)
            return dict(features=x, zero=torch.zeros_like(x),
                        labels=torch.randint(2, (size, classes)).float())
        tr, val, te = batch(n), batch(12), batch(12)
        bank = core.build_m1_bank_and_donors(tr, val, te, 'cpu', train_gids=groups)
        ix, weights = bank['tr_lookup']
        self.assertFalse((groups[ix[1:].numpy()] == groups[None, :, None]).any())
        torch.testing.assert_close(weights[1:].sum(-1), torch.ones(7, n))
        head = nn.Module()
        head.dense = nn.Linear(dim, 1)
        net = core.TailorS3X(SimpleNamespace(cross_classifier=head), dim, classes)
        net.align_cross_base_from_train(tr['features'])
        mask = core.MODE_MASKS['AV'].expand(n, -1)
        x = tr['features']
        loss = core.compute_s3x_loss(net, None, None, x*mask[...,None,None], x,
                                    mask, tr['labels'], torch.arange(n), bank)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(net.cross_base[0].weight.grad.abs().sum().item(), 0)

    def test_cardinality_and_pairs(self):
        rng = np.random.default_rng(126)
        p = rng.random((3, 6, 30, 7))
        p[:, :, 0] = 0.
        p[:, :, 1] = 1.
        cuts = np.full((3, 6), .4)
        prior = np.linspace(-3, .2, 7)
        a = p > .4
        b = decode(p, cuts=cuts, prior=prior, alpha=.3)
        np.testing.assert_array_equal(a.sum(-1), b.sum(-1))
        self.assertTrue(np.any(a != b))
        y = rng.integers(2, size=(30, 7))
        old, new = (core.calc_metrics(x, y) for x in (a, b))
        self.assertAlmostEqual(new['TruePairs'] - old['TruePairs'],
                               old['FalsePairs'] - new['FalsePairs'])


if __name__ == '__main__':
    unittest.main()
