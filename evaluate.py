"""Fit on validation probabilities and evaluate a held-out split using D2."""
import argparse
import json
from pathlib import Path
import numpy as np
from s3x_all_matrix import core
from decoder_slim_nine.decoder import decode


def probabilities(blob, labels):
    p, vote, ctx = (blob[key] for key in ('core', 'knn', 'context'))
    if p.ndim != 4 or p.shape[1] != 6 or ctx.shape != p.shape or vote.shape != p.shape[1:]:
        raise ValueError('Expected core/context [S,6,N,L], knn [6,N,L]')
    if labels.shape != p.shape[2:] or not np.isin(labels, [0, 1]).all():
        raise ValueError('Expected binary labels [N,L]')
    for a in (p, vote, ctx):
        if not np.isfinite(a).all() or np.min(a) < 0 or np.max(a) > 1:
            raise ValueError('Probabilities must be finite and in [0,1]')
    return p, vote, ctx


def run(train, valid, test, out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(train, allow_pickle=False) as z:
        yt = z['y']
    if yt.ndim != 2 or not np.isin(yt, [0, 1]).all():
        raise ValueError('Expected a binary training label matrix')
    with np.load(valid, allow_pickle=False) as z:
        yv = z['y']
        pv = probabilities(z, yv)
        if yv.shape[1] != yt.shape[1]:
            raise ValueError('Inconsistent label dimensions')
        cfg = core.fit_q0_config(*pv, yv.astype(int), yt.astype(int))
    config = out / 'config.json'
    core.write_json(config, cfg)
    manifest = {key: core.sha256(p) for key, p in {
        'train': train, 'validation': valid, 'config': config,
        'script': __file__, 'core': core.__file__,
        'decoder': Path(__file__).parent / 'decoder_slim_nine/decoder.py'
    }.items()}
    core.write_json(out / 'LOCK.json', manifest)
    with np.load(test, allow_pickle=False) as z:
        y, g = z['y'].astype(int), z['g']
        pt = probabilities(z, z['y'])
    if len(g) != len(y) or g.ndim != 1 or pt[0].shape[0::3] != pv[0].shape[0::3]:
        raise ValueError('Check test groups, number of seeds and label count')
    dec = core.apply_q0_config(*pt, cfg)
    compact = decode(dec['fused_p'], cuts=cfg['cuts'], prior=cfg['prior'], alpha=cfg['alpha'])
    np.testing.assert_array_equal(compact, dec['Q0C'])
    np.testing.assert_array_equal(compact.sum(-1), dec['Q0B'].sum(-1))
    result = {name: core.calc_metrics(dec[key], y)
              for name, key in [('D1', 'Q0B'), ('D2', 'Q0C')]}
    result['D2_minus_D1'] = core.group_bootstrap_ci(compact, dec['Q0B'], y, g)
    core.write_json(out / 'metrics.json', result)
    return result


def demo():
    import tempfile
    rng = np.random.default_rng(126)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for split, n in [('train', 120), ('valid', 60), ('test', 72)]:
            y = (rng.random((n, 6)) < np.linspace(.55, .12, 6)).astype(int)
            shape = (3, 6, n, 6)
            def fake(dims):
                return np.clip(.55 * rng.beta(1.2, 2.8, dims) + .23 * y, 0, 1).astype('f')
            np.savez(root / (split + '.npz'), y=y, g=np.arange(n)//3,
                     core=fake(shape), context=fake(shape), knn=fake(shape[1:]))
        print('Synthetic example only. Scores are not benchmark results.')
        return run(*(root / (s + '.npz') for s in ('train', 'valid', 'test')), root / 'out')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true')
    for key in ('train','valid','test','out'):
        parser.add_argument('--'+key, type=Path)
    args = parser.parse_args()
    if not args.demo and not all([args.train, args.valid, args.test, args.out]):
        parser.error('Use --demo or supply --train, --valid, --test and --out')
    result = demo() if args.demo else run(args.train, args.valid, args.test, args.out)
    print(json.dumps(result, indent=2))
