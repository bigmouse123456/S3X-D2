"""Inference on fused probabilities [seed, condition, utterance, class].

Usage with a single seed/condition: keep both leading axes when slicing
probabilities and the corresponding thresholds. 'prior' is the training
log-odds vector. No ground-truth inputs or cross-sample operations.
"""
import numpy as np

def decode(p, *, table=None, cuts=None, prior=None, alpha=None):
    if table is not None:  # merged D3 / D5
        return p > np.asarray(table)[:, :, None, :]
    # Original D2 as one count-constrained decision. Stable ties by label index.
    count = (p > np.asarray(cuts)[:, :, None, None]).sum(-1, keepdims=True)
    x = np.asarray(p, dtype=np.float64).clip(1e-7, 1-1e-7)
    cost = float(alpha)*np.asarray(prior) - np.log(x/(1-x))
    order = cost.argsort(axis=-1, kind='stable')
    return order.argsort(axis=-1) < count
