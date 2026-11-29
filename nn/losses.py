"""
nn/losses.py
============
Loss functions written purely with Tensor ops, so autograd differentiates them.
"""

import numpy as np

from core.tensor import Tensor


def mse_loss(pred, target):
    """Mean squared error."""
    target = target if isinstance(target, Tensor) else Tensor(target)
    return ((pred - target) ** 2).mean()


def binary_cross_entropy(prob, target, eps=1e-12):
    """BCE on probabilities (output of a Sigmoid layer).

    L = -mean( y*log(p) + (1-y)*log(1-p) )
    With p = 0.5 everywhere (e.g. all-zero weights) this equals ln 2 = 0.6931.
    """
    target = target if isinstance(target, Tensor) else Tensor(target)
    p = prob.clip(eps, 1.0 - eps)
    return -(target * p.log() + (1.0 - target) * (1.0 - p).log()).mean()


def cross_entropy(logits, labels):
    """Softmax + negative log-likelihood, computed stably via log_softmax.

    logits : Tensor (batch, n_classes)   raw scores (NO softmax applied)
    labels : int array (batch,)          class indices
    The combined gradient w.r.t. logits works out to (softmax - one_hot) / batch.
    """
    labels = np.asarray(labels, dtype=np.int64)
    n, c = logits.shape
    one_hot = np.zeros((n, c))
    one_hot[np.arange(n), labels] = 1.0
    log_probs = logits.log_softmax(axis=-1)
    return -(log_probs * Tensor(one_hot)).sum() / float(n)
