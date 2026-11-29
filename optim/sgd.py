"""
optim/sgd.py
============
Stochastic Gradient Descent, optionally with momentum.

    plain:     w <- w - lr * g
    momentum:  v <- μ v + g ;  w <- w - lr * v
"""

import numpy as np

from .optimizer import Optimizer


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum

    def _update(self, p, grad, state):
        if self.momentum:
            v = state.get("v")
            v = grad.copy() if v is None else self.momentum * v + grad
            state["v"] = v
            grad = v
        p.data -= self.lr * grad
