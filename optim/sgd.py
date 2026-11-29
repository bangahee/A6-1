"""
optim/sgd.py
============
확률적 경사 하강법 (Stochastic Gradient Descent), 모멘텀 선택 가능.

    기본:     w <- w - lr * g
    모멘텀:   v <- μ v + g ;  w <- w - lr * v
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
