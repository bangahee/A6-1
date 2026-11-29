"""
optim/optimizer.py
==================
Base optimizer. Subclasses implement `_update(param, grad, state)`.

L2 regularization (bonus): with weight_decay = λ we minimise
    L_total = L + (λ/2) * ||W||²   ->   grad_total = grad + λ * W
so we just add λ * W to the gradient before the update. Biases are usually
excluded; here we decay only parameters with ndim >= 2 (weight matrices).
"""

import numpy as np


class Optimizer:
    def __init__(self, params, lr, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self.state = [dict() for _ in self.params]

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        for p, state in zip(self.params, self.state):
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay and p.data.ndim >= 2:
                grad = grad + self.weight_decay * p.data
            self._update(p, grad, state)

    def _update(self, p, grad, state):
        raise NotImplementedError
