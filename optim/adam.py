"""
optim/adam.py
=============
Adam (Kingma & Ba, 2015): momentum on the gradient (1st moment m) plus a
per-parameter adaptive step size from the squared gradient (2nd moment v).

    m <- β1 m + (1-β1) g
    v <- β2 v + (1-β2) g²
    m̂ = m / (1-β1^t),  v̂ = v / (1-β2^t)        (bias correction: m, v start at 0)
    w <- w - lr * m̂ / (sqrt(v̂) + ε)
"""

import numpy as np

from .optimizer import Optimizer


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.b1, self.b2 = betas
        self.eps = eps

    def _update(self, p, grad, state):
        if not state:
            state["t"] = 0
            state["m"] = np.zeros_like(p.data)
            state["v"] = np.zeros_like(p.data)
        state["t"] += 1
        t = state["t"]
        state["m"] = self.b1 * state["m"] + (1 - self.b1) * grad
        state["v"] = self.b2 * state["v"] + (1 - self.b2) * grad ** 2
        m_hat = state["m"] / (1 - self.b1 ** t)
        v_hat = state["v"] / (1 - self.b2 ** t)
        p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
