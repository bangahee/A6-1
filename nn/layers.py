"""
nn/layers.py
============
Layers built on top of Tensor operations. Because each layer only uses Tensor
ops, its backward pass comes for free from the autograd engine — we never write
layer-level gradient code by hand.
"""

import numpy as np

from core.tensor import Tensor
from .init import get_initializer
from .module import Module


class Linear(Module):
    """y = x @ W + b      x: (batch, n_in)   W: (n_in, n_out)   b: (n_out,)

    Note the bias is broadcast across the batch in the forward pass; the engine's
    _unbroadcast sums its gradient over the batch axis in the backward pass.
    """

    def __init__(self, n_in, n_out, init="he", bias=True, rng=None):
        super().__init__()
        self.n_in, self.n_out, self.init = n_in, n_out, init
        W = get_initializer(init)(n_in, n_out, rng=rng)
        self.W = Tensor(W, requires_grad=True)
        self.b = Tensor(np.zeros(n_out), requires_grad=True) if bias else None

    def forward(self, x):
        out = x @ self.W
        return out + self.b if self.b is not None else out

    def __repr__(self):
        return f"Linear({self.n_in}, {self.n_out}, init='{self.init}')"


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Softmax(Module):
    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return x.softmax(axis=self.axis)


# ------------------------------------------------- bonus activations
class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class LeakyReLU(Module):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x.leaky_relu(self.alpha)


class ELU(Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x.elu(self.alpha)


# ------------------------------------------------- bonus regularization
class Dropout(Module):
    """Inverted dropout.

    Training: zero each unit with probability p and scale the survivors by
              1/(1-p), so the EXPECTED activation is unchanged.
    Eval:     identity — no rescaling needed at test time (that's the point
              of the "inverted" variant).
    """

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        assert 0.0 <= p < 1.0
        self.p = p
        self.rng = rng or np.random.default_rng()

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = (self.rng.random(x.shape) < keep) / keep
        return x * Tensor(mask)  # mask is a constant: no gradient flows into it
