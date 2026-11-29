"""
nn/init.py
==========
Weight initialization strategies. The choice matters a lot:

* zeros   : every neuron in a layer starts identical, gets identical gradients
            and therefore STAYS identical ("symmetry problem"). With ReLU the
            gradient is even exactly zero, so nothing ever learns.
* random  : N(0, 1). Breaks symmetry, but the variance ignores layer width:
            with many inputs, activations grow layer after layer (exploding) or
            saturate sigmoid/tanh (vanishing gradients).
* he      : N(0, sqrt(2 / n_in)). Keeps the activation variance roughly constant
            through ReLU layers (ReLU zeroes half the inputs, hence the factor 2).
* xavier  : N(0, sqrt(2 / (n_in + n_out))). Balances forward and backward
            variance for symmetric activations like sigmoid/tanh.

Every function returns a NumPy array of shape (n_in, n_out).
"""

import numpy as np


def zeros(n_in, n_out, rng=None):
    return np.zeros((n_in, n_out))


def random_normal(n_in, n_out, rng=None):
    rng = rng or np.random.default_rng()
    return rng.standard_normal((n_in, n_out))


def he_normal(n_in, n_out, rng=None):
    rng = rng or np.random.default_rng()
    std = np.sqrt(2.0 / n_in)
    return rng.normal(0.0, std, size=(n_in, n_out))


def xavier_normal(n_in, n_out, rng=None):
    rng = rng or np.random.default_rng()
    std = np.sqrt(2.0 / (n_in + n_out))
    return rng.normal(0.0, std, size=(n_in, n_out))


INITIALIZERS = {
    "zero": zeros,
    "zeros": zeros,
    "random": random_normal,
    "he": he_normal,
    "xavier": xavier_normal,
}


def get_initializer(name):
    try:
        return INITIALIZERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown init '{name}', choose from {sorted(set(INITIALIZERS))}")
