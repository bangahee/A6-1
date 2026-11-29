"""
data/dataloader.py
==================
A minimal hand-written mini-batch loader (no torch.utils.data allowed).
"""

import numpy as np


class DataLoader:
    """Iterates over (X_batch, y_batch) pairs of NumPy arrays.

    Each epoch (each `for` loop over the loader) reshuffles if shuffle=True.
    """

    def __init__(self, X, y, batch_size=64, shuffle=True, drop_last=False, rng=None):
        assert len(X) == len(y), "X and y must have the same length"
        self.X, self.y = X, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = rng or np.random.default_rng()

    def __len__(self):
        n = len(self.X)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        idx = np.arange(len(self.X))
        if self.shuffle:
            self.rng.shuffle(idx)
        for start in range(0, len(idx), self.batch_size):
            batch = idx[start:start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                break
            yield self.X[batch], self.y[batch]
