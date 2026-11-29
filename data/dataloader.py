"""
data/dataloader.py
==================
직접 구현한 최소한의 미니배치 로더 (torch.utils.data 사용 불가).
"""

import numpy as np


class DataLoader:
    """(X_batch, y_batch) NumPy 배열 쌍을 순회합니다.

    shuffle=True이면 매 에폭(로더에 대한 각 `for` 루프)마다 다시 섞습니다.
    """

    def __init__(self, X, y, batch_size=64, shuffle=True, drop_last=False, rng=None):
        assert len(X) == len(y), "X와 y의 길이가 같아야 합니다"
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
