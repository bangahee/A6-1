"""
optim/optimizer.py
==================
옵티마이저 기본 클래스. 하위 클래스는 `_update(param, grad, state)`를 구현합니다.

L2 정규화 (보너스): weight_decay = λ 이면 다음을 최소화합니다.
    L_total = L + (λ/2) * ||W||²   ->   grad_total = grad + λ * W
따라서 업데이트 전에 기울기에 λ * W를 더하기만 하면 됩니다. 편향은 보통
제외하므로, 여기서는 ndim >= 2인 파라미터(가중치 행렬)에만 감쇠를 적용합니다.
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
