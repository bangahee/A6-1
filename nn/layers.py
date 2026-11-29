"""
nn/layers.py
============
Tensor 연산 위에 구성한 레이어들입니다. 각 레이어는 Tensor 연산만 사용하므로
역전파는 자동 미분 엔진이 알아서 처리합니다. 레이어 단위의 기울기 코드를
직접 작성할 필요가 전혀 없습니다.
"""

import numpy as np

from core.tensor import Tensor
from .init import get_initializer
from .module import Module


class Linear(Module):
    """y = x @ W + b      x: (batch, n_in)   W: (n_in, n_out)   b: (n_out,)

    순전파에서 편향은 배치 방향으로 브로드캐스트됩니다. 역전파에서는 엔진의
    _unbroadcast가 편향의 기울기를 배치 축 방향으로 합산합니다.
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


# ------------------------------------------------- 보너스: 추가 활성화 함수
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


# ------------------------------------------------- 보너스: 정규화
class Dropout(Module):
    """Inverted Dropout.

    학습 시: 각 유닛을 확률 p로 0으로 만들고, 살아남은 유닛을 1/(1-p)배로 키워
             활성값의 "기댓값"이 변하지 않게 합니다.
    평가 시: 항등 함수 — 테스트 시에는 별도의 스케일 조정이 필요 없습니다
             (이것이 "inverted" 방식의 핵심입니다).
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
        return x * Tensor(mask)  # mask는 상수: 기울기가 흘러가지 않음
