"""
optim/adam.py
=============
Adam (Kingma & Ba, 2015) = 모멘텀(Momentum) + RMSProp + 편향 보정.

Adam은 두 가지 옵티마이저의 아이디어를 하나로 결합한 것입니다.

1) 모멘텀 (1차 모멘트 m): 기울기의 지수 이동 평균.
       m <- β1 m + (1-β1) g
   이전 이동 방향을 기억해 관성을 주므로, 진동을 줄이고 일관된 방향으로 빠르게 나아갑니다.
   (SGD 모멘텀의 v <- μv + g 와 같은 역할)

2) RMSProp (2차 모멘트 v): 기울기 제곱의 지수 이동 평균.
       v <- β2 v + (1-β2) g²
   RMSProp은 w <- w - lr * g / (sqrt(v) + ε) 로 업데이트합니다. 기울기가 계속 큰
   파라미터는 sqrt(v)로 나눠 보폭을 줄이고, 작은 파라미터는 보폭을 키워
   파라미터마다 학습률을 자동으로 조절합니다 (적응적 학습률).

Adam은 RMSProp 업데이트 식의 분자 g를 모멘텀 m으로 바꾼 것입니다.
즉 "방향은 모멘텀이, 보폭은 RMSProp이" 정합니다.

3) 편향 보정: m, v가 0에서 시작하므로 초반 스텝에서는 실제보다 작게 치우칩니다.
       m̂ = m / (1-β1^t),  v̂ = v / (1-β2^t)

최종 업데이트:
       w <- w - lr * m̂ / (sqrt(v̂) + ε)

    · β1 = 0 이면 모멘텀이 꺼져 (편향 보정된) RMSProp과 같아집니다.
    · 기본값 β1 = 0.9 (모멘텀), β2 = 0.999 (RMSProp 이동 평균), ε = 1e-8.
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
        # 모멘텀: 기울기의 이동 평균 (방향)
        state["m"] = self.b1 * state["m"] + (1 - self.b1) * grad
        # RMSProp: 기울기 제곱의 이동 평균 (보폭 조절)
        state["v"] = self.b2 * state["v"] + (1 - self.b2) * grad ** 2
        # 편향 보정
        m_hat = state["m"] / (1 - self.b1 ** t)
        v_hat = state["v"] / (1 - self.b2 ** t)
        # 방향은 모멘텀(m̂), 보폭은 RMSProp(sqrt(v̂))
        p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
