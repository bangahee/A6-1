"""
nn/losses.py
============
Tensor 연산만으로 작성한 손실 함수입니다. 따라서 자동 미분이 그대로 적용됩니다.
"""

import numpy as np

from core.tensor import Tensor


def mse_loss(pred, target):
    """평균 제곱 오차 (Mean Squared Error)."""
    target = target if isinstance(target, Tensor) else Tensor(target)
    return ((pred - target) ** 2).mean()


def binary_cross_entropy(prob, target, eps=1e-12):
    """확률(Sigmoid 레이어의 출력)에 대한 이진 교차 엔트로피.

    L = -mean( y*log(p) + (1-y)*log(1-p) )
    모든 p가 0.5이면 (예: 가중치가 모두 0) 이 값은 ln 2 = 0.6931 입니다.
    """
    target = target if isinstance(target, Tensor) else Tensor(target)
    p = prob.clip(eps, 1.0 - eps)
    return -(target * p.log() + (1.0 - target) * (1.0 - p).log()).mean()


def cross_entropy(logits, labels):
    """Softmax + 음의 로그 우도. log_softmax로 안정적으로 계산합니다.

    logits : Tensor (batch, n_classes)   원시 점수 (softmax를 적용하지 않은 값)
    labels : int 배열 (batch,)            클래스 인덱스
    logits에 대한 결합 기울기는 (softmax - one_hot) / batch 가 됩니다.
    """
    labels = np.asarray(labels, dtype=np.int64)
    n, c = logits.shape
    one_hot = np.zeros((n, c))
    one_hot[np.arange(n), labels] = 1.0
    log_probs = logits.log_softmax(axis=-1)
    return -(log_probs * Tensor(one_hot)).sum() / float(n)
