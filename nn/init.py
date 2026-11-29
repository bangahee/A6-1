"""
nn/init.py
==========
가중치 초기화 전략. 어떤 방식을 선택하느냐가 매우 중요합니다.

* zeros   : 한 층의 모든 뉴런이 동일하게 시작하고, 동일한 기울기를 받아,
            계속 동일하게 남습니다 ("대칭성 문제"). ReLU에서는 기울기가 정확히
            0이 되어 아무것도 학습되지 않습니다.
* random  : N(0, 1). 대칭성은 깨지만 분산이 층의 너비를 고려하지 않습니다.
            입력이 많으면 활성값이 층마다 커지거나(폭주) sigmoid/tanh가
            포화됩니다(기울기 소실).
* he      : N(0, sqrt(2 / n_in)). ReLU 층을 지나도 활성값의 분산이 거의 일정하게
            유지됩니다 (ReLU가 입력의 절반을 0으로 만들기 때문에 2를 곱함).
* xavier  : N(0, sqrt(2 / (n_in + n_out))). sigmoid/tanh 같은 대칭적인 활성화
            함수에서 순전파와 역전파의 분산 균형을 맞춥니다.

모든 함수는 (n_in, n_out) 모양의 NumPy 배열을 반환합니다.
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
        raise ValueError(f"알 수 없는 초기화 방식 '{name}'. 선택 가능: {sorted(set(INITIALIZERS))}")
