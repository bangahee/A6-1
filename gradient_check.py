"""
gradient_check.py
=================
역전파 구현이 올바른지 증명하기 위해, loss.backward()가 계산한 해석적 기울기
(Analytic Gradient)를 중앙 차분으로 계산한 수치 기울기(Numerical Gradient)와
비교합니다.

    dL/dx_i  ≈  [ L(x + ε e_i) - L(x - ε e_i) ] / (2ε),     ε = 1e-5

일치 여부는 상대 오차로 측정합니다.

    rel = ||g_analytic - g_numeric|| / max(||g_analytic|| + ||g_numeric||, tiny)

모든 검사는 rel < 1e-7 을 만족해야 합니다.

왜 상대 오차인가? 절대 오차 1e-6은 기울기가 ~1일 때는 아주 작지만, 기울기가
~1e-6일 때는 매우 큽니다. 크기로 나누면 기울기 크기와 무관하게 비교할 수 있습니다.

왜 중앙 차분인가? 한쪽 차분 [L(x+ε) - L(x)] / ε 의 오차는 O(ε)이지만, 중앙 차분의
오차는 O(ε²) ≈ 1e-10 으로 1e-7보다 충분히 작습니다.

왜 학습에는 쓰지 않는가? 수치 기울기는 파라미터 "원소 하나"마다 L(x+ε)와 L(x-ε)를
구하기 위해 순전파를 2번 실행해야 합니다. 파라미터가 P개이면 기울기 한 번에 순전파
2P번이 필요합니다. 반면 역전파는 순전파 1번 + 역전파 1번(순전파와 비슷한 비용)으로
P개의 기울기를 한꺼번에 구합니다. 예를 들어 train_mnist.py의 784-128-10 모델은
P = 101,770개이므로, 수치 미분으로는 미니배치 한 스텝에 순전파 약 20만 번이 필요합니다.
게다가 결과도 근사값(오차 O(ε²) + 부동소수점 반올림 오차)입니다. 그래서 수치 미분은
작은 텐서에서 역전파 코드가 맞는지 "검증"할 때만 사용하고, 학습에는 역전파를 사용합니다.

실무적인 세부 사항:
  * 모든 계산은 float64로 수행합니다 (float32로는 1e-7 상대 오차를 구분할 수 없음).
  * ReLU 계열 함수의 입력은 0에서 멀리 떨어뜨립니다. 꺾이는 지점에서는 함수가
    미분 불가능하여 수치 추정값이 의미가 없기 때문입니다.
  * 출력이 벡터인 레이어는 고정된 난수 R을 이용해 L = sum(out * R)로 만듭니다.
    그러면 모든 출력 원소가 손실에 서로 다르게 기여합니다.

사용법:
    python gradient_check.py              (기본 시드 42, 로그는 reports/gradient_check_log.txt 에 저장)
    python gradient_check.py --seed 7     (다른 무작위 입력으로 검증)
"""

import argparse
import os
import sys
import unicodedata

import numpy as np

from core import Tensor, no_grad
from nn import (Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout,
                Sequential, mse_loss, binary_cross_entropy, cross_entropy)

EPS = 1e-5
THRESHOLD = 1e-7
rng = np.random.default_rng(42)  # main()에서 --seed 인자로 다시 설정
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(msg)


def pad(text, width):
    """한글처럼 폭이 2칸인 문자를 고려하여 터미널 표시 폭 기준으로 공백을 채웁니다."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(width - w, 0)


def numerical_gradient(f, t, eps=EPS):
    """텐서 t에 대한 스칼라 함수 f()의 중앙 차분 기울기."""
    grad = np.zeros_like(t.data)
    it = np.nditer(t.data, flags=["multi_index"])
    with no_grad():
        while not it.finished:
            i = it.multi_index
            orig = t.data[i]
            t.data[i] = orig + eps
            f_plus = f()
            t.data[i] = orig - eps
            f_minus = f()
            t.data[i] = orig  # 원래 값으로 복원!
            grad[i] = (f_plus - f_minus) / (2 * eps)
            it.iternext()
    return grad


def relative_error(a, n):
    return np.linalg.norm(a - n) / max(np.linalg.norm(a) + np.linalg.norm(n), 1e-12)


def away_from_zero(shape, margin=0.1):
    """|x| >= margin 인 난수 (미분 불가능한 꺾이는 지점을 피함)."""
    x = rng.standard_normal(shape)
    return np.sign(x) * (np.abs(x) + margin)


RESULTS = []


def check(name, loss_fn, tensors):
    """backward를 한 번 실행한 뒤, 각 텐서의 기울기를 수치 추정값과 비교합니다.

    loss_fn : 스칼라 Tensor를 반환하는 함수 (호출할 때마다 그래프를 새로 생성)
    tensors : dict  이름 -> Tensor (requires_grad=True)
    """
    for t in tensors.values():
        t.zero_grad()
    loss_fn().backward()

    worst, worst_pair = 0.0, (0.0, 0.0)
    details = []
    for label, t in tensors.items():
        analytic = t.grad.copy()
        numeric = numerical_gradient(lambda: loss_fn().item(), t)
        err = relative_error(analytic, numeric)
        details.append((label, err))
        if err >= worst:
            worst = err
            k = np.unravel_index(np.argmax(np.abs(analytic)), analytic.shape)
            worst_pair = (analytic[k], numeric[k])

    ok = worst < THRESHOLD
    RESULTS.append((name, ok, worst))
    tag = "[통과]" if ok else "[실패]"
    log(f"{tag} {pad(name, 30)} 해석적: {worst_pair[0]: .6f}, "
        f"수치적: {worst_pair[1]: .6f}, 오차: {worst:.2e}")
    for label, err in details:
        log(f"         └─ d/d{label:<10} 상대 오차 = {err:.2e}")


def weighted_sum_loss(out_fn, R):
    """L = sum(out * R): 벡터 출력을, 모든 원소에 서로 다른 가중치로 의존하는
    스칼라로 바꿉니다."""
    return lambda: (out_fn() * Tensor(R)).sum()


# ---------------------------------------------------------------- 1. 기본 연산
def check_ops():
    log("== 1. 기본 연산 (브로드캐스팅 포함) ==")
    A = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    B = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    b = Tensor(rng.standard_normal((3,)), requires_grad=True)      # 행 방향 브로드캐스트
    c = Tensor(rng.standard_normal((4, 1)), requires_grad=True)    # 열 방향 브로드캐스트
    P = Tensor(rng.uniform(0.5, 2.0, (4, 3)), requires_grad=True)  # 양수 (나눗셈/로그용)
    M = Tensor(rng.standard_normal((3, 5)), requires_grad=True)
    R = rng.standard_normal((4, 3))
    R5 = rng.standard_normal((4, 5))

    check("연산 Add (브로드캐스팅)", weighted_sum_loss(lambda: A + b + c, R), {"A": A, "b": b, "c": c})
    check("연산 Sub", weighted_sum_loss(lambda: A - B - b, R), {"A": A, "B": B, "b": b})
    check("연산 Mul (브로드캐스팅)", weighted_sum_loss(lambda: A * B * c, R), {"A": A, "B": B, "c": c})
    check("연산 Div", weighted_sum_loss(lambda: A / P + b / P, R), {"A": A, "P": P, "b": b})
    check("연산 MatMul", weighted_sum_loss(lambda: A @ M, R5), {"A": A, "M": M})
    check("연산 Pow/Exp/Log", weighted_sum_loss(lambda: (P ** 3).log() + (A * 0.5).exp(), R), {"A": A, "P": P})
    check("연산 Sum/Mean (축)", lambda: (A.sum(axis=0) * b).sum() + (A * B).mean(axis=1).sum(),
          {"A": A, "B": B, "b": b})
    check("연산 재사용 (x*x + x)", weighted_sum_loss(lambda: A * A + A, R), {"A": A})
    log()


# ---------------------------------------------------------------- 2. 레이어
def check_layers():
    log("== 2. 레이어 ==")
    n, d_in, d_out = 5, 4, 3
    x = Tensor(rng.standard_normal((n, d_in)), requires_grad=True)
    R = rng.standard_normal((n, d_out))

    lin = Linear(d_in, d_out, init="he", rng=rng)
    lin.b.data = rng.standard_normal(d_out)  # 의미 있는 검사를 위해 0이 아닌 편향 사용
    check("레이어 Linear", weighted_sum_loss(lambda: lin(x), R), {"x": x, "W": lin.W, "b": lin.b})

    z = Tensor(away_from_zero((n, d_in)), requires_grad=True)
    Rz = rng.standard_normal((n, d_in))
    for name, layer in [("레이어 ReLU", ReLU()), ("레이어 Sigmoid", Sigmoid()),
                        ("레이어 Softmax", Softmax()), ("레이어 Tanh", Tanh()),
                        ("레이어 LeakyReLU", LeakyReLU(0.1)), ("레이어 ELU", ELU(1.0))]:
        check(name, weighted_sum_loss(lambda layer=layer: layer(z), Rz), {"x": z})

    # Dropout: 매 순전파 전에 다시 시드를 설정하여 호출할 때마다 마스크가 동일하도록 함
    drop = Dropout(p=0.3)

    def drop_out():
        drop.rng = np.random.default_rng(7)
        return drop(z)

    check("레이어 Dropout (학습 모드)", weighted_sum_loss(drop_out, Rz), {"x": z})
    log()


# ---------------------------------------------------------------- 3. 손실 함수
def check_losses():
    log("== 3. 손실 함수 ==")
    n = 6
    pred = Tensor(rng.standard_normal((n, 1)), requires_grad=True)
    target = rng.standard_normal((n, 1))
    check("손실 MSE", lambda: mse_loss(pred, target), {"pred": pred})

    logit = Tensor(rng.standard_normal((n, 1)), requires_grad=True)
    y01 = rng.integers(0, 2, (n, 1)).astype(float)
    check("손실 BCE (Sigmoid 경유)", lambda: binary_cross_entropy(logit.sigmoid(), y01), {"logits": logit})

    logits = Tensor(rng.standard_normal((n, 4)), requires_grad=True)
    labels = rng.integers(0, 4, n)
    check("손실 CrossEntropy", lambda: cross_entropy(logits, labels), {"logits": logits})
    log()


# ---------------------------------------------------------------- 4. 전체 네트워크
def check_networks():
    log("== 4. 전체 네트워크 (모든 파라미터) ==")
    # XOR 형태 네트워크: Linear_1 -> ReLU -> Linear_2 -> Sigmoid -> BCE
    X = away_from_zero((4, 2))
    y = np.array([[0.], [1.], [1.], [0.]])
    l1, l2 = Linear(2, 8, init="he", rng=rng), Linear(8, 1, init="he", rng=rng)
    l1.b.data = rng.uniform(0.1, 0.3, 8)
    net = Sequential(l1, ReLU(), l2, Sigmoid())
    loss = lambda: binary_cross_entropy(net(Tensor(X)), y)
    check("레이어 Linear_1 (MLP 내부)", loss, {"W1": l1.W, "b1": l1.b})
    check("레이어 Linear_2 (MLP 내부)", loss, {"W2": l2.W, "b2": l2.b})

    # MNIST 형태 네트워크: Linear -> Tanh -> Linear -> CrossEntropy (Xavier 초기화)
    Xm = rng.standard_normal((8, 10))
    ym = rng.integers(0, 5, 8)
    m1, m2 = Linear(10, 6, init="xavier", rng=rng), Linear(6, 5, init="xavier", rng=rng)
    mlp = Sequential(m1, Tanh(), m2)
    check("MLP Tanh + CrossEntropy", lambda: cross_entropy(mlp(Tensor(Xm)), ym),
          {"W1": m1.W, "b1": m1.b, "W2": m2.W, "b2": m2.b})
    log()


def main():
    global rng
    ap = argparse.ArgumentParser(description="수치 미분으로 역전파 기울기 검증")
    ap.add_argument("--seed", type=int, default=42, help="무작위 입력·가중치 생성용 시드 (기본값 42)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    log(f"기울기 검증  (ε = 1e-5, 중앙 차분, 상대 오차 기준 1e-7, 시드 {args.seed})")
    log("=" * 78)
    check_ops()
    check_layers()
    check_losses()
    check_networks()

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    max_diff = max(err for _, _, err in RESULTS)
    log("=" * 78)
    if n_fail == 0:
        log(f"기울기 검사 {len(RESULTS)}개 모두 통과! "
            f"최대 오차: {max_diff:.2e} < 1e-07 ✓")
    else:
        log(f"검사 {len(RESULTS)}개 중 {n_fail}개 실패 (최대 오차 {max_diff:.2e})")

    os.makedirs("reports", exist_ok=True)
    with open(os.path.join("reports", "gradient_check_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
