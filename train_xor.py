"""
train_xor.py
============
프레임워크로 XOR 문제를 해결합니다: Linear(2,16) -> ReLU -> Linear(16,1) -> Sigmoid,
이진 교차 엔트로피 손실, 전체 배치 (샘플 4개 = 에폭당 1스텝).

XOR은 대표적인 "은닉층이 필요한" 문제입니다. 직선 하나로는 {(0,1),(1,0)}과
{(0,0),(1,1)}을 나눌 수 없으므로 선형 모델로는 풀 수 없습니다.

통과 기준 (He 초기화): 100 에폭 내 Loss < 0.1 또는 정확도 >= 95%.

사용법:
    python train_xor.py                      # He 초기화 + Adam (기본값)
    python train_xor.py --init zero          # Loss가 0.6931에서 멈추는 것을 확인
    python train_xor.py --optimizer sgd --lr 0.5
"""

import argparse

import numpy as np

from core import Tensor, no_grad
from nn import Linear, ReLU, Sigmoid, Sequential, binary_cross_entropy
from optim import SGD, Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
Y = np.array([[0], [1], [1], [0]], dtype=np.float64)


def build_model(init="he", hidden=16, rng=None):
    return Sequential(
        Linear(2, hidden, init=init, rng=rng),
        ReLU(),
        Linear(hidden, 1, init=init, rng=rng),
        Sigmoid(),
    )


def train(init="he", optimizer="adam", lr=None, hidden=16, epochs=100, seed=0, verbose=True):
    """XOR을 학습하고, 에폭별 Loss 기록과 모델을 반환합니다."""
    rng = np.random.default_rng(seed)
    model = build_model(init, hidden, rng)
    if optimizer == "adam":
        opt = Adam(model.parameters(), lr=lr or 0.05)
    else:
        opt = SGD(model.parameters(), lr=lr or 0.5)

    history = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()                       # 1. 이전 기울기 초기화
        pred = model(Tensor(X))               # 2. 순전파 (계산 그래프 생성)
        loss = binary_cross_entropy(pred, Y)  # 3. 스칼라 손실
        loss.backward()                       # 4. 그래프를 따라 역전파
        opt.step()                            # 5. 파라미터 업데이트
        history.append(loss.item())
        if verbose and (epoch == 1 or epoch % 10 == 0):
            acc = ((pred.data > 0.5) == Y).mean() * 100
            print(f"에폭 {epoch:3d} | Loss {loss.item():.4f} | 정확도 {acc:5.1f}%")
    return history, model


def main():
    ap = argparse.ArgumentParser(description="XOR 문제로 MLP 학습")
    ap.add_argument("--init", default="he", choices=["zero", "random", "he", "xavier"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="가중치 초기화·데이터 셔플용 시드 (기본값 0)")
    args = ap.parse_args()

    print(f"XOR | 초기화={args.init} 옵티마이저={args.optimizer} 은닉 유닛={args.hidden} 시드={args.seed}\n")
    history, model = train(args.init, args.optimizer, args.lr, args.hidden, args.epochs, args.seed)

    with no_grad():
        prob = model(Tensor(X)).data
    acc = ((prob > 0.5) == Y).mean() * 100
    print("\n예측 결과:")
    for x, p, t in zip(X, prob, Y):
        print(f"  {x.astype(int)} -> {p[0]:.4f}  (정답 {int(t[0])})")

    passed = history[-1] < 0.1 or acc >= 95
    print(f"\n최종 Loss {history[-1]:.4f}, 정확도 {acc:.1f}% -> "
          f"{'통과' if passed else '실패'} (기준: Loss < 0.1 또는 정확도 >= 95%)")


if __name__ == "__main__":
    main()
