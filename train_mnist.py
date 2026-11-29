"""
train_mnist.py
==============
프레임워크로 MNIST 손글씨 숫자를 분류합니다.

모델  : Linear(784,128) -> ReLU -> Linear(128,10)   (He 초기화)
손실  : 교차 엔트로피 (수치 안정성을 위해 내부에서 log-softmax 사용)
최적화: Adam, lr 1e-3, 미니배치 크기 64
데이터: data/mnist.py가 원본 IDX 파일을 다운로드하고 직접 파싱 (torch/keras 미사용)

통과 기준: 1 에폭 후 테스트 정확도 >= 80%.

사용법:
    python train_mnist.py                       # 1 에폭
    python train_mnist.py --epochs 3 --dropout 0.2 --weight-decay 1e-4
"""

import argparse
import time

import numpy as np

from core import Tensor, no_grad
from data import DataLoader, load_mnist
from nn import Dropout, Linear, ReLU, Sequential, cross_entropy
from optim import SGD, Adam


def build_model(hidden=128, dropout=0.0, init="he", rng=None):
    layers = [Linear(784, hidden, init=init, rng=rng), ReLU()]
    if dropout > 0:
        layers.append(Dropout(dropout, rng=rng))
    layers.append(Linear(hidden, 10, init=init, rng=rng))
    return Sequential(*layers)


def evaluate(model, X, y, batch_size=1000):
    model.eval()  # Dropout 비활성화
    correct = 0
    with no_grad():
        for i in range(0, len(X), batch_size):
            logits = model(Tensor(X[i:i + batch_size])).data
            correct += (logits.argmax(axis=1) == y[i:i + batch_size]).sum()
    model.train()
    return correct / len(X) * 100


def main():
    ap = argparse.ArgumentParser(description="MNIST로 MLP 학습")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0, help="가중치 초기화·데이터 셔플용 시드 (기본값 0)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"MNIST 로드 완료: 학습 {X_train.shape}, 테스트 {X_test.shape} (시드 {args.seed})")

    model = build_model(args.hidden, args.dropout, rng=rng)
    Opt = Adam if args.optimizer == "adam" else SGD
    opt = Opt(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(X_train, y_train, batch_size=args.batch_size, shuffle=True, rng=rng)

    for epoch in range(1, args.epochs + 1):
        t0, running = time.time(), 0.0
        for step, (xb, yb) in enumerate(loader, 1):
            opt.zero_grad()
            loss = cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  에폭 {epoch} 스텝 {step:4d}/{len(loader)} | Loss {running / 200:.4f}")
                running = 0.0
        test_acc = evaluate(model, X_test, y_test)
        print(f"에폭 {epoch}: 테스트 정확도 {test_acc:.2f}%  ({time.time() - t0:.1f}초)")

    print(f"\n{args.epochs} 에폭 후 결과: {test_acc:.2f}% -> "
          f"{'통과' if test_acc >= 80 else '실패'} (기준: 1 에폭 후 >= 80%)")


if __name__ == "__main__":
    main()
