"""
bonus_regularization.py
=======================
보너스: 정규화는 과적합을 줄여 줄까요?

일부러 "과적합"이 일어나도록 설정했습니다: MNIST 학습 이미지 1,000장만 사용하고,
큰 네트워크(784 -> 512 -> 512 -> 10)를 모멘텀 SGD로 60 에폭 학습합니다. 비교 대상:
    기본 (정규화 없음)
    Dropout 0.5      각 은닉층 뒤에 Inverted Dropout 적용
    L2 (wd)          옵티마이저에서 기울기에 가중치 감쇠를 더함

모든 모델이 "학습" 정확도 100%에 도달하므로 (1,000장을 외워 버림) "테스트" 쪽을 봅니다.
  * 테스트 정확도  - 모델이 더 잘 일반화하는가?
  * 테스트 Loss    - 과적합된 모델은 처음 보는 데이터에 대해 확신에 찬 오답을 내며,
                     테스트 정확도가 거의 변하지 않아도 테스트 Loss가 높게
                     (종종 점점 높아지게) 나타납니다.

왜 Adam이 아니라 SGD인가? 기울기에 λW를 더하는 "고전적인" L2는 Adam의 파라미터별
스케일링과 잘 맞지 않아 감쇠 효과가 정규화되어 사라집니다 (이것이 AdamW가 등장한
이유입니다). SGD에서는 L2가 교과서대로 동작합니다.

사용법:
    python bonus_regularization.py            # 기본 시드 0
    python bonus_regularization.py --seed 1
"""

import argparse
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Tensor, no_grad
from data import DataLoader, load_mnist
from nn import Dropout, Linear, ReLU, Sequential, cross_entropy
from optim import SGD
from plot_style import use_korean_font

N_TRAIN, EPOCHS, HIDDEN = 1000, 60, 512


def pad(text, width):
    """한글처럼 폭이 2칸인 문자를 고려하여 터미널 표시 폭 기준으로 공백을 채웁니다."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(width - w, 0)


def build(dropout, rng):
    layers = [Linear(784, HIDDEN, rng=rng), ReLU()]
    if dropout:
        layers.append(Dropout(dropout, rng=rng))
    layers += [Linear(HIDDEN, HIDDEN, rng=rng), ReLU()]
    if dropout:
        layers.append(Dropout(dropout, rng=rng))
    layers.append(Linear(HIDDEN, 10, rng=rng))
    return Sequential(*layers)


def evaluate(model, X, y):
    """Dropout을 끈 상태에서 (정확도 %, 교차 엔트로피 Loss)를 반환합니다."""
    model.eval()
    with no_grad():
        logits = model(Tensor(X))
        acc = (logits.data.argmax(1) == y).mean() * 100
        loss = cross_entropy(logits, y).item()
    model.train()
    return acc, loss


def run(name, dropout=0.0, wd=0.0, seed=0):
    rng = np.random.default_rng(seed)
    model = build(dropout, rng)
    opt = SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=wd)
    loader = DataLoader(Xtr, ytr, batch_size=64, rng=rng)
    accs, losses = [], []
    for _ in range(EPOCHS):
        for xb, yb in loader:
            opt.zero_grad()
            cross_entropy(model(Tensor(xb)), yb).backward()
            opt.step()
        a, l = evaluate(model, Xte, yte)
        accs.append(a)
        losses.append(l)
    tr_acc, _ = evaluate(model, Xtr, ytr)
    print(f"{pad(name, 28)} 학습 정확도 {tr_acc:6.2f}%   테스트 정확도 {accs[-1]:6.2f}%   테스트 Loss {losses[-1]:.3f}")
    return accs, losses


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="보너스: Dropout / L2 정규화 실험")
    ap.add_argument("--seed", type=int, default=0, help="가중치 초기화·배치 순서·Dropout 마스크용 시드 (기본값 0)")
    args = ap.parse_args()
    use_korean_font()
    X_train, y_train, X_test, y_test = load_mnist()
    Xtr, ytr = X_train[:N_TRAIN], y_train[:N_TRAIN]
    Xte, yte = X_test, y_test
    print(f"학습 이미지 {N_TRAIN}장으로 {EPOCHS} 에폭 학습, 테스트 이미지 {len(Xte)}장으로 평가 (시드 {args.seed})\n")
    curves = {
        "기본 (정규화 없음)": run("기본 (정규화 없음)", seed=args.seed),
        "Dropout 0.5": run("Dropout 0.5", dropout=0.5, seed=args.seed),
        "L2 (wd=5e-3)": run("L2 (wd=5e-3)", wd=5e-3, seed=args.seed),
        "Dropout 0.5 + L2 (wd=1e-3)": run("Dropout 0.5 + L2 (wd=1e-3)", dropout=0.5, wd=1e-3, seed=args.seed),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, EPOCHS + 1)
    for name, (accs, losses) in curves.items():
        axes[0].plot(epochs, accs, lw=2, label=name)
        axes[1].plot(epochs, losses, lw=2, label=name)
    axes[0].set_ylabel("테스트 정확도 (%)")
    axes[1].set_ylabel("테스트 Loss (교차 엔트로피)")
    for ax in axes:
        ax.set_xlabel("에폭 (Epoch)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"학습 이미지 {N_TRAIN}장만 사용했을 때의 정규화 효과 (모멘텀 SGD)")
    fig.tight_layout()
    fig.savefig("figures/bonus_regularization.png", dpi=150)
    print("\nfigures/bonus_regularization.png 저장 완료")
