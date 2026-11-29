"""
experiment_init.py
==================
가중치 초기화는 학습에 어떤 영향을 미칠까요? 세 가지 실험을 수행합니다.

A) 필수 - 미션의 XOR 네트워크 (2 -> 16 -> 1, ReLU, Adam lr 0.05):
   Zero vs Random vs He (Xavier는 선택 사항으로 추가).
   -> figures/init_comparison.png   (x축: 에폭 0-100, y축: Loss 0-1.0)

B) 더 깊은 XOR 네트워크 (2 -> 64 -> 64 -> 64 -> 64 -> 1, ReLU, SGD lr 0.1).
   입력이 2개인 작은 네트워크에서는 N(0,1)이 He와 거의 같기 때문에 (입력 2개일 때
   He의 표준편차는 sqrt(2/2) = 1) A에서는 Random도 잘 동작하는 것처럼 보입니다.
   층마다 입력이 64개이면 N(0,1)은 층마다 약 5.7배 너무 커서 문제가 분명해집니다.
   -> figures/init_comparison_deep.png

C) 원인 분석: 초기화 직후 10층, 너비 256 ReLU 네트워크에서 층별 순전파 활성값의
   크기와 역전파 기울기의 크기를 측정합니다.
   -> figures/activation_gradient_stats.png

A와 B의 모든 곡선은 무작위 시드 5개의 평균입니다 (음영 = 최솟값~최댓값).

사용법:
    python experiment_init.py                 # 기본: 시드 0~4 (결과 재현용)
    python experiment_init.py --seed 10       # 시드 10~14로 실행
    python experiment_init.py --n-seeds 10    # 시드 10개 평균
"""

import argparse
import json
import os
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Tensor
from nn import Linear, ReLU, Sequential, Sigmoid, binary_cross_entropy
from optim import SGD, Adam
from plot_style import use_korean_font

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
Y = np.array([[0], [1], [1], [0]], dtype=np.float64)
SEEDS = range(5)  # main()에서 --seed / --n-seeds 인자로 덮어씀
EPOCHS = 100
INITS = ["zero", "random", "he", "xavier"]
LABELS = {"zero": "Zero 초기화", "random": "Random 초기화 N(0,1)", "he": "He 초기화",
          "xavier": "Xavier 초기화 (선택)"}
COLORS = {"zero": "#d62728", "random": "#ff7f0e", "he": "#2ca02c", "xavier": "#1f77b4"}
STYLES = {"zero": "-", "random": "-", "he": "-", "xavier": "--"}

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def pad(text, width, align="left"):
    """한글처럼 폭이 2칸인 문자를 고려하여 터미널 표시 폭 기준으로 정렬합니다."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    space = " " * max(width - w, 0)
    return text + space if align == "left" else space + text


def mlp(init, widths, rng):
    layers = []
    for n_in, n_out in zip(widths[:-2], widths[1:-1]):
        layers += [Linear(n_in, n_out, init=init, rng=rng), ReLU()]
    layers += [Linear(widths[-2], widths[-1], init=init, rng=rng), Sigmoid()]
    return Sequential(*layers)


def train_xor(init, widths, make_opt, seed):
    rng = np.random.default_rng(seed)
    model = mlp(init, widths, rng)
    opt = make_opt(model.parameters())
    history = []
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = binary_cross_entropy(model(Tensor(X)), Y)
        loss.backward()
        opt.step()
        history.append(loss.item())
    return history


def run_experiment(name, widths, make_opt):
    curves = {}
    for init in INITS:
        curves[init] = np.array([train_xor(init, widths, make_opt, s) for s in SEEDS])
    # ---- 결과 표
    log(f"\n{name}")
    log(pad("초기화 방식", 26) + pad("에폭 5 Loss", 14, "right") + pad("에폭 50 Loss", 15, "right")
        + pad("에폭 100 Loss", 16, "right") + "  수렴 여부")
    for init in INITS:
        c = curves[init].mean(axis=0)
        e5, e50, e100 = c[4], c[49], c[99]
        if e100 < 0.1:
            first = int(np.argmax(c < 0.1)) + 1
            verdict = f"예 ({first} 에폭에서 Loss < 0.1)"
        elif abs(c[0] - c[49]) < 1e-6:
            verdict = "아니오 (정체 - 변화 없음)"
        else:
            verdict = "아니오"
        log(pad(LABELS[init], 26) + f"{e5:>14.4f}{e50:>15.4f}{e100:>16.4f}  {verdict}")
    return curves


def plot_curves(curves, path, title, ylim=None, logy=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, EPOCHS + 1)
    for init in INITS:
        c = curves[init]
        ax.plot(epochs, c.mean(axis=0), STYLES[init], color=COLORS[init], lw=2, label=LABELS[init])
        ax.fill_between(epochs, c.min(axis=0), c.max(axis=0), color=COLORS[init], alpha=0.15)
    ax.axhline(np.log(2), color="gray", ls=":", lw=1)
    ax.text(EPOCHS, np.log(2), " ln 2 = 0.6931", va="bottom", ha="right", color="gray", fontsize=9)
    ax.set_xlabel("에폭 (Epoch)")
    ax.set_ylabel("Loss (이진 교차 엔트로피)")
    ax.set_title(title)
    ax.set_xlim(0, EPOCHS)
    if logy:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.text(0.01, 0.01, f"실선: 시드 {SEEDS.start}~{SEEDS.stop - 1} ({len(SEEDS)}개) 평균 / 음영: 최솟값~최댓값",
             fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def layer_stats(init, depth=10, width=256, n=512, seed=0):
    """층별 활성값(순전파)과 가중치 기울기(역전파)의 표준편차."""
    rng = np.random.default_rng(seed)
    layers = [Linear(width, width, init=init, rng=rng) for _ in range(depth)]
    x = Tensor(rng.standard_normal((n, width)))
    acts, h = [], x
    for lin in layers:
        h = lin(h).relu()
        acts.append(h.data.std())
    # 층별 기울기 크기를 보기 위한 간단한 스칼라 손실
    (h * Tensor(rng.standard_normal(h.shape) / n)).sum().backward()
    grads = [lin.W.grad.std() for lin in layers]
    return np.array(acts), np.array(grads)


def plot_stats(path, seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    log("\nC) 초기화 직후 10층 ReLU 네트워크 (너비 256)")
    log(pad("초기화 방식", 26) + pad("활성값 std 1층", 16, "right") + pad("활성값 std 10층", 17, "right")
        + pad("기울기 std 1층", 16, "right") + pad("기울기 std 10층", 17, "right"))
    for init in ["random", "xavier", "he"]:
        a, g = layer_stats(init, seed=seed)
        layers = np.arange(1, len(a) + 1)
        axes[0].semilogy(layers, a, "o" + STYLES[init], color=COLORS[init], label=LABELS[init])
        axes[1].semilogy(layers, g, "o" + STYLES[init], color=COLORS[init], label=LABELS[init])
        log(pad(LABELS[init], 26) + f"{a[0]:>16.3g}{a[-1]:>17.3g}{g[0]:>16.3g}{g[-1]:>17.3g}")
    log("Zero 초기화: 모든 활성값과 모든 가중치 기울기가 정확히 0입니다.")
    axes[0].set_title("순전파: 층별 활성값 표준편차")
    axes[1].set_title("역전파: 층별 가중치 기울기 표준편차")
    for ax in axes:
        ax.set_xlabel("층 (Layer)")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.suptitle("Random N(0,1)은 폭주, Xavier는 ReLU에서 소실, He는 안정적으로 유지")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    global SEEDS
    ap = argparse.ArgumentParser(description="가중치 초기화 비교 실험")
    ap.add_argument("--seed", type=int, default=0, help="기준 시드 (기본값 0 -> 시드 0~4 사용)")
    ap.add_argument("--n-seeds", type=int, default=5, help="평균을 낼 시드 개수 (기본값 5)")
    args = ap.parse_args()
    SEEDS = range(args.seed, args.seed + args.n_seeds)
    use_korean_font()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    log(f"가중치 초기화 실험 (시드 {SEEDS.start}~{SEEDS.stop - 1}, {len(SEEDS)}개 평균)")
    log("=" * 86)

    adam = lambda p: Adam(p, lr=0.05)
    curves_a = run_experiment("A) XOR, 2-16-1 ReLU 네트워크, Adam lr=0.05 (미션 네트워크)",
                              [2, 16, 1], adam)
    plot_curves(curves_a, "figures/init_comparison.png",
                "초기화 방식별 XOR Loss (2-16-1 ReLU, Adam)", ylim=(0, 1.0))

    sgd = lambda p: SGD(p, lr=0.1)
    curves_b = run_experiment("B) XOR, 2-64-64-64-64-1 ReLU 네트워크, SGD lr=0.1 (깊은 네트워크)",
                              [2, 64, 64, 64, 64, 1], sgd)
    plot_curves(curves_b, "figures/init_comparison_deep.png",
                "초기화 방식별 XOR Loss (은닉층 4개 x 64, SGD)", logy=True)

    plot_stats("figures/activation_gradient_stats.png", seed=SEEDS.start)

    # "Zero 초기화 실패" 기준을 명시적으로 확인
    z = curves_a["zero"]
    no_decrease = np.all(np.abs(z[:, 49] - z[:, 0]) < 1e-9)
    log("\nZero 초기화 실패 확인: 1 에폭 Loss = %.4f, 50 에폭 Loss = %.4f -> %s"
        % (z[:, 0].mean(), z[:, 49].mean(),
           "재현 성공 (감소 없음) ✓" if no_decrease else "재현 실패"))
    he = curves_a["he"].mean(axis=0)
    log("He 초기화 XOR 확인: 100 에폭 Loss = %.4f -> %s"
        % (he[-1], "통과 (< 0.1) ✓" if he[-1] < 0.1 else "실패"))

    with open("reports/init_experiment_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    with open("reports/init_experiment_curves.json", "w") as f:
        json.dump({"A": {k: v.mean(axis=0).tolist() for k, v in curves_a.items()},
                   "B": {k: v.mean(axis=0).tolist() for k, v in curves_b.items()}}, f)
    print("\nfigures/ 와 reports/ 에 저장 완료")


if __name__ == "__main__":
    main()
