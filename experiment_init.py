"""
experiment_init.py
==================
How does weight initialization affect training? Three experiments:

A) REQUIRED - the mission's XOR network (2 -> 16 -> 1, ReLU, Adam lr 0.05):
   Zero vs Random vs He (Xavier added as an optional extra line).
   -> figures/init_comparison.png   (x: epoch 0-100, y: loss 0-1.0)

B) Deeper XOR network (2 -> 64 -> 64 -> 64 -> 64 -> 1, ReLU, SGD lr 0.1).
   In a tiny 2-input network N(0,1) is almost the same as He (He std for 2 inputs
   is sqrt(2/2) = 1), so Random looks fine in (A). With 64 inputs per layer,
   N(0,1) is ~5.7x too large per layer and the problem becomes obvious.
   -> figures/init_comparison_deep.png

C) Why? Forward activation scale and backward gradient scale, layer by layer,
   in a 10-layer, 256-wide ReLU network at initialization.
   -> figures/activation_gradient_stats.png

Every curve in A and B is the mean over 5 random seeds (shaded = min/max).

Usage:  python experiment_init.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Tensor
from nn import Linear, ReLU, Sequential, Sigmoid, binary_cross_entropy
from optim import SGD, Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
Y = np.array([[0], [1], [1], [0]], dtype=np.float64)
SEEDS = range(5)
EPOCHS = 100
INITS = ["zero", "random", "he", "xavier"]
LABELS = {"zero": "Zero Init", "random": "Random Init N(0,1)", "he": "He Init",
          "xavier": "Xavier Init (optional)"}
COLORS = {"zero": "#d62728", "random": "#ff7f0e", "he": "#2ca02c", "xavier": "#1f77b4"}
STYLES = {"zero": "-", "random": "-", "he": "-", "xavier": "--"}

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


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
    # ---- table
    log(f"\n{name}")
    log(f"{'Initialization':<24}{'Epoch 5 Loss':>14}{'Epoch 50 Loss':>15}{'Epoch 100 Loss':>16}  Converged?")
    for init in INITS:
        c = curves[init].mean(axis=0)
        e5, e50, e100 = c[4], c[49], c[99]
        if e100 < 0.1:
            first = int(np.argmax(c < 0.1)) + 1
            verdict = f"Yes (loss<0.1 at epoch {first})"
        elif abs(c[0] - c[49]) < 1e-6:
            verdict = "No (stuck - no change)"
        else:
            verdict = "No"
        log(f"{LABELS[init]:<24}{e5:>14.4f}{e50:>15.4f}{e100:>16.4f}  {verdict}")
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
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (binary cross-entropy)")
    ax.set_title(title)
    ax.set_xlim(0, EPOCHS)
    if logy:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def layer_stats(init, depth=10, width=256, n=512, seed=0):
    """Std of activations (forward) and of weight gradients (backward) per layer."""
    rng = np.random.default_rng(seed)
    layers = [Linear(width, width, init=init, rng=rng) for _ in range(depth)]
    x = Tensor(rng.standard_normal((n, width)))
    acts, h = [], x
    for lin in layers:
        h = lin(h).relu()
        acts.append(h.data.std())
    # A simple scalar loss so we can look at gradient magnitudes per layer.
    (h * Tensor(rng.standard_normal(h.shape) / n)).sum().backward()
    grads = [lin.W.grad.std() for lin in layers]
    return np.array(acts), np.array(grads)


def plot_stats(path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    log("\nC) 10-layer ReLU network (width 256) at initialization")
    log(f"{'Initialization':<24}{'act std L1':>12}{'act std L10':>13}{'grad std L1':>13}{'grad std L10':>14}")
    for init in ["random", "xavier", "he"]:
        a, g = layer_stats(init)
        layers = np.arange(1, len(a) + 1)
        axes[0].semilogy(layers, a, "o" + STYLES[init], color=COLORS[init], label=LABELS[init])
        axes[1].semilogy(layers, g, "o" + STYLES[init], color=COLORS[init], label=LABELS[init])
        log(f"{LABELS[init]:<24}{a[0]:>12.3g}{a[-1]:>13.3g}{g[0]:>13.3g}{g[-1]:>14.3g}")
    log("Zero Init: every activation and every weight gradient is exactly 0.")
    axes[0].set_title("Forward: activation std per layer")
    axes[1].set_title("Backward: weight-gradient std per layer")
    for ax in axes:
        ax.set_xlabel("Layer")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.suptitle("Random N(0,1) explodes, Xavier shrinks (vanishes) under ReLU, He stays stable")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    log("Initialization experiments (mean over 5 seeds)")
    log("=" * 86)

    adam = lambda p: Adam(p, lr=0.05)
    curves_a = run_experiment("A) XOR, 2-16-1 ReLU network, Adam lr=0.05 (mission network)",
                              [2, 16, 1], adam)
    plot_curves(curves_a, "figures/init_comparison.png",
                "XOR loss by initialization (2-16-1 ReLU, Adam)", ylim=(0, 1.0))

    sgd = lambda p: SGD(p, lr=0.1)
    curves_b = run_experiment("B) XOR, 2-64-64-64-64-1 ReLU network, SGD lr=0.1 (deeper)",
                              [2, 64, 64, 64, 64, 1], sgd)
    plot_curves(curves_b, "figures/init_comparison_deep.png",
                "XOR loss by initialization (4 hidden layers x 64, SGD)", logy=True)

    plot_stats("figures/activation_gradient_stats.png")

    # Explicit check of the "Zero Init failure" criterion.
    z = curves_a["zero"]
    no_decrease = np.all(np.abs(z[:, 49] - z[:, 0]) < 1e-9)
    log("\nZero Init failure check: loss at epoch 1 = %.4f, epoch 50 = %.4f -> %s"
        % (z[:, 0].mean(), z[:, 49].mean(),
           "reproduced (no decrease) ✓" if no_decrease else "NOT reproduced"))
    he = curves_a["he"].mean(axis=0)
    log("He Init XOR check: loss at epoch 100 = %.4f -> %s"
        % (he[-1], "PASS (< 0.1) ✓" if he[-1] < 0.1 else "FAIL"))

    with open("reports/init_experiment_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    with open("reports/init_experiment_curves.json", "w") as f:
        json.dump({"A": {k: v.mean(axis=0).tolist() for k, v in curves_a.items()},
                   "B": {k: v.mean(axis=0).tolist() for k, v in curves_b.items()}}, f)
    print("\nSaved figures/ and reports/")


if __name__ == "__main__":
    main()
