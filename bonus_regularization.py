"""
bonus_regularization.py
=======================
BONUS: does regularization reduce overfitting?

Setup chosen to OVERFIT on purpose: only 1,000 MNIST training images, a large
network (784 -> 512 -> 512 -> 10), 60 epochs, SGD with momentum. We compare:
    baseline       no regularization
    dropout 0.5    inverted dropout after each hidden layer
    L2 (wd)        weight decay added to the gradient in the optimizer

Every model reaches 100% TRAIN accuracy (it memorizes 1,000 images), so we look
at the TEST side:
  * test accuracy  - does the model generalize better?
  * test loss      - an overfit model is confidently wrong on unseen data, which
                     shows up as a high (often rising) test loss even when test
                     accuracy barely moves.

Why SGD and not Adam here? Adding λW to the gradient ("classic" L2) interacts
badly with Adam's per-parameter scaling: the decay term gets normalised away
(this is the motivation for AdamW). With SGD, L2 behaves as the textbook says.

Usage:  python bonus_regularization.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Tensor, no_grad
from data import DataLoader, load_mnist
from nn import Dropout, Linear, ReLU, Sequential, cross_entropy
from optim import SGD

N_TRAIN, EPOCHS, HIDDEN = 1000, 60, 512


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
    """Returns (accuracy %, cross-entropy loss) with dropout switched off."""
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
    print(f"{name:<16} train acc {tr_acc:6.2f}%   test acc {accs[-1]:6.2f}%   test loss {losses[-1]:.3f}")
    return accs, losses


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    Xtr, ytr = X_train[:N_TRAIN], y_train[:N_TRAIN]
    Xte, yte = X_test, y_test
    print(f"Training on {N_TRAIN} images for {EPOCHS} epochs, testing on {len(Xte)}\n")
    curves = {
        "baseline": run("baseline"),
        "dropout 0.5": run("dropout 0.5", dropout=0.5),
        "L2 wd=5e-3": run("L2 wd=5e-3", wd=5e-3),
        "dropout + L2": run("dropout + L2", dropout=0.5, wd=1e-3),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, EPOCHS + 1)
    for name, (accs, losses) in curves.items():
        axes[0].plot(epochs, accs, lw=2, label=name)
        axes[1].plot(epochs, losses, lw=2, label=name)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_ylabel("Test loss (cross-entropy)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Regularization with only {N_TRAIN} training images (SGD + momentum)")
    fig.tight_layout()
    fig.savefig("figures/bonus_regularization.png", dpi=150)
    print("\nSaved figures/bonus_regularization.png")
