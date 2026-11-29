"""
train_xor.py
============
Solves XOR with the framework: Linear(2,16) -> ReLU -> Linear(16,1) -> Sigmoid,
binary cross-entropy loss, full batch (4 samples = 1 step per epoch).

XOR is the classic "needs a hidden layer" problem: no single straight line
separates {(0,1),(1,0)} from {(0,0),(1,1)}, so a linear model fails.

Pass criterion (He init): loss < 0.1 or accuracy >= 95% within 100 epochs.

Usage:
    python train_xor.py                      # He init + Adam (default)
    python train_xor.py --init zero          # watch it get stuck at 0.6931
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
    """Train on XOR and return the per-epoch loss history and the model."""
    rng = np.random.default_rng(seed)
    model = build_model(init, hidden, rng)
    if optimizer == "adam":
        opt = Adam(model.parameters(), lr=lr or 0.05)
    else:
        opt = SGD(model.parameters(), lr=lr or 0.5)

    history = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()                       # 1. clear old gradients
        pred = model(Tensor(X))               # 2. forward pass (builds the graph)
        loss = binary_cross_entropy(pred, Y)  # 3. scalar loss
        loss.backward()                       # 4. backprop through the graph
        opt.step()                            # 5. update parameters
        history.append(loss.item())
        if verbose and (epoch == 1 or epoch % 10 == 0):
            acc = ((pred.data > 0.5) == Y).mean() * 100
            print(f"Epoch {epoch:3d} | loss {loss.item():.4f} | acc {acc:5.1f}%")
    return history, model


def main():
    ap = argparse.ArgumentParser(description="Train an MLP on XOR")
    ap.add_argument("--init", default="he", choices=["zero", "random", "he", "xavier"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"XOR | init={args.init} optimizer={args.optimizer} hidden={args.hidden}\n")
    history, model = train(args.init, args.optimizer, args.lr, args.hidden, args.epochs, args.seed)

    with no_grad():
        prob = model(Tensor(X)).data
    acc = ((prob > 0.5) == Y).mean() * 100
    print("\nPredictions:")
    for x, p, t in zip(X, prob, Y):
        print(f"  {x.astype(int)} -> {p[0]:.4f}  (target {int(t[0])})")

    passed = history[-1] < 0.1 or acc >= 95
    print(f"\nFinal loss {history[-1]:.4f}, accuracy {acc:.1f}% -> "
          f"{'PASS' if passed else 'FAIL'} (criterion: loss < 0.1 or acc >= 95%)")


if __name__ == "__main__":
    main()
