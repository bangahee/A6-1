"""
train_mnist.py
==============
MNIST digit classification with the framework.

Model : Linear(784,128) -> ReLU -> Linear(128,10)   (He init)
Loss  : cross-entropy (log-softmax inside, for numerical stability)
Optim : Adam, lr 1e-3, mini-batches of 64
Data  : raw IDX files downloaded and parsed by data/mnist.py (no torch/keras)

Pass criterion: >= 80% test accuracy after 1 epoch.

Usage:
    python train_mnist.py                       # 1 epoch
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
    model.eval()  # turns Dropout off
    correct = 0
    with no_grad():
        for i in range(0, len(X), batch_size):
            logits = model(Tensor(X[i:i + batch_size])).data
            correct += (logits.argmax(axis=1) == y[i:i + batch_size]).sum()
    model.train()
    return correct / len(X) * 100


def main():
    ap = argparse.ArgumentParser(description="Train an MLP on MNIST")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"Loaded MNIST: train {X_train.shape}, test {X_test.shape}")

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
                print(f"  epoch {epoch} step {step:4d}/{len(loader)} | loss {running / 200:.4f}")
                running = 0.0
        test_acc = evaluate(model, X_test, y_test)
        print(f"Epoch {epoch}: test accuracy {test_acc:.2f}%  ({time.time() - t0:.1f}s)")

    print(f"\nResult after {args.epochs} epoch(s): {test_acc:.2f}% -> "
          f"{'PASS' if test_acc >= 80 else 'FAIL'} (criterion: >= 80% after 1 epoch)")


if __name__ == "__main__":
    main()
