"""
gradient_check.py
=================
Proves the backprop implementation is correct by comparing the ANALYTIC
gradient (from loss.backward()) with a NUMERICAL gradient computed by central
differences:

    dL/dx_i  ≈  [ L(x + ε e_i) - L(x - ε e_i) ] / (2ε),     ε = 1e-5

Agreement is measured with the relative error

    rel = ||g_analytic - g_numeric|| / max(||g_analytic|| + ||g_numeric||, tiny)

and every check must satisfy rel < 1e-7.

Why relative error? An absolute difference of 1e-6 is tiny if gradients are ~1
but huge if they are ~1e-6. Dividing by the magnitudes makes the test scale-free.

Why central differences? The one-sided formula [L(x+ε) - L(x)] / ε has error
O(ε); the central one has error O(ε²) ≈ 1e-10, comfortably below 1e-7.

Practical details:
  * everything runs in float64 (float32 can't resolve 1e-7 relative error);
  * inputs to ReLU-like functions are pushed away from 0, because at the kink
    the function isn't differentiable and the numerical estimate is meaningless;
  * for layers whose output is a vector we use L = sum(out * R) with a fixed
    random R, so every output element influences the loss differently.

Usage:  python gradient_check.py          (log also saved to reports/)
"""

import os
import sys

import numpy as np

from core import Tensor, no_grad
from nn import (Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout,
                Sequential, mse_loss, binary_cross_entropy, cross_entropy)

EPS = 1e-5
THRESHOLD = 1e-7
rng = np.random.default_rng(42)
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(msg)


def numerical_gradient(f, t, eps=EPS):
    """Central-difference gradient of scalar function f() w.r.t. tensor t."""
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
            t.data[i] = orig  # restore!
            grad[i] = (f_plus - f_minus) / (2 * eps)
            it.iternext()
    return grad


def relative_error(a, n):
    return np.linalg.norm(a - n) / max(np.linalg.norm(a) + np.linalg.norm(n), 1e-12)


def away_from_zero(shape, margin=0.1):
    """Random values with |x| >= margin (avoids non-differentiable kinks)."""
    x = rng.standard_normal(shape)
    return np.sign(x) * (np.abs(x) + margin)


RESULTS = []


def check(name, loss_fn, tensors):
    """Run backward once, then compare each tensor's grad to the numeric estimate.

    loss_fn : callable returning a scalar Tensor (rebuilds the graph each call)
    tensors : dict  label -> Tensor (requires_grad=True)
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
    tag = "[Pass]" if ok else "[FAIL]"
    log(f"{tag} {name:<28} Analytic: {worst_pair[0]: .6f}, "
        f"Numerical: {worst_pair[1]: .6f}, Diff: {worst:.2e}")
    for label, err in details:
        log(f"         └─ d/d{label:<10} rel. error = {err:.2e}")


def weighted_sum_loss(out_fn, R):
    """L = sum(out * R): turns a vector output into a scalar that depends on
    every element with a different weight."""
    return lambda: (out_fn() * Tensor(R)).sum()


# ---------------------------------------------------------------- 1. raw ops
def check_ops():
    log("== 1. Basic operations (incl. broadcasting) ==")
    A = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    B = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    b = Tensor(rng.standard_normal((3,)), requires_grad=True)      # broadcast row
    c = Tensor(rng.standard_normal((4, 1)), requires_grad=True)    # broadcast column
    P = Tensor(rng.uniform(0.5, 2.0, (4, 3)), requires_grad=True)  # positive (div/log)
    M = Tensor(rng.standard_normal((3, 5)), requires_grad=True)
    R = rng.standard_normal((4, 3))
    R5 = rng.standard_normal((4, 5))

    check("Op_Add (broadcast)", weighted_sum_loss(lambda: A + b + c, R), {"A": A, "b": b, "c": c})
    check("Op_Sub", weighted_sum_loss(lambda: A - B - b, R), {"A": A, "B": B, "b": b})
    check("Op_Mul (broadcast)", weighted_sum_loss(lambda: A * B * c, R), {"A": A, "B": B, "c": c})
    check("Op_Div", weighted_sum_loss(lambda: A / P + b / P, R), {"A": A, "P": P, "b": b})
    check("Op_MatMul", weighted_sum_loss(lambda: A @ M, R5), {"A": A, "M": M})
    check("Op_Pow/Exp/Log", weighted_sum_loss(lambda: (P ** 3).log() + (A * 0.5).exp(), R), {"A": A, "P": P})
    check("Op_Sum/Mean (axis)", lambda: (A.sum(axis=0) * b).sum() + (A * B).mean(axis=1).sum(),
          {"A": A, "B": B, "b": b})
    check("Op_Reuse (x*x + x)", weighted_sum_loss(lambda: A * A + A, R), {"A": A})
    log()


# ---------------------------------------------------------------- 2. layers
def check_layers():
    log("== 2. Layers ==")
    n, d_in, d_out = 5, 4, 3
    x = Tensor(rng.standard_normal((n, d_in)), requires_grad=True)
    R = rng.standard_normal((n, d_out))

    lin = Linear(d_in, d_out, init="he", rng=rng)
    lin.b.data = rng.standard_normal(d_out)  # non-zero bias for a meaningful test
    check("Layer Linear", weighted_sum_loss(lambda: lin(x), R), {"x": x, "W": lin.W, "b": lin.b})

    z = Tensor(away_from_zero((n, d_in)), requires_grad=True)
    Rz = rng.standard_normal((n, d_in))
    for name, layer in [("Layer ReLU", ReLU()), ("Layer Sigmoid", Sigmoid()),
                        ("Layer Softmax", Softmax()), ("Layer Tanh", Tanh()),
                        ("Layer LeakyReLU", LeakyReLU(0.1)), ("Layer ELU", ELU(1.0))]:
        check(name, weighted_sum_loss(lambda layer=layer: layer(z), Rz), {"x": z})

    # Dropout: re-seed before each forward so the mask is identical every call.
    drop = Dropout(p=0.3)

    def drop_out():
        drop.rng = np.random.default_rng(7)
        return drop(z)

    check("Layer Dropout (train)", weighted_sum_loss(drop_out, Rz), {"x": z})
    log()


# ---------------------------------------------------------------- 3. losses
def check_losses():
    log("== 3. Loss functions ==")
    n = 6
    pred = Tensor(rng.standard_normal((n, 1)), requires_grad=True)
    target = rng.standard_normal((n, 1))
    check("Loss MSE", lambda: mse_loss(pred, target), {"pred": pred})

    logit = Tensor(rng.standard_normal((n, 1)), requires_grad=True)
    y01 = rng.integers(0, 2, (n, 1)).astype(float)
    check("Loss BCE (via Sigmoid)", lambda: binary_cross_entropy(logit.sigmoid(), y01), {"logits": logit})

    logits = Tensor(rng.standard_normal((n, 4)), requires_grad=True)
    labels = rng.integers(0, 4, n)
    check("Loss CrossEntropy", lambda: cross_entropy(logits, labels), {"logits": logits})
    log()


# ---------------------------------------------------------------- 4. networks
def check_networks():
    log("== 4. End-to-end networks (every parameter) ==")
    # XOR-style network: Linear_1 -> ReLU -> Linear_2 -> Sigmoid -> BCE
    X = away_from_zero((4, 2))
    y = np.array([[0.], [1.], [1.], [0.]])
    l1, l2 = Linear(2, 8, init="he", rng=rng), Linear(8, 1, init="he", rng=rng)
    l1.b.data = rng.uniform(0.1, 0.3, 8)
    net = Sequential(l1, ReLU(), l2, Sigmoid())
    loss = lambda: binary_cross_entropy(net(Tensor(X)), y)
    check("Layer Linear_1 (in MLP)", loss, {"W1": l1.W, "b1": l1.b})
    check("Layer Linear_2 (in MLP)", loss, {"W2": l2.W, "b2": l2.b})

    # MNIST-style network: Linear -> ReLU -> Linear -> CrossEntropy (Xavier + Tanh too)
    Xm = rng.standard_normal((8, 10))
    ym = rng.integers(0, 5, 8)
    m1, m2 = Linear(10, 6, init="xavier", rng=rng), Linear(6, 5, init="xavier", rng=rng)
    mlp = Sequential(m1, Tanh(), m2)
    check("MLP Tanh + CrossEntropy", lambda: cross_entropy(mlp(Tensor(Xm)), ym),
          {"W1": m1.W, "b1": m1.b, "W2": m2.W, "b2": m2.b})
    log()


def main():
    log("Gradient Check  (ε = 1e-5, central difference, relative error threshold 1e-7)")
    log("=" * 78)
    check_ops()
    check_layers()
    check_losses()
    check_networks()

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    max_diff = max(err for _, _, err in RESULTS)
    log("=" * 78)
    if n_fail == 0:
        log(f"All {len(RESULTS)} gradient checks passed! "
            f"Maximum difference: {max_diff:.2e} < 1e-07 ✓")
    else:
        log(f"{n_fail} of {len(RESULTS)} checks FAILED (max difference {max_diff:.2e})")

    os.makedirs("reports", exist_ok=True)
    with open(os.path.join("reports", "gradient_check_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
