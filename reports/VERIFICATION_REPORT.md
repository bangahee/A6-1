# Verification Report — Gradient Checking

## Purpose

Backpropagation bugs are silent. A wrong sign or a missing broadcast reduction
still produces *a* number, and training may even appear to work, just worse.
Gradient checking compares every analytic gradient produced by `backward()`
with an independent numerical estimate, so a bug in the chain-rule code shows
up as a large mismatch.

## Method

| Item | Choice | Reason |
|---|---|---|
| Numerical gradient | central difference `[f(x+ε) − f(x−ε)] / 2ε` | error O(ε²) instead of O(ε) for the one-sided version |
| ε | `1e-5` | as specified by the mission |
| Metric | relative error `‖a − n‖ / max(‖a‖ + ‖n‖, 1e-12)` | scale-free, so a large and a small gradient are judged fairly |
| Threshold | `< 1e-7` for every checked tensor | mission requirement |
| Precision | float64 everywhere | float32 cannot resolve 1e-7 relative error |
| Vector outputs | loss `L = sum(out ⊙ R)`, with fixed random `R` | every output element affects L differently, so no gradient term can hide |
| ReLU-type inputs | values pushed to `|x| ≥ 0.1` | the kink at 0 is not differentiable, so the numeric estimate would be meaningless there |
| Dropout | RNG re-seeded before every forward | the mask must be identical on every evaluation of f |

## Coverage (22 checks)

1. **Operations:** add, sub, mul, div with row and column broadcasting, matmul, pow/exp/log, sum/mean over an axis, and a tensor reused twice (gradient accumulation).
2. **Layers:** Linear (x, W, b), ReLU, Sigmoid, Softmax, plus the bonus layers Tanh, LeakyReLU, ELU, and Dropout.
3. **Losses:** MSE, binary cross-entropy through a Sigmoid, and softmax cross-entropy.
4. **Networks end to end:** every parameter of the XOR MLP (Linear_1, Linear_2), and a Tanh + cross-entropy MLP with Xavier init.

## Result

All **22 / 22** checks passed. The maximum relative error is **8.85e-11**,
about three orders of magnitude below the 1e-7 threshold. The full log is in
[`gradient_check_log.txt`](gradient_check_log.txt). Excerpt:

```
[Pass] Layer Linear_1 (in MLP)      Analytic:  0.176362, Numerical:  0.176362, Diff: 6.34e-11
[Pass] Layer Linear_2 (in MLP)      Analytic:  0.256184, Numerical:  0.256184, Diff: 8.85e-11
...
All 22 gradient checks passed! Maximum difference: 8.85e-11 < 1e-07 ✓
```

## What the check caught during development

The first run of the loss checks crashed. A constant created by an operation
(for example `-target` inside `mse_loss`) was placed in the graph with no
gradient, and its backward closure ran on `grad = None`. The fix was to make
`backward()` skip nodes that never received a gradient. A unit test
(`test_constants_get_no_grad`) now guards this case.
