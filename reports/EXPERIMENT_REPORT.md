# Experiment Report — Weight Initialization

All curves are the **mean over 5 random seeds**, and the shaded areas show min/max.
Reproduce everything with `python experiment_init.py`. The raw output is in
[`init_experiment_log.txt`](init_experiment_log.txt).

## A) Required comparison: the mission's XOR network

Network `2 → 16 → 1` (ReLU hidden, Sigmoid output), BCE loss, Adam lr 0.05, full batch, 100 epochs.

![init comparison](../figures/init_comparison.png)

| Initialization | Epoch 5 Loss | Epoch 50 Loss | Epoch 100 Loss | Converged? |
|---|---|---|---|---|
| Zero | 0.6931 | 0.6931 | 0.6931 | **No (stuck)** |
| Random N(0,1) | 0.5925 | 0.0663 | 0.0134 | Yes (loss < 0.1 at epoch 41) |
| He | 0.5960 | 0.0404 | 0.0092 | **Yes (loss < 0.1 at epoch 35)** |
| Xavier (optional) | 0.6347 | 0.0191 | 0.0046 | Yes (loss < 0.1 at epoch 32) |

**Zero Init fails exactly as theory predicts.** With every weight equal to 0:

* every hidden pre-activation is 0, so ReLU outputs 0, the network outputs sigmoid(0) = 0.5 for every input, and the loss is −ln 0.5 = **ln 2 = 0.6931**;
* the gradient for the output weights is `hᵀ(p − y)` with h = 0, so it is 0. The gradient flowing into the hidden layer is multiplied by W₂ = 0, so it is also 0. On balanced XOR, the output bias gradient `mean(p − y) = 0.5 − 0.5` is 0 too.

Nothing ever moves, and the loss is identical at epoch 1, 50, and 100 (**the failure
criterion is reproduced**). Even without ReLU's zero gradient, identical neurons
would receive identical updates and stay identical forever. This is the
**symmetry problem**: random initialization exists to break it.

**Random vs He looks close here, and that is expected.** He's standard deviation
is √(2 / n_in). The first layer has only 2 inputs, so He gives √(2/2) = **1**,
the same as N(0,1). The networks differ only in the second layer, and the gap
is small. Random is still the least stable: its band is the widest, and its
mean loss at epoch 1 is the highest, because some seeds start with large,
saturated outputs. He converges faster on average (epoch 35 vs 41) and reaches
the **mission target of loss < 0.1 within 100 epochs on every seed**.

## B) A deeper network makes the difference obvious

Network `2 → 64 → 64 → 64 → 64 → 1` (ReLU), SGD lr 0.1, 100 epochs.

![deep init comparison](../figures/init_comparison_deep.png)

| Initialization | Epoch 5 Loss | Epoch 50 Loss | Epoch 100 Loss | Converged? |
|---|---|---|---|---|
| Zero | 0.6931 | 0.6931 | 0.6931 | No (stuck) |
| Random N(0,1) | 5.6934 | 5.6419 | 5.6090 | **No (exploded / saturated)** |
| He | 0.3550 | 0.0573 | 0.0148 | **Yes (loss < 0.1 at epoch 33)** |
| Xavier (optional) | 0.6730 | 0.4741 | 0.1099 | No (slow) |

With 64 inputs per layer, N(0,1) is about √(64/2) ≈ 5.7× too large *per layer*.
Activations grow layer after layer, the final logit becomes huge, the sigmoid
saturates at 0 or 1, and confident wrong predictions give a loss of about 5.6.
In saturation, the sigmoid's gradient is about 0, so training cannot recover.
Xavier is designed for symmetric activations. Under ReLU, which zeroes half
the signal, it shrinks the signal at each layer and learns slowly. He corrects
for exactly that factor of 2.

## C) Why: activation and gradient scale per layer

A 10-layer, 256-wide ReLU network at initialization (no training):

![activation and gradient stats](../figures/activation_gradient_stats.png)

| Initialization | activation std, layer 1 | activation std, layer 10 | weight-grad std, layer 1 | weight-grad std, layer 10 |
|---|---|---|---|---|
| Random N(0,1) | 9.31 | **3.8 × 10¹⁰** | 1.1 × 10⁸ | 1.2 × 10⁸ |
| Xavier | 0.582 | **0.035** | 0.0016 | 0.0018 |
| He | 0.823 | **1.11** | 0.036 | 0.041 |
| Zero | 0 | 0 | 0 | 0 |

* **Random N(0,1): exploding.** Each layer multiplies the scale by about √(256/2) ≈ 11, and the gradients are equally huge. One SGD step would destroy the weights.
* **Xavier under ReLU: vanishing.** The signal shrinks by roughly 1/√2 per layer, so deep layers see almost nothing and gradients are tiny.
* **He: stable.** Activation and gradient scales stay roughly constant from layer 1 to layer 10. This is what "variance-preserving initialization" means.
* **Zero: dead.** Everything is exactly 0.

## Conclusion

Zero Initialization fails because of **symmetry**. All neurons compute and
learn the same thing, and with ReLU the gradient is exactly zero, so the loss
stays at ln 2 = 0.6931. Random N(0,1) breaks symmetry but ignores layer width.
In a 2-input network this is harmless, but in a realistic network the variance
compounds layer by layer into **exploding activations and gradients**, sigmoid
saturation, and a stuck loss. He Initialization scales the variance by 2/n_in,
which compensates for ReLU discarding half the signal. It keeps activations
and gradients at a stable scale through depth, and it gave the fastest, most
reliable convergence in both experiments.

## Bonus: regularization

Run `python bonus_regularization.py`. This trains on only 1,000 MNIST images
with a 784-512-512-10 network for 60 epochs using SGD with momentum, so every
model reaches 100% training accuracy.

![regularization](../figures/bonus_regularization.png)

| Setting | Train acc | Test acc | Test loss |
|---|---|---|---|
| Baseline | 100% | 88.83% | 0.516 |
| Dropout 0.5 | 100% | **90.66%** | 0.520 |
| L2, wd = 5e-3 | 100% | 89.03% | **0.361** |
| Dropout 0.5 + L2 1e-3 | 100% | **90.65%** | **0.367** |

Dropout improves test accuracy by about 1.8 points: it stops units from
co-adapting, which acts like training an ensemble. L2 barely changes accuracy
but lowers test loss by about 30%. Smaller weights give less extreme logits, so
the model is less *confidently wrong* on unseen images. Combining both gets
both benefits. These runs used SGD on purpose. Adding λW to the gradient
interacts poorly with Adam's per-parameter scaling, which is why AdamW
decouples weight decay. A first attempt with Adam showed no measurable
regularization effect.
