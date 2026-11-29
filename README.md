# Mini Deep Learning Framework (NumPy only)

A small deep learning framework built from scratch with **only NumPy**: a
`Tensor` with reverse-mode automatic differentiation, layers, weight
initializers, SGD/Adam optimizers, and a hand-written data pipeline. Its
correctness is **proven with gradient checking**, and it is used to study how
**weight initialization** decides whether a network trains at all.

The project follows three stages, **build → verify → experiment**:

1. **Build** the Tensor and autograd engine, then layers and optimizers on top of it.
2. **Verify** every gradient against numerical differentiation (all 22 checks < 1e-7).
3. **Experiment** with Zero, Random, and He (plus Xavier) initialization to reproduce and explain training failures.

## Results at a glance

| Check | Requirement | Result |
|---|---|---|
| Gradient check (`gradient_check.py`) | every layer < 1e-7 relative error | ✅ 22/22 passed, max **8.85e-11** |
| XOR, He init (`train_xor.py`) | loss < 0.1 or acc ≥ 95% within 100 epochs | ✅ loss **0.0030**, acc **100%** at epoch 100 |
| Zero init failure (`experiment_init.py`) | no loss decrease after 50 epochs | ✅ stuck at **0.6931** (= ln 2) |
| MNIST (`train_mnist.py`) | ≥ 80% test accuracy after 1 epoch | ✅ **95.59%** |
| Init comparison figure | in `figures/` | ✅ `figures/init_comparison.png` |

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/bangahee/mini-dl-framework.git
cd mini-dl-framework
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, matplotlib
```

## How to run (recommended order)

```bash
# 0. Unit tests for the engine (broadcasting, accumulation, dropout, ...)
python -m unittest discover tests -v

# 1. VERIFY: gradient checking (writes reports/gradient_check_log.txt)
python gradient_check.py

# 2. XOR with He init (try --init zero to see the failure)
python train_xor.py
python train_xor.py --init zero

# 3. EXPERIMENT: initialization comparison (writes figures/ and reports/)
python experiment_init.py

# 4. MNIST: downloads and parses the raw IDX files on first run (~11 MB)
python train_mnist.py

# 5. BONUS: Dropout and L2 regularization on a small training set
python bonus_regularization.py
```

Approximate run times on a laptop CPU: gradient check and XOR take about 1 s
each, the init experiment about 20 s, MNIST (1 epoch) about 5 s, and the bonus
about 2 min.

## Project structure

```
mini-dl-framework/
├── core/
│   └── tensor.py          # Tensor + autograd engine (the heart of the project)
├── nn/
│   ├── module.py          # Module base class, Sequential
│   ├── layers.py          # Linear, ReLU, Sigmoid, Softmax (+ Tanh, LeakyReLU, ELU, Dropout)
│   ├── init.py            # Zero / Random / He / Xavier initializers
│   └── losses.py          # MSE, binary cross-entropy, cross-entropy
├── optim/
│   ├── optimizer.py       # base class + L2 weight decay
│   ├── sgd.py             # SGD (optional momentum)
│   └── adam.py            # Adam
├── data/
│   ├── dataloader.py      # hand-written mini-batch loader
│   └── mnist.py           # MNIST download + raw IDX (ubyte) parser
├── tests/test_tensor.py   # unit tests
├── gradient_check.py      # verification script
├── train_xor.py           # XOR training
├── train_mnist.py         # MNIST training
├── experiment_init.py     # initialization experiments + figures
├── bonus_regularization.py
├── figures/               # generated plots
└── reports/               # VERIFICATION_REPORT.md, EXPERIMENT_REPORT.md, run logs
```

### Module dependencies

```
            core  (Tensor, autograd)          ← depends only on NumPy
           ↗    ↖
         nn      optim                        ← nn builds layers from Tensor ops;
          ↑        ↑                            optim reads .grad and updates .data
          └── scripts ──┘   data (NumPy only, independent of core)
```

* **core** knows nothing about layers or training. It only records operations and applies the chain rule.
* **nn** never writes gradient code by hand. Every layer is a composition of Tensor operations, so its backward pass comes from `core` automatically.
* **optim** works on any list of Tensors: it reads `p.grad` and updates `p.data`.
* **data** produces plain NumPy arrays and is independent of the rest.

## How the autograd engine works

Every operation creates a new `Tensor` that stores its parents (`_prev`) and a
closure `_backward` implementing one local chain-rule step. For example, for
multiplication:

```python
out = Tensor(a.data * b.data)
def _backward():
    a.grad += out.grad * b.data     # ∂(ab)/∂a = b
    b.grad += out.grad * a.data     # ∂(ab)/∂b = a
```

`loss.backward()` sorts the graph topologically and calls the closures from the
loss back to the inputs, so each node's gradient is complete before it is
passed on. Three details matter:

* **Accumulation (`+=`).** A tensor used twice (e.g. `x * x`) receives gradient from both uses.
* **Broadcasting.** In `x @ W + b`, the bias of shape `(n_out,)` is broadcast to `(batch, n_out)`. In backward, its gradient is summed over the batch axis (`_unbroadcast`), because each bias value was used `batch` times.
* **Numerical stability.** Softmax subtracts the row maximum, cross-entropy uses `log_softmax`, and sigmoid uses a `logaddexp` formulation.

## Usage examples

### Tensor → operations → backward

```python
from core import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
W = Tensor([[0.5], [1.0]], requires_grad=True)
b = Tensor([0.1], requires_grad=True)

y = (x @ W + b).relu()     # forward pass builds the graph
loss = (y ** 2).mean()
loss.backward()            # backward pass fills .grad

print(loss.item())   # 19.06       y = [2.6, 5.6], loss = (2.6² + 5.6²) / 2
print(W.grad)        # [[19.4] [27.6]]   = xᵀ · ∂L/∂y,  with ∂L/∂y = y
print(b.grad)        # [8.2]       bias was broadcast over 2 rows -> gradients summed
```

### Building and training a model

```python
import numpy as np
from core import Tensor
from nn import Sequential, Linear, ReLU, Sigmoid, binary_cross_entropy
from optim import Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)

model = Sequential(Linear(2, 16, init="he"), ReLU(), Linear(16, 1, init="he"), Sigmoid())
opt = Adam(model.parameters(), lr=0.05)

for epoch in range(100):
    opt.zero_grad()
    loss = binary_cross_entropy(model(Tensor(X)), Y)
    loss.backward()
    opt.step()
print(loss.item())   # well below 0.1 (exact value depends on the random init)
```

### Other modules

```python
from nn import Linear, Softmax, Dropout, cross_entropy
from optim import SGD
from data import DataLoader, load_mnist

layer = Linear(784, 128, init="xavier")         # "zero" | "random" | "he" | "xavier"
probs = Softmax()(logits)                        # for inference; use cross_entropy(logits, y) for training
drop = Dropout(p=0.5); model.eval()              # eval() switches Dropout off
opt = SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-3)   # L2 regularization

X_train, y_train, X_test, y_test = load_mnist()  # downloads + parses raw IDX files
for xb, yb in DataLoader(X_train, y_train, batch_size=64, shuffle=True):
    ...
```

## Experiment results summary

**Gradient check.** All 22 checks pass, covering operations with broadcasting,
every layer, every loss, and full networks. The maximum relative error is
8.85e-11. See [`reports/VERIFICATION_REPORT.md`](reports/VERIFICATION_REPORT.md).

**Initialization.** See [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md) for the full analysis.

![Initialization comparison](figures/init_comparison.png)

| Initialization (XOR 2-16-1, mean of 5 seeds) | Epoch 5 | Epoch 50 | Epoch 100 | Converged? |
|---|---|---|---|---|
| Zero | 0.6931 | 0.6931 | 0.6931 | No (stuck) |
| Random N(0,1) | 0.5925 | 0.0663 | 0.0134 | Yes (epoch 41) |
| He | 0.5960 | 0.0404 | 0.0092 | Yes (epoch 35) |

* **Zero:** every neuron is identical and all gradients are exactly 0 (symmetry problem). The output is always 0.5, so the loss stays at ln 2.
* **Random N(0,1):** works in this tiny network, because for 2 inputs He's std √(2/2) is also 1. In a deeper 4×64 network it **explodes**: activations reach about 10¹⁰ by layer 10, the sigmoid saturates, and the loss stays stuck near 5.6 (`figures/init_comparison_deep.png`).
* **He:** keeps activation and gradient variance stable through ReLU layers. It converged fastest and most reliably in every experiment.

**Bonus.** Dropout raised test accuracy on a 1,000-image subset from 88.8% to
90.7%, and L2 lowered test loss by about 30% (`figures/bonus_regularization.png`).

## Constraints followed

* Only NumPy is used for the implementation. PyTorch and TensorFlow were not used.
* The data loader is hand-written. MNIST IDX files are parsed byte by byte with `struct` and `np.frombuffer`, and only `urllib` and `gzip` are used for downloading.
