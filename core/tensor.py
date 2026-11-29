"""
core/tensor.py
==============
The heart of the framework: a Tensor that records the operations applied to it
and can compute gradients automatically (reverse-mode automatic differentiation).

KEY IDEAS (worth studying)
--------------------------
1. Dynamic computational graph
   Every operation (a + b, a @ b, a.relu(), ...) creates a NEW Tensor that
   remembers its parents (`_prev`) and a small closure `_backward` that knows
   how to push the gradient from the output back to those parents.
   The graph is built on the fly while the forward pass runs ("define-by-run").

2. Chain rule in code
   If  out = f(a, b)  and we already know dL/d(out) (stored in out.grad), then
       dL/da += dL/d(out) * d(out)/da
   Each `_backward` closure implements exactly this one local step.
   `backward()` just calls the closures in reverse topological order, so every
   node has its full gradient before it passes it on.

3. Gradient ACCUMULATION (+=, never =)
   A tensor used twice (e.g. y = x * x) receives gradient from both uses.
   That is why every closure ADDS into `.grad`.

4. Broadcasting in backward
   NumPy lets you add a (3,) bias to a (64, 3) matrix. In the backward pass the
   incoming gradient has shape (64, 3), but the bias only has 3 numbers. Each
   bias value was used 64 times, so its gradient is the SUM over that axis.
   `_unbroadcast` performs this reduction for every binary operation.
"""

import numpy as np

# Global switch used by `no_grad()` to skip graph building during evaluation.
_GRAD_ENABLED = True


class no_grad:
    """Context manager: `with no_grad(): ...` builds no graph (faster eval)."""

    def __enter__(self):
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False

    def __exit__(self, *exc):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev


def _unbroadcast(grad, shape):
    """Sum `grad` down to `shape`, undoing NumPy broadcasting.

    Example: forward did (64, 3) + (3,)  ->  grad for the (3,) operand is
    grad.sum(axis=0). For a (1, 3) operand it is grad.sum(axis=0, keepdims=True).
    """
    # 1) Remove leading axes that broadcasting added.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2) Sum over axes where the original size was 1 but got stretched.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _to_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor:
    """A NumPy array plus the bookkeeping needed for automatic differentiation.

    Attributes
    ----------
    data : np.ndarray            the actual values (float64 for precision)
    grad : np.ndarray | None     dL/d(this tensor), filled in by backward()
    requires_grad : bool         whether gradients should flow into this tensor
    _backward : callable         local chain-rule step created by the op
    _prev : tuple[Tensor]        parent tensors in the graph
    _op : str                    name of the op that created it (for debugging)
    """

    def __init__(self, data, requires_grad=False, _children=(), _op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = None
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = tuple(_children)
        self._op = _op

    # ------------------------------------------------------------------ utils
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def numpy(self):
        return self.data

    def item(self):
        return float(self.data)

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad}, op='{self._op}')"

    def _make(self, data, children, op):
        """Create the output tensor of an operation and link it into the graph."""
        track = _GRAD_ENABLED and any(c.requires_grad for c in children)
        out = Tensor(data, requires_grad=track, _children=children if track else (), _op=op)
        return out

    @staticmethod
    def _accum(t, g):
        """Add gradient `g` into tensor `t` (the "+=" of the chain rule)."""
        if not t.requires_grad:
            return
        g = _unbroadcast(g, t.shape)
        if t.grad is None:
            t.grad = np.zeros_like(t.data)
        t.grad = t.grad + g

    # ------------------------------------------------------------- backward
    def backward(self, grad=None):
        """Backpropagate from this tensor through the whole graph.

        For a scalar loss, call `loss.backward()` with no argument
        (dL/dL = 1). For non-scalar outputs, pass the upstream gradient.
        """
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("backward() without a gradient needs a scalar output")
            grad = np.ones_like(self.data)

        # Topological order (iterative DFS so deep graphs don't hit recursion limits).
        topo, visited, stack = [], set(), [(self, False)]
        while stack:
            node, processed = stack.pop()
            if processed:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._prev:
                if id(parent) not in visited:
                    stack.append((parent, False))

        self.grad = np.asarray(grad, dtype=np.float64) if self.grad is None else self.grad + grad
        # Walk from the output back to the inputs: each node's gradient is
        # complete before its own _backward runs.
        for node in reversed(topo):
            # Constants (requires_grad=False) can sit in the graph, e.g. `-target`
            # in a loss. They never receive a gradient, so there is nothing to push.
            if node.grad is not None and node.requires_grad:
                node._backward()

    # ------------------------------------------------------ arithmetic ops
    def __add__(self, other):
        other = _to_tensor(other)
        out = self._make(self.data + other.data, (self, other), "add")

        def _backward():
            # d(a+b)/da = 1, d(a+b)/db = 1
            Tensor._accum(self, out.grad)
            Tensor._accum(other, out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _to_tensor(other)
        out = self._make(self.data * other.data, (self, other), "mul")

        def _backward():
            # d(a*b)/da = b, d(a*b)/db = a
            Tensor._accum(self, out.grad * other.data)
            Tensor._accum(other, out.grad * self.data)

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = _to_tensor(other)
        out = self._make(self.data / other.data, (self, other), "div")

        def _backward():
            # d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
            Tensor._accum(self, out.grad / other.data)
            Tensor._accum(other, -out.grad * self.data / (other.data ** 2))

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-_to_tensor(other))

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return _to_tensor(other) - self

    def __rtruediv__(self, other):
        return _to_tensor(other) / self

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "only scalar powers are supported"
        out = self._make(self.data ** p, (self,), f"pow{p}")

        def _backward():
            # d(x^p)/dx = p * x^(p-1)
            Tensor._accum(self, out.grad * p * self.data ** (p - 1))

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = _to_tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("matmul expects tensors with at least 2 dimensions")
        out = self._make(self.data @ other.data, (self, other), "matmul")

        def _backward():
            # C = A @ B   ->   dA = dC @ B^T ,  dB = A^T @ dC
            # Shapes: (n,k) = (n,m) @ (m,k)^T  and  (m,k) = (n,m)^T @ (n,k)
            g = out.grad
            Tensor._accum(self, g @ np.swapaxes(other.data, -1, -2))
            Tensor._accum(other, np.swapaxes(self.data, -1, -2) @ g)

        out._backward = _backward
        return out

    def matmul(self, other):
        return self @ other

    # ------------------------------------------------------ reductions
    def sum(self, axis=None, keepdims=False):
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            # Every input element contributed with weight 1, so the gradient is
            # the upstream gradient copied (broadcast) back to the input shape.
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            Tensor._accum(self, np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod(
            [self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) / float(n)

    # ------------------------------------------------------ shape ops
    def reshape(self, *shape):
        out = self._make(self.data.reshape(*shape), (self,), "reshape")

        def _backward():
            Tensor._accum(self, out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    @property
    def T(self):
        out = self._make(self.data.T, (self,), "transpose")

        def _backward():
            Tensor._accum(self, out.grad.T)

        out._backward = _backward
        return out

    # ------------------------------------------------------ elementwise math
    def exp(self):
        e = np.exp(self.data)
        out = self._make(e, (self,), "exp")

        def _backward():
            Tensor._accum(self, out.grad * e)  # d(e^x)/dx = e^x

        out._backward = _backward
        return out

    def log(self):
        out = self._make(np.log(self.data), (self,), "log")

        def _backward():
            Tensor._accum(self, out.grad / self.data)  # d(ln x)/dx = 1/x

        out._backward = _backward
        return out

    def clip(self, lo, hi):
        """Clamp values; gradient flows only where the value was NOT clamped."""
        out = self._make(np.clip(self.data, lo, hi), (self,), "clip")

        def _backward():
            mask = (self.data >= lo) & (self.data <= hi)
            Tensor._accum(self, out.grad * mask)

        out._backward = _backward
        return out

    # ------------------------------------------------------ activations
    def relu(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            # derivative is 1 where x > 0, else 0
            Tensor._accum(self, out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def sigmoid(self):
        # Numerically stable: sigmoid(x) = exp(-log(1 + exp(-x)))
        s = np.exp(-np.logaddexp(0.0, -self.data))
        out = self._make(s, (self,), "sigmoid")

        def _backward():
            Tensor._accum(self, out.grad * s * (1.0 - s))  # s * (1 - s)

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def _backward():
            Tensor._accum(self, out.grad * (1.0 - t ** 2))  # 1 - tanh^2

        out._backward = _backward
        return out

    def leaky_relu(self, alpha=0.01):
        out = self._make(np.where(self.data > 0, self.data, alpha * self.data), (self,), "leaky_relu")

        def _backward():
            Tensor._accum(self, out.grad * np.where(self.data > 0, 1.0, alpha))

        out._backward = _backward
        return out

    def elu(self, alpha=1.0):
        neg = alpha * (np.exp(np.minimum(self.data, 0.0)) - 1.0)
        y = np.where(self.data > 0, self.data, neg)
        out = self._make(y, (self,), "elu")

        def _backward():
            # x > 0 : 1        x <= 0 : alpha * e^x  ( = y + alpha )
            Tensor._accum(self, out.grad * np.where(self.data > 0, 1.0, neg + alpha))

        out._backward = _backward
        return out

    def softmax(self, axis=-1):
        # Subtract the max for numerical stability (does not change the result).
        z = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)
        out = self._make(s, (self,), "softmax")

        def _backward():
            # Jacobian-vector product of softmax:  dx = s * (g - sum(g * s))
            g = out.grad
            Tensor._accum(self, s * (g - (g * s).sum(axis=axis, keepdims=True)))

        out._backward = _backward
        return out

    def log_softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
        y = z - lse
        out = self._make(y, (self,), "log_softmax")

        def _backward():
            # dx = g - softmax(x) * sum(g)
            g = out.grad
            s = np.exp(y)
            Tensor._accum(self, g - s * g.sum(axis=axis, keepdims=True))

        out._backward = _backward
        return out
