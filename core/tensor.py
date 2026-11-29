"""
core/tensor.py
==============
프레임워크의 핵심: 자신에게 적용된 연산을 기록하고, 기울기를 자동으로 계산하는
Tensor 클래스입니다 (역방향 자동 미분, reverse-mode automatic differentiation).

핵심 개념 (공부해 볼 만한 부분)
-------------------------------
1. 동적 계산 그래프 (Dynamic Computational Graph)
   모든 연산(a + b, a @ b, a.relu(), ...)은 새로운 Tensor를 만들고, 이 Tensor는
   자신의 부모(`_prev`)와 작은 클로저 `_backward`를 기억합니다. `_backward`는
   출력의 기울기를 부모들에게 전달하는 방법을 알고 있습니다.
   그래프는 순전파가 실행되는 동안 즉석에서 만들어집니다 ("define-by-run").

2. 코드로 구현한 연쇄 법칙 (Chain Rule)
   out = f(a, b) 이고 dL/d(out) 을 이미 알고 있다면 (out.grad 에 저장됨)
       dL/da += dL/d(out) * d(out)/da
   각 `_backward` 클로저는 정확히 이 한 단계의 국소 계산을 구현합니다.
   `backward()`는 위상 정렬의 역순으로 클로저들을 호출할 뿐이므로, 각 노드는
   자신의 기울기가 완전히 계산된 뒤에 그것을 다음으로 전달합니다.

3. 기울기 누적 (+=, 절대 = 이 아님)
   두 번 사용된 텐서(예: y = x * x)는 두 경로 모두에서 기울기를 받습니다.
   그래서 모든 클로저는 `.grad`에 값을 "더합니다".

4. 역전파에서의 브로드캐스팅 (Broadcasting)
   NumPy는 (3,) 편향을 (64, 3) 행렬에 더할 수 있게 해 줍니다. 역전파 시 들어오는
   기울기의 모양은 (64, 3)이지만 편향은 숫자 3개뿐입니다. 각 편향 값은 64번
   사용되었으므로, 그 기울기는 해당 축 방향의 "합"입니다.
   `_unbroadcast`가 모든 이항 연산에서 이 합산을 수행합니다.
"""

import numpy as np

# 평가 시 그래프 생성을 생략하기 위해 `no_grad()`가 사용하는 전역 스위치
_GRAD_ENABLED = True


class no_grad:
    """컨텍스트 매니저: `with no_grad(): ...` 안에서는 그래프를 만들지 않습니다 (빠른 평가)."""

    def __enter__(self):
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False

    def __exit__(self, *exc):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev


def _unbroadcast(grad, shape):
    """NumPy 브로드캐스팅을 되돌리도록 `grad`를 `shape` 모양으로 합산합니다.

    예: 순전파에서 (64, 3) + (3,) 를 계산했다면 -> (3,) 피연산자의 기울기는
    grad.sum(axis=0). (1, 3) 피연산자라면 grad.sum(axis=0, keepdims=True).
    """
    # 1) 브로드캐스팅으로 앞쪽에 추가된 축을 제거
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2) 원래 크기가 1이었는데 늘어난 축을 합산
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _to_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor:
    """NumPy 배열 + 자동 미분에 필요한 정보.

    속성
    ----
    data : np.ndarray            실제 값 (정밀도를 위해 float64)
    grad : np.ndarray | None     dL/d(이 텐서), backward()가 채움
    requires_grad : bool         이 텐서로 기울기가 흘러야 하는지 여부
    _backward : callable         연산이 만든 국소 연쇄 법칙 단계
    _prev : tuple[Tensor]        그래프에서의 부모 텐서들
    _op : str                    이 텐서를 만든 연산 이름 (디버깅용)
    """

    def __init__(self, data, requires_grad=False, _children=(), _op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = None
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = tuple(_children)
        self._op = _op

    # ------------------------------------------------------------ 유틸리티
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
        """연산의 출력 텐서를 만들고 그래프에 연결합니다."""
        track = _GRAD_ENABLED and any(c.requires_grad for c in children)
        out = Tensor(data, requires_grad=track, _children=children if track else (), _op=op)
        return out

    @staticmethod
    def _accum(t, g):
        """텐서 `t`에 기울기 `g`를 더합니다 (연쇄 법칙의 "+=")."""
        if not t.requires_grad:
            return
        g = _unbroadcast(g, t.shape)
        if t.grad is None:
            t.grad = np.zeros_like(t.data)
        t.grad = t.grad + g

    # ------------------------------------------------------------ 역전파
    def backward(self, grad=None):
        """이 텐서에서 시작해 그래프 전체로 역전파합니다.

        스칼라 손실이면 인자 없이 `loss.backward()`를 호출합니다 (dL/dL = 1).
        스칼라가 아닌 출력이면 상위 기울기를 인자로 전달합니다.
        """
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("기울기 인자 없이 backward()를 호출하려면 출력이 스칼라여야 합니다")
            grad = np.ones_like(self.data)

        # 위상 정렬 (깊은 그래프에서도 재귀 한도에 걸리지 않도록 반복문 DFS 사용)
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
        # 출력에서 입력 방향으로 진행: 각 노드의 기울기는 자신의 _backward가
        # 실행되기 전에 이미 완전히 계산되어 있음
        for node in reversed(topo):
            # 상수(requires_grad=False)도 그래프에 들어 있을 수 있음 (예: 손실 함수 안의
            # `-target`). 이런 노드는 기울기를 받지 않으므로 전달할 것이 없음
            if node.grad is not None and node.requires_grad:
                node._backward()

    # ------------------------------------------------------------ 사칙연산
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
        assert isinstance(p, (int, float)), "스칼라 거듭제곱만 지원합니다"
        out = self._make(self.data ** p, (self,), f"pow{p}")

        def _backward():
            # d(x^p)/dx = p * x^(p-1)
            Tensor._accum(self, out.grad * p * self.data ** (p - 1))

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = _to_tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("행렬 곱은 2차원 이상의 텐서가 필요합니다")
        out = self._make(self.data @ other.data, (self, other), "matmul")

        def _backward():
            # C = A @ B   ->   dA = dC @ B^T ,  dB = A^T @ dC
            # 모양: (n,k) = (n,m) @ (m,k)^T  그리고  (m,k) = (n,m)^T @ (n,k)
            g = out.grad
            Tensor._accum(self, g @ np.swapaxes(other.data, -1, -2))
            Tensor._accum(other, np.swapaxes(self.data, -1, -2) @ g)

        out._backward = _backward
        return out

    def matmul(self, other):
        return self @ other

    # ------------------------------------------------------------ 축소 연산
    def sum(self, axis=None, keepdims=False):
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            # 모든 입력 원소가 가중치 1로 기여했으므로, 기울기는 상위 기울기를
            # 입력 모양으로 복사(브로드캐스트)한 것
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

    # ------------------------------------------------------------ 모양 변환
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

    # ------------------------------------------------------------ 원소별 연산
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
        """값을 범위 안으로 자릅니다. 잘리지 "않은" 위치로만 기울기가 흐릅니다."""
        out = self._make(np.clip(self.data, lo, hi), (self,), "clip")

        def _backward():
            mask = (self.data >= lo) & (self.data <= hi)
            Tensor._accum(self, out.grad * mask)

        out._backward = _backward
        return out

    # ------------------------------------------------------------ 활성화 함수
    def relu(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            # x > 0 이면 미분값 1, 아니면 0
            Tensor._accum(self, out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def sigmoid(self):
        # 수치적으로 안정적인 형태: sigmoid(x) = exp(-log(1 + exp(-x)))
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
        # 수치 안정성을 위해 최댓값을 뺌 (결과는 변하지 않음)
        z = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)
        out = self._make(s, (self,), "softmax")

        def _backward():
            # softmax의 야코비안-벡터 곱:  dx = s * (g - sum(g * s))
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
