"""
엔진에서 가장 까다로운 부분에 대한 단위 테스트입니다.
실행 방법:  python -m unittest discover tests -v
"""

import unittest

import numpy as np

from core import Tensor, no_grad
from data import DataLoader
from nn import Dropout, Linear
from nn.init import he_normal, xavier_normal, zeros


class TestAutograd(unittest.TestCase):
    def test_chain_rule_scalar(self):
        # f = (x*y + x)^2  ->  df/dx = 2(xy+x)(y+1),  df/dy = 2(xy+x)x
        x, y = Tensor(3.0, requires_grad=True), Tensor(-2.0, requires_grad=True)
        f = (x * y + x) ** 2
        f.backward()
        self.assertAlmostEqual(x.grad.item(), 2 * (-6 + 3) * (-2 + 1))
        self.assertAlmostEqual(y.grad.item(), 2 * (-6 + 3) * 3)

    def test_gradient_accumulates_when_reused(self):
        x = Tensor(4.0, requires_grad=True)
        (x * x).backward()  # d(x^2)/dx = 2x = 8, x가 두 번 사용된 것에서 누적
        self.assertAlmostEqual(x.grad.item(), 8.0)

    def test_broadcast_bias_gradient_is_summed(self):
        x = Tensor(np.ones((5, 3)))
        b = Tensor(np.zeros(3), requires_grad=True)
        (x + b).sum().backward()
        np.testing.assert_allclose(b.grad, [5.0, 5.0, 5.0])  # 각 값이 5번씩 사용됨

    def test_broadcast_over_multiple_axes(self):
        # (2,1,3) * (4,1) -> (2,4,3): a는 1번 축으로, b는 0번(추가된) 축과 2번 축으로 늘어남
        a = Tensor(np.arange(6.0).reshape(2, 1, 3), requires_grad=True)
        b = Tensor(np.arange(4.0).reshape(4, 1), requires_grad=True)
        s = Tensor(2.0, requires_grad=True)                   # 스칼라: 모든 축으로 브로드캐스트
        out = a * b + s
        self.assertEqual(out.shape, (2, 4, 3))
        out.sum().backward()
        # d/da = b를 늘어난 1번 축(크기 4)으로 합산 -> 모든 원소가 0+1+2+3 = 6
        np.testing.assert_allclose(a.grad, np.full((2, 1, 3), 6.0))
        # d/db = a를 추가된 0번 축(크기 2)과 2번 축(크기 3)으로 합산 -> 0+1+...+5 = 15
        np.testing.assert_allclose(b.grad, np.full((4, 1), 15.0))
        # d/ds = 출력 원소 개수 2*4*3 = 24
        self.assertAlmostEqual(s.grad.item(), 24.0)

    def test_matmul_shapes(self):
        A = Tensor(np.random.randn(4, 3), requires_grad=True)
        B = Tensor(np.random.randn(3, 2), requires_grad=True)
        (A @ B).sum().backward()
        self.assertEqual(A.grad.shape, (4, 3))
        self.assertEqual(B.grad.shape, (3, 2))

    def test_no_grad_builds_no_graph(self):
        x = Tensor(1.0, requires_grad=True)
        with no_grad():
            y = x * 2
        self.assertFalse(y.requires_grad)
        self.assertEqual(y._prev, ())

    def test_constants_get_no_grad(self):
        x = Tensor(2.0, requires_grad=True)
        c = Tensor(5.0)
        (x * c - c).backward()
        self.assertIsNone(c.grad)


class TestLayers(unittest.TestCase):
    def test_init_statistics(self):
        rng = np.random.default_rng(0)
        self.assertTrue(np.all(zeros(100, 100) == 0))
        self.assertAlmostEqual(he_normal(1000, 500, rng).std(), np.sqrt(2 / 1000), places=3)
        self.assertAlmostEqual(xavier_normal(1000, 500, rng).std(), np.sqrt(2 / 1500), places=3)

    def test_linear_parameters(self):
        lin = Linear(4, 3)
        self.assertEqual(len(lin.parameters()), 2)
        self.assertEqual(lin(Tensor(np.ones((7, 4)))).shape, (7, 3))

    def test_dropout_train_vs_eval(self):
        d = Dropout(0.5, rng=np.random.default_rng(0))
        x = Tensor(np.ones((1000, 100)))
        out = d(x).data
        self.assertTrue(np.isin(out, [0.0, 2.0]).all())  # inverted 스케일링 1/(1-p)
        self.assertAlmostEqual(out.mean(), 1.0, places=1)  # 기댓값 유지
        d.eval()
        np.testing.assert_array_equal(d(x).data, x.data)  # 테스트 시에는 항등 함수


class TestDataLoader(unittest.TestCase):
    def test_covers_all_samples(self):
        X, y = np.arange(10).reshape(10, 1), np.arange(10)
        seen = np.concatenate([yb for _, yb in DataLoader(X, y, batch_size=3)])
        self.assertEqual(sorted(seen.tolist()), list(range(10)))


if __name__ == "__main__":
    unittest.main()
