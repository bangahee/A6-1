"""
nn/module.py
============
모든 레이어와 모델의 기본 클래스입니다 (torch.nn.Module과 비슷한 개념).

Module은 다음 기능을 가집니다.
  * forward(x)를 구현
  * 함수처럼 호출 가능: layer(x) -> layer.forward(x)
  * 학습 가능한 파라미터를 자동으로 찾음 (requires_grad=True인 Tensor 속성과
    하위 모듈의 파라미터)
  * train/eval 모드 전환 (Dropout에서 중요)
"""

from core.tensor import Tensor


class Module:
    def __init__(self):
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    def _children(self):
        for value in self.__dict__.values():
            if isinstance(value, Module):
                yield value
            elif isinstance(value, (list, tuple)):
                for v in value:
                    if isinstance(v, Module):
                        yield v

    def parameters(self):
        params = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor) and value.requires_grad:
                params.append(value)
        for child in self._children():
            params.extend(child.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def train(self):
        self.training = True
        for child in self._children():
            child.train()
        return self

    def eval(self):
        self.training = False
        for child in self._children():
            child.eval()
        return self


class Sequential(Module):
    """레이어를 순서대로 연결합니다: Sequential(Linear(2, 8), ReLU(), Linear(8, 1))"""

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)
