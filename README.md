# 미니 딥러닝 프레임워크 (NumPy 전용)

**NumPy만으로** 처음부터 직접 구현한 소형 딥러닝 프레임워크입니다. 역방향 자동 미분(reverse-mode AutoGrad)을 지원하는 `Tensor`, 레이어, 가중치 초기화 함수, SGD/Adam 옵티마이저, 직접 작성한 데이터 파이프라인으로 구성되어 있습니다. 구현의 정확성은 **기울기 검증(Gradient Checking)으로 증명**했으며, 이 프레임워크를 이용해 **가중치 초기화**가 학습의 성패를 어떻게 좌우하는지 실험했습니다.

프로젝트는 **구현 → 검증 → 실험**의 3단계로 진행됩니다.

1. **구현**: Tensor와 자동 미분 엔진을 만들고, 그 위에 레이어와 옵티마이저를 구현합니다.
2. **검증**: 모든 기울기를 수치 미분과 비교합니다 (22개 검사 모두 < 1e-7).
3. **실험**: Zero, Random, He (및 Xavier) 초기화를 비교하여 학습 실패를 재현하고 원인을 분석합니다.

## 결과 요약

| 검증 항목 | 기준 | 결과 |
|---|---|---|
| 기울기 검증 (`gradient_check.py`) | 모든 레이어 상대 오차 < 1e-7 | ✅ 22/22 통과, 최대 **8.85e-11** |
| XOR, He 초기화 (`train_xor.py`) | 100 Epoch 내 Loss < 0.1 또는 정확도 ≥ 95% | ✅ 100 Epoch에서 Loss **0.0030**, 정확도 **100%** |
| Zero 초기화 실패 재현 (`experiment_init.py`) | 50 Epoch 후 Loss 감소 없음 | ✅ **0.6931** (= ln 2)에서 정체 |
| MNIST (`train_mnist.py`) | 1 Epoch 후 테스트 정확도 ≥ 80% | ✅ **95.59%** |
| 초기화 비교 그래프 | `figures/` 폴더에 존재 | ✅ `figures/init_comparison.png` |

## 설치 방법

Python 3.10 이상이 필요합니다.

```bash
git clone https://github.com/bangahee/A6-1.git
cd A6-1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, matplotlib
```

## 실행 방법 (권장 순서)

```bash
# 0. 엔진 단위 테스트 (브로드캐스팅, 기울기 누적, Dropout 등)
python -m unittest discover tests -v

# 1. 검증: 기울기 검증 (reports/gradient_check_log.txt 생성)
python gradient_check.py

# 2. He 초기화로 XOR 학습
python train_xor.py

# 2-1. Zero 초기화 실패 재현 (최소 명령어: 50 에폭 후에도 Loss 0.6931 유지)
python train_xor.py --init zero --epochs 50

# 3. 실험: 초기화 방식 비교 (figures/ 와 reports/ 에 결과 저장)
python experiment_init.py

# 4. MNIST: 첫 실행 시 원본 IDX 파일을 다운로드하고 직접 파싱 (~11 MB)
python train_mnist.py

# 5. 보너스: 작은 학습 데이터에서의 Dropout 및 L2 정규화
python bonus_regularization.py
```

노트북 CPU 기준 대략적인 실행 시간은 기울기 검증과 XOR이 각각 약 1초, 초기화 실험이 약 20초, MNIST(1 Epoch)가 약 5초, 보너스 실험이 약 2분입니다.

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `gradient_check.py` | `reports/gradient_check_log.txt` |
| `train_xor.py` | 터미널 출력 (저장하려면 `python train_xor.py > reports/xor_log.txt`) |
| `train_mnist.py` | 터미널 출력 (저장하려면 `python train_mnist.py > reports/mnist_log.txt`) |
| `experiment_init.py` | `figures/init_comparison.png`, `figures/init_comparison_deep.png`, `figures/activation_gradient_stats.png`, `reports/init_experiment_log.txt`, `reports/init_experiment_curves.json` |
| `bonus_regularization.py` | `figures/bonus_regularization.png` |

`gradient_check.py`는 학습과 분리된 검증 스크립트입니다. 레이어나 연산을 새로 추가하거나 `core/tensor.py`의 역전파 코드를 수정한 뒤, 학습을 돌리기 **전에** 실행하여 기울기가 올바른지 먼저 확인합니다. 수치 미분은 파라미터 원소 하나마다 순전파를 2번(f(x+ε), f(x−ε)) 실행해야 하므로, 파라미터가 P개이면 순전파 2P번이 필요합니다(MNIST 모델 기준 한 스텝에 약 20만 번). 그래서 학습에는 역전파를 사용하고, 수치 미분은 작은 텐서로 정확성을 확인하는 데에만 사용합니다. 자세한 내용은 [`reports/VERIFICATION_REPORT.md`](reports/VERIFICATION_REPORT.md)를 참고하세요.

## 재현성 (Seed)

모든 무작위성(가중치 초기화, 데이터 셔플, Dropout 마스크, 검증용 무작위 입력)은 NumPy의 `np.random.default_rng(seed)` 하나로 생성되며, 전역 난수 상태는 사용하지 않습니다. 따라서 **같은 시드로 실행하면 항상 같은 결과**가 나옵니다. 모든 스크립트는 `--seed` 옵션을 지원하며, 옵션을 생략하면 아래 기본 시드가 사용됩니다. 이 README와 리포트의 모든 수치는 기본 시드로 얻은 결과입니다.

| 스크립트 | 기본 시드 | 시드 변경 예시 |
|---|---|---|
| `gradient_check.py` | 42 | `python gradient_check.py --seed 7` |
| `train_xor.py` | 0 | `python train_xor.py --seed 3` |
| `train_mnist.py` | 0 | `python train_mnist.py --seed 1` |
| `experiment_init.py` | 0 (시드 0~4, 5개 평균) | `python experiment_init.py --seed 10 --n-seeds 5` (시드 10~14) |
| `bonus_regularization.py` | 0 | `python bonus_regularization.py --seed 1` |

예를 들어 `python train_xor.py`와 `python train_xor.py --seed 0`은 똑같이 최종 Loss **0.0030**을 출력하고, `python train_xor.py --seed 3`은 다른 초기 가중치로 시작하여 최종 Loss **0.0203**을 출력합니다 (둘 다 기준 통과). 시드를 바꿔도 결론이 유지되는지 확인하는 것이 실험의 견고성을 보이는 좋은 방법입니다. 실행 시간을 제외한 모든 출력은 같은 시드에서 동일합니다.

## 프로젝트 구조

```
A6-1/
├── core/
│   └── tensor.py          # Tensor + 자동 미분 엔진 (프로젝트의 핵심)
├── nn/
│   ├── module.py          # Module 기본 클래스, Sequential
│   ├── layers.py          # Linear, ReLU, Sigmoid, Softmax (+ Tanh, LeakyReLU, ELU, Dropout)
│   ├── init.py            # Zero / Random / He / Xavier 초기화
│   └── losses.py          # MSE, 이진 교차 엔트로피, 교차 엔트로피
├── optim/
│   ├── optimizer.py       # 기본 클래스 + L2 가중치 감쇠
│   ├── sgd.py             # SGD (모멘텀 선택 가능)
│   └── adam.py            # Adam
├── data/
│   ├── dataloader.py      # 직접 구현한 미니배치 로더
│   └── mnist.py           # MNIST 다운로드 + 원본 IDX(ubyte) 파서
├── tests/test_tensor.py   # 단위 테스트
├── gradient_check.py      # 검증 스크립트
├── train_xor.py           # XOR 학습
├── train_mnist.py         # MNIST 학습
├── experiment_init.py     # 초기화 실험 + 그래프 생성
├── bonus_regularization.py # 보너스: 정규화 실험
├── plot_style.py          # 그래프 한글 폰트 설정
├── figures/               # 생성된 그래프
└── reports/               # 검증 리포트, 실험 리포트, 실행 로그
```

### 모듈 간 의존 관계

```
            core  (Tensor, 자동 미분)          ← NumPy에만 의존
           ↗    ↖
         nn      optim                        ← nn은 Tensor 연산으로 레이어를 구성,
          ↑        ↑                            optim은 .grad를 읽고 .data를 갱신
          └── 스크립트 ──┘   data (NumPy만 사용, core와 독립)
```

* **core**는 레이어나 학습에 대해 전혀 알지 못합니다. 연산을 기록하고 연쇄 법칙을 적용하는 역할만 합니다.
* **nn**에는 직접 작성한 기울기 코드가 없습니다. 모든 레이어는 Tensor 연산의 조합이므로 역전파는 `core`가 자동으로 처리합니다.
* **optim**은 어떤 Tensor 목록에도 동작합니다. `p.grad`를 읽어 `p.data`를 갱신할 뿐입니다.
* **data**는 순수 NumPy 배열을 만들어 내며 나머지 모듈과 독립적입니다.

## 자동 미분 엔진의 동작 원리

모든 연산은 부모 노드(`_prev`)와, 연쇄 법칙의 한 단계를 구현한 클로저 `_backward`를 저장하는 새로운 `Tensor`를 만듭니다. 예를 들어 곱셈은 다음과 같습니다.

```python
out = Tensor(a.data * b.data)
def _backward():
    a.grad += out.grad * b.data     # ∂(ab)/∂a = b
    b.grad += out.grad * a.data     # ∂(ab)/∂b = a
```

`loss.backward()`는 계산 그래프를 위상 정렬한 뒤 Loss에서 입력 방향으로 클로저를 호출합니다. 따라서 각 노드는 기울기가 완전히 계산된 후에 다음 노드로 전달합니다. 중요한 세부 사항은 세 가지입니다.

* **기울기 누적 (`+=`)**: 두 번 사용된 텐서(예: `x * x`)는 두 경로 모두에서 기울기를 받습니다.
* **브로드캐스팅**: `x @ W + b`에서 `(n_out,)` 모양의 편향은 `(batch, n_out)`으로 브로드캐스트됩니다. 각 편향 값이 `batch`번 사용되었으므로, 역전파 시 기울기를 배치 축 방향으로 합산합니다(`_unbroadcast`).
* **수치 안정성**: Softmax는 행별 최댓값을 빼고, 교차 엔트로피는 `log_softmax`를 사용하며, Sigmoid는 `logaddexp` 형태로 계산합니다.

## 사용 예시

### Tensor 생성 → 연산 → backward 호출

```python
from core import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
W = Tensor([[0.5], [1.0]], requires_grad=True)
b = Tensor([0.1], requires_grad=True)

y = (x @ W + b).relu()     # 순전파: 계산 그래프 생성
loss = (y ** 2).mean()
loss.backward()            # 역전파: .grad 채우기

print(loss.item())   # 19.06       y = [2.6, 5.6], loss = (2.6² + 5.6²) / 2
print(W.grad)        # [[19.4] [27.6]]   = xᵀ · ∂L/∂y,  ∂L/∂y = y
print(b.grad)        # [8.2]       편향이 2개 행으로 브로드캐스트됨 -> 기울기 합산
```

### 모델 구성 및 학습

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
print(loss.item())   # 0.1보다 훨씬 작음 (정확한 값은 무작위 초기화에 따라 다름)
```

### 옵티마이저: SGD와 Adam

| 옵티마이저 | 업데이트 식 | 핵심 아이디어 |
|---|---|---|
| SGD | `w ← w − lr·g` | 기울기 반대 방향으로 이동 |
| SGD + 모멘텀 | `v ← μv + g`, `w ← w − lr·v` | 이전 방향을 기억하는 관성 |
| RMSProp | `v ← β₂v + (1−β₂)g²`, `w ← w − lr·g / (√v + ε)` | 기울기 크기에 따라 파라미터별 보폭 조절 |
| **Adam** | `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`, 편향 보정 후 `w ← w − lr·m̂ / (√v̂ + ε)` | **모멘텀 + RMSProp 결합** |

Adam은 **모멘텀(1차 모멘트 m)이 이동 방향을, RMSProp(2차 모멘트 v)이 파라미터별 보폭을** 정하는 옵티마이저입니다. RMSProp 식의 분자 `g`를 모멘텀 `m`으로 바꾸고, `m`과 `v`가 0에서 시작해 생기는 초반 치우침을 `1 − βᵗ`로 나눠 보정합니다. β₁ = 0이면 편향 보정된 RMSProp과 같아집니다. 구현은 [`optim/adam.py`](optim/adam.py)에 있습니다.

### 기타 모듈

```python
from nn import Linear, Softmax, Dropout, cross_entropy
from optim import SGD
from data import DataLoader, load_mnist

layer = Linear(784, 128, init="xavier")         # "zero" | "random" | "he" | "xavier"
probs = Softmax()(logits)                        # 추론용. 학습에는 cross_entropy(logits, y) 사용
drop = Dropout(p=0.5); model.eval()              # eval()은 Dropout을 비활성화
opt = SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-3)   # L2 정규화

X_train, y_train, X_test, y_test = load_mnist()  # 원본 IDX 파일 다운로드 + 파싱
for xb, yb in DataLoader(X_train, y_train, batch_size=64, shuffle=True):
    ...
```

## 실험 결과 요약

**기울기 검증.** 브로드캐스팅을 포함한 기본 연산, 모든 레이어, 모든 손실 함수, 전체 네트워크를 대상으로 한 22개 검사를 모두 통과했습니다. 최대 상대 오차는 8.85e-11입니다. 자세한 내용은 [`reports/VERIFICATION_REPORT.md`](reports/VERIFICATION_REPORT.md)를 참고하세요.

**초기화 실험.** 전체 분석은 [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md)를 참고하세요.

![초기화 비교](figures/init_comparison.png)

*실선은 시드 0~4 (5개)의 평균, 음영은 최솟값~최댓값 범위입니다. 재현: `python experiment_init.py`*

| 초기화 방식 (XOR 2-16-1, 시드 5개 평균) | Epoch 5 | Epoch 50 | Epoch 100 | 수렴 여부 |
|---|---|---|---|---|
| Zero | 0.6931 | 0.6931 | 0.6931 | 아니오 (정체) |
| Random N(0,1) | 0.5925 | 0.0663 | 0.0134 | 예 (41 Epoch) |
| He | 0.5960 | 0.0404 | 0.0092 | 예 (35 Epoch) |
| Xavier (선택) | 0.6347 | 0.0191 | 0.0046 | 예 (32 Epoch) |

* **Zero**: 모든 뉴런이 동일해지고 모든 기울기가 정확히 0이 됩니다(대칭성 문제). 출력은 항상 0.5이므로 Loss가 ln 2에 머뭅니다.
* **Random N(0,1)**: 이 작은 네트워크에서는 동작합니다. 입력이 2개일 때 He의 표준편차 √(2/2)도 1이기 때문입니다. 하지만 더 깊은 4×64 네트워크에서는 **폭주**합니다. 10번째 층에서 활성값이 약 10¹⁰에 이르고, Sigmoid가 포화되어 Loss가 약 5.6에서 멈춥니다(`figures/init_comparison_deep.png`).
* **He**: ReLU 층을 거치는 동안 활성값과 기울기의 분산을 안정적으로 유지합니다. 깊은 4×64 네트워크에서는 네 가지 방식 중 He만 100 Epoch 안에 수렴했습니다. 얕은 2-16-1 XOR 네트워크에서는 선택 비교 대상인 Xavier가 조금 더 빨랐지만(32 Epoch vs He 35 Epoch에 Loss < 0.1), He도 모든 시드에서 미션 기준을 만족했습니다.

**MNIST.** `Linear(784,128) → ReLU → Linear(128,10)`, He 초기화, Adam lr 1e-3, 배치 64, 1 Epoch(938 스텝), 시드 0. 원본 출력은 [`reports/mnist_log.txt`](reports/mnist_log.txt)에 있습니다.

| 스텝 (1 Epoch 내) | 200 | 400 | 600 | 800 | 1 Epoch 종료 |
|---|---|---|---|---|---|
| 학습 Loss (직전 200스텝 평균) | 0.5718 | 0.2775 | 0.2201 | 0.1917 | — |
| 테스트 정확도 | — | — | — | — | **95.59%** (기준 ≥ 80%) |

**보너스.** 1,000장의 학습 이미지만 사용했을 때, Dropout은 테스트 정확도를 88.8%에서 90.7%로 높였고, L2 정규화는 테스트 Loss를 약 30% 낮췄습니다(`figures/bonus_regularization.png`).

## 준수한 제약 사항

* 구현에는 NumPy만 사용했습니다. PyTorch와 TensorFlow는 사용하지 않았습니다.
* 그래프의 한글은 `plot_style.py`가 운영체제에 맞는 한글 폰트(macOS: AppleGothic, Windows: 맑은 고딕, Linux: 나눔고딕/Noto Sans CJK KR)를 자동으로 선택하여 표시합니다.
* 데이터 로더는 직접 구현했습니다. MNIST IDX 파일은 `struct`와 `np.frombuffer`로 바이트 단위로 직접 파싱하며, 다운로드에는 `urllib`과 `gzip`만 사용합니다.
