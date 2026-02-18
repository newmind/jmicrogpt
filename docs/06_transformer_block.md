# 6단계: 트랜스포머 블록

> **핵심 한 줄**: 어텐션 + MLP + 잔차연결 + 정규화가 하나의 블록을 이룹니다.

---

## 6.1 트랜스포머 블록 전체 구조

```
입력 x [16]
    │
    ├──────────────────────────── (잔차 복사)
    │                                  │
    ▼                                  │
RMSNorm(x)                             │
    │                                  │
    ▼                                  │
Multi-Head Attention                   │
    │                                  │
    ▼                                  │
    └────────────── + ─────────────────┘ ← 잔차 연결 1
                    │
                    x [16]
                    │
                    ├─────────────────── (잔차 복사)
                    │                        │
                    ▼                        │
                RMSNorm(x)                   │
                    │                        │
                    ▼                        │
                 MLP (FC1→ReLU→FC2)          │
                    │                        │
                    ▼                        │
                    └────────── + ───────────┘ ← 잔차 연결 2
                                │
                            출력 x [16]
```

코드:
```python
for li in range(n_layer):
    # [어텐션 블록]
    x_residual = x              # 잔차 저장
    x = rmsnorm(x)              # 정규화
    q, k, v = ...               # Q/K/V 계산
    x = linear(x_attn, attn_wo) # 어텐션 출력
    x = [a + b for a, b in zip(x, x_residual)]  # 잔차 연결

    # [MLP 블록]
    x_residual = x              # 잔차 저장
    x = rmsnorm(x)              # 정규화
    x = linear(x, mlp_fc1)     # 확장: [16] → [64]
    x = [xi.relu() for xi in x] # ReLU
    x = linear(x, mlp_fc2)     # 축소: [64] → [16]
    x = [a + b for a, b in zip(x, x_residual)]  # 잔차 연결
```

---

## 6.2 RMSNorm (Root Mean Square Normalization)

**왜 정규화가 필요한가?**
- 레이어가 깊어질수록 값이 폭발하거나 소실될 수 있음
- 정규화로 각 레이어의 출력 스케일을 일정하게 유지

**RMSNorm vs LayerNorm:**
```
LayerNorm: (x - mean) / std  ← 평균 빼기 + 표준편차 나누기
RMSNorm:   x / rms           ← RMS(제곱평균제곱근)로만 나누기
           더 단순, 비슷한 효과
```

코드:
```python
def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)  # E[x²]
    scale = (ms + 1e-5) ** -0.5             # 1/√(E[x²] + ε)
    return [xi * scale for xi in x]
```

수식: `RMSNorm(xᵢ) = xᵢ / √(mean(x²) + ε)`

예시:
```
x = [2.0, 4.0, 0.0, -2.0]
E[x²] = (4 + 16 + 0 + 4) / 4 = 6.0
RMS   = √6.0 ≈ 2.449
result = [2.0/2.449, 4.0/2.449, 0.0/2.449, -2.0/2.449]
       = [0.816, 1.633, 0.0, -0.816]
```

---

## 6.3 잔차 연결 (Residual Connection)

**문제**: 레이어가 깊어질수록 기울기 소실(vanishing gradient)

**해결**: 입력을 출력에 직접 더함

```
잔차 연결 없음:      잔차 연결 있음:
  x → [Layer] → y     x ──┬──→ [Layer] → y'
                          └──────────── +
                                         → y = y' + x
```

이점:
1. **기울기 고속도로**: 기울기가 레이어를 건너뛰어 전달
2. **恒等 사상**: 최악의 경우 레이어가 0을 학습 → 입력 그대로 통과
3. **안정적 학습**: 깊은 네트워크도 학습 가능

```python
x_residual = x                               # 입력 저장
x = rmsnorm(x)
x = attention(x)                             # 어텐션 처리
x = [a + b for a, b in zip(x, x_residual)]  # x = 어텐션(x) + x
```

---

## 6.4 MLP (Multi-Layer Perceptron)

어텐션이 토큰 간 정보를 혼합한다면,
MLP는 **각 토큰의 정보를 독립적으로 변환**합니다.

```
입력 [16]
    │
    ▼
FC1: [16] → [64]   (4× 확장)
    │
    ▼
ReLU: 음수를 0으로
    │
    ▼
FC2: [64] → [16]   (다시 축소)
    │
    ▼
출력 [16]
```

코드:
```python
x = linear(x, state_dict[f'layer{li}.mlp_fc1'])  # [16] → [64]
x = [xi.relu() for xi in x]                       # ReLU
x = linear(x, state_dict[f'layer{li}.mlp_fc2'])  # [64] → [16]
```

**4× 확장의 의미**: 중간 레이어에서 더 많은 "생각의 공간" 제공
- GPT-2도 동일한 4× 확장 비율 사용

---

## 6.5 Pre-Norm vs Post-Norm

```
Post-Norm (원래 트랜스포머):
  x → [Layer] + x → RMSNorm → 출력

Pre-Norm (microGPT 포함 최신 모델):
  x → RMSNorm → [Layer] + x → 출력
```

microGPT는 **Pre-Norm** 사용:
```python
x_residual = x
x = rmsnorm(x)      # ← 먼저 정규화
x = attention(x)
x = x + x_residual
```

Pre-Norm이 더 안정적이라 현대 LLM에서 선호됨.

---

## 6.6 데이터 흐름 추적

"emma"의 위치 1 (`'E'`, pos=1) 처리:

```
초기 x = wte['E'] + wpe[1]
       = [0.33, -0.11, 0.45, ..., 0.22]   [16]

── 레이어 0 어텐션 ──────────────────────────

x_residual = x (복사)

rmsnorm(x) → x_norm = [0.68, -0.23, 0.92, ..., 0.45]

Q = Wq @ x_norm = [0.12, -0.34, 0.56, 0.78]  (head 0 기준)
K = Wk @ x_norm = [0.22,  0.11, -0.33, 0.44]
V = Wv @ x_norm = [0.05, -0.12,  0.88, -0.21]

keys[0] = [K_BOS, K_E]   (BOS와 'E'의 K)
attn_weights = softmax(Q·K_BOS/2, Q·K_E/2)
             = [0.31, 0.69]  ('E'가 자기 자신에 69% 집중)

head_out = 0.31×V_BOS + 0.69×V_E

x_attn = concat(모든 헤드) = [16]
x_attn_proj = Wo @ x_attn = [16]

x = x_attn_proj + x_residual   ← 잔차 연결

── 레이어 0 MLP ─────────────────────────────

x_residual = x (복사)

rmsnorm(x) → x_norm [16]

x = FC1(x_norm)       [16] → [64]
x = ReLU(x)           [64]
x = FC2(x)            [64] → [16]

x = x + x_residual    ← 잔차 연결

── 출력 ─────────────────────────────────────

logits = lm_head @ x  [16] → [28]
probs = softmax(logits)
         ↓
         다음 토큰 확률 분포!
```

---

## 🛠 직접 해보기

```python
import math, random
random.seed(42)

def rmsnorm(x):
    ms = sum(xi**2 for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def relu(x):
    return [max(0, xi) for xi in x]

# 잔차 연결 효과 확인
def layer_with_residual(x, weight):
    """잔차 연결이 있는 레이어"""
    residual = x
    # 간단한 선형 변환 (실제로는 어텐션/MLP)
    out = [sum(w * xi for w, xi in zip(row, x)) for row in weight]
    return [a + b for a, b in zip(out, residual)]

def layer_without_residual(x, weight):
    """잔차 연결이 없는 레이어"""
    return [sum(w * xi for w, xi in zip(row, x)) for row in weight]

# 랜덤 가중치로 레이어 생성
n = 4
w = [[random.gauss(0, 0.1) for _ in range(n)] for _ in range(n)]
x = [1.0, 2.0, 3.0, 4.0]

# 10번 레이어 통과 비교
x_res = x[:]
x_no_res = x[:]

for _ in range(10):
    x_res = layer_with_residual(x_res, w)
    x_no_res = layer_without_residual(x_no_res, w)

import math
norm_res = math.sqrt(sum(v**2 for v in x_res))
norm_no_res = math.sqrt(sum(v**2 for v in x_no_res))
print(f"잔차 연결 있음: 크기 = {norm_res:.4f}")
print(f"잔차 연결 없음: 크기 = {norm_no_res:.4f}")
# 잔차 없으면 폭발하거나 소실됨
```

---

## ✅ 체크포인트

- [ ] 트랜스포머 블록 = 어텐션 + 잔차 + MLP + 잔차
- [ ] RMSNorm: 각 레이어 입력을 RMS로 정규화
- [ ] 잔차 연결: 기울기 소실 방지, 안정적 학습
- [ ] MLP: 4× 확장 후 수축 (비선형 변환)
- [ ] Pre-Norm: 어텐션/MLP 전에 정규화 (현대적 방식)

---

## 🔗 다음 단계

**[7단계: 학습 →](07_training.md)**

손실 함수, Adam 옵티마이저, 학습 루프를 살펴봅니다.
