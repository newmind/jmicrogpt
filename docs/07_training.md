# 7단계: 학습 (Training)

> **핵심 한 줄**: 손실을 계산하고, 기울기를 구하고, 파라미터를 업데이트합니다.

---

## 7.1 학습의 전체 흐름

```
┌─────────────────────────────────────────────────────┐
│                   학습 루프 (1000 스텝)               │
└─────────────────────────────────────────────────────┘

스텝마다 반복:

  1. 데이터 선택  ──▶  이름 하나 선택 (예: "emma")
         │
  2. 순전파       ──▶  각 위치에서 다음 토큰 예측
         │
  3. 손실 계산   ──▶  예측이 얼마나 틀렸는가?
         │
  4. 역전파       ──▶  모든 파라미터의 기울기 계산
         │
  5. 파라미터 업데이트 ──▶  Adam으로 파라미터 조금씩 수정
         │
         └──▶ 다음 스텝으로
```

---

## 7.2 손실 함수: 크로스 엔트로피

**목표**: 정답 토큰의 확률을 최대화

**크로스 엔트로피 손실**:
```
loss = -log(p_correct)

p_correct가 높을수록(좋은 예측) loss가 낮아짐
p_correct가 낮을수록(나쁜 예측) loss가 높아짐
```

예시:
```
정답: 'm' (토큰 ID = 12)

나쁜 예측:  p(m) = 0.05  → loss = -log(0.05) = 3.0   ← 높음(나쁨)
좋은 예측:  p(m) = 0.80  → loss = -log(0.80) = 0.22  ← 낮음(좋음)
완벽한 예측: p(m) = 1.00  → loss = -log(1.00) = 0.0   ← 최소
```

코드:
```python
probs = softmax(logits)          # [28] 확률 분포
loss_t = -probs[target_id].log() # 정답 토큰의 확률에 -log

# 시퀀스 평균 손실
loss = (1 / n) * sum(losses)
```

---

## 7.3 학습 루프 상세

```python
for step in range(num_steps):  # 1000번 반복

    # 1. 데이터 선택
    doc = docs[step % len(docs)]          # "emma"
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    # tokens = [27, 4, 12, 12, 0, 27]
    n = min(block_size, len(tokens) - 1) # 처리할 토큰 수 = 5

    # 2. 순전파 + 3. 손실 계산
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []

    for pos_id in range(n):
        token_id = tokens[pos_id]         # 현재 토큰
        target_id = tokens[pos_id + 1]   # 목표 토큰

        # (pos=0): input=BOS,  target='e'
        # (pos=1): input='e',  target='m'
        # (pos=2): input='m',  target='m'
        # (pos=3): input='m',  target='a'
        # (pos=4): input='a',  target=BOS

        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)

    loss = (1 / n) * sum(losses)

    # 4. 역전파
    loss.backward()  # 모든 p.grad 계산됨

    # 5. Adam 업데이트
    lr_t = learning_rate * (1 - step / num_steps)  # LR 감쇠
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0  # 기울기 초기화!
```

---

## 7.4 Adam 옵티마이저

**Adam** = Adaptive Moment Estimation

기본 SGD의 문제:
- 모든 파라미터에 동일한 학습률 적용
- 기울기가 큰 파라미터 → 과도한 업데이트
- 기울기가 작은 파라미터 → 느린 학습

Adam은 **각 파라미터마다 적응적 학습률** 사용:

```
m = 기울기의 지수이동평균        (방향)
v = 기울기 제곱의 지수이동평균   (크기)

업데이트: θ -= lr × m̂ / (√v̂ + ε)
          ↑      ↑       ↑
       학습률  방향    크기 적응
```

```
수식:
  m_t = β₁ × m_{t-1} + (1-β₁) × g_t     [모멘텀]
  v_t = β₂ × v_{t-1} + (1-β₂) × g_t²    [RMSProp]

  편향 보정:
  m̂_t = m_t / (1 - β₁^t)
  v̂_t = v_t / (1 - β₂^t)

  업데이트:
  θ_t = θ_{t-1} - α × m̂_t / (√v̂_t + ε)

하이퍼파라미터:
  β₁ = 0.85   (모멘텀 계수)
  β₂ = 0.99   (RMSProp 계수)
  ε  = 1e-8   (수치 안정성)
  α  = 0.01   (학습률)
```

---

## 7.5 편향 보정 (Bias Correction)

초기 스텝에서 m, v가 0으로 초기화되어 있어 실제값보다 작게 편향됨:

```
스텝 1: m = 0.85×0 + 0.15×g = 0.15×g
        실제로는 g여야 함
        m̂ = 0.15×g / (1-0.85) = 0.15×g / 0.15 = g ✓

스텝 2: 점차 편향 줄어듦
...
스텝 100: 거의 보정 불필요
```

---

## 7.6 학습률 감쇠 (Learning Rate Decay)

```python
lr_t = learning_rate * (1 - step / num_steps)
```

```
스텝 0:    lr = 0.01 × 1.000 = 0.010  ← 초반: 크게 이동
스텝 250:  lr = 0.01 × 0.750 = 0.0075
스텝 500:  lr = 0.01 × 0.500 = 0.005
스텝 750:  lr = 0.01 × 0.250 = 0.0025
스텝 999:  lr = 0.01 × 0.001 = 0.00001 ← 후반: 미세 조정

  lr
  │
0.01┤████
    │    ████
    │        ████
    │            ████
    │                ████
    └─────────────────────── step
    0                    1000
```

초반: 큰 학습률로 빠르게 수렴
후반: 작은 학습률로 안정적 수렴

---

## 7.7 손실 그래프 해석

```
학습 초반:
  loss ≈ -log(1/28) ≈ 3.33  (완전 무작위)
  28개 중 하나를 균등하게 예측하는 수준

학습 중반 (스텝 ~500):
  loss ≈ 2.0~2.5

학습 완료 (스텝 1000):
  loss ≈ 1.8~2.2
  (여전히 높음 - 모델이 작아서 한계 있음)

  loss
  │
3.3┤ ●
    │  ●●
    │    ●●●
    │      ●●●●●
    │           ●●●●●●●●●●●
2.0┤                       ●●●●●●●●●●●●●●
    └──────────────────────────────────── step
    0                                   1000
```

---

## 🛠 직접 해보기

```python
import math

# 크로스 엔트로피 손실 직접 계산
def cross_entropy_loss(probs, target_id):
    """
    probs: 확률 분포 (리스트)
    target_id: 정답 토큰 ID
    """
    return -math.log(probs[target_id] + 1e-10)  # 수치 안정성

# 테스트
probs_bad  = [1/28] * 28          # 균등 분포 (최악)
probs_good = [0.0] * 28
probs_good[4] = 0.8               # 'e'에 80% 확률 집중
probs_good = [p/sum(probs_good) if p == 0 else p for p in probs_good]

target = 4  # 'e'

print(f"나쁜 예측 loss:  {cross_entropy_loss(probs_bad, target):.3f}")
print(f"좋은 예측 loss:  {cross_entropy_loss(probs_good, target):.3f}")

# Adam 옵티마이저 간단 구현
class SimpleAdam:
    def __init__(self, params, lr=0.01, beta1=0.85, beta2=0.99, eps=1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g**2
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            p.data -= self.lr * m_hat / (v_hat**0.5 + self.eps)
            p.grad = 0
```

---

## ✅ 체크포인트

- [ ] 크로스 엔트로피: -log(정답 확률)
- [ ] 시퀀스 손실 = 각 위치 손실의 평균
- [ ] Adam: 적응적 학습률 (모멘텀 + RMSProp)
- [ ] 편향 보정: 초기 스텝의 과소 추정 수정
- [ ] 학습률 감쇠: 초반 빠른 학습 → 후반 정밀 조정
- [ ] 기울기 초기화 (`p.grad = 0`) 필수!

---

## 🔗 다음 단계

**[8단계: 텍스트 생성 →](08_inference.md)**

학습된 모델로 새로운 이름을 생성하는 과정을 살펴봅니다.
