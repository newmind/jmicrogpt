# 5단계: 어텐션 메커니즘 (Attention)

> **핵심 한 줄**: 각 토큰이 다른 토큰들 중 어디에 "집중"할지 학습합니다.

---

## 5.1 어텐션의 직관

문장을 읽을 때 우리는 모든 단어에 동등하게 집중하지 않습니다.

```
"그녀는 피아노를 치고 있다. [그녀]는 음악을 좋아한다."
                                ↑
                     이 '그녀'는 앞의 '그녀'와 연결됨
```

어텐션은 모델이 **현재 위치에서 어떤 이전 위치들이 중요한지** 학습하게 합니다.

이름 생성에서:
```
"E", "m", "m" → 다음은 무엇?
어텐션: "m"은 모음 뒤에 오는 경향이 있다
        → 이전 "E"(모음)에 집중!
```

---

## 5.2 Query, Key, Value

어텐션의 핵심은 Q/K/V (Query, Key, Value) 개념입니다.

**도서관 비유:**
```
Query (Q): 내가 찾고 있는 것 ("파이썬 관련 책")
Key   (K): 책의 제목/색인     ("파이썬 입문", "자바 기초", ...)
Value (V): 실제 책 내용       (책의 실제 정보)

검색 과정:
1. Q와 각 K의 유사도 계산 → 어텐션 점수
2. 점수를 softmax로 확률화 → 어텐션 가중치
3. 가중치에 따라 V를 조합 → 최종 출력
```

---

## 5.3 어텐션 계산 단계

`"emma"` 처리 중 위치 2 (`'m'`)에서의 어텐션:

**1단계: Q, K, V 프로젝션**
```python
x = rmsnorm(x)  # 입력 정규화 [16]

q = linear(x, attn_wq)  # Query: [16]  ← "내가 찾는 것"
k = linear(x, attn_wk)  # Key:   [16]  ← "내 특성"
v = linear(x, attn_wv)  # Value: [16]  ← "내 정보"
```

```
위치 0 (BOS): K0=[...], V0=[...]
위치 1 ('E'): K1=[...], V1=[...]
위치 2 ('m'): Q2=[...], K2=[...], V2=[...]
```

**2단계: 어텐션 점수 (Q·K)**
```python
attn_logits = [
    sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
    for t in range(len(k_h))
]
```

```
Q2 · K0 = 0.3   (BOS에 대한 관심도)
Q2 · K1 = 1.8   ('E'에 대한 관심도)  ← 높음!
Q2 · K2 = 0.7   ('m'자신에 대한 관심도)

스케일링: / √head_dim = / √4 = / 2
  → [0.15, 0.90, 0.35]
```

**3단계: Softmax → 어텐션 가중치**
```python
attn_weights = softmax(attn_logits)
```

```
softmax([0.15, 0.90, 0.35])
→ [0.17, 0.55, 0.28]
   BOS    E     m
   ↑ 17% ↑ 55% ↑ 28%
         ★ 'E'에 가장 집중!
```

**4단계: 가중 합산 (Weighted Sum)**
```python
head_out = [
    sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
    for j in range(head_dim)
]
```

```
출력 = 0.17 × V0 + 0.55 × V1 + 0.28 × V2
       BOS정보   E의정보     m의정보
       17%         55%         28%
```

---

## 5.4 어텐션 전체 흐름 다이어그램

```
입력 시퀀스: [BOS, 'E', 'm']

       x0        x1        x2
      [16]      [16]      [16]
        ↓         ↓         ↓
    ┌───┴───┐ ┌───┴───┐ ┌───┴───┐
    │  Q0   │ │  Q1   │ │  Q2   │  ← 각 위치의 Query
    │  K0   │ │  K1   │ │  K2   │  ← 각 위치의 Key
    │  V0   │ │  V1   │ │  V2   │  ← 각 위치의 Value
    └───────┘ └───────┘ └───────┘
                               ↓
                    Q2와 [K0,K1,K2]의 내적
                               ↓
                    [score0, score1, score2]
                               ↓
                           softmax
                               ↓
                    [  0.17,   0.55,   0.28]
                               ↓
              가중 합산: 0.17×V0 + 0.55×V1 + 0.28×V2
                               ↓
                           출력 벡터 [16]
```

---

## 5.5 멀티헤드 어텐션 (Multi-Head Attention)

하나의 어텐션 대신 **여러 헤드**가 병렬로 다른 측면에 집중:

```python
n_head = 4     # 4개 헤드
head_dim = 4   # 각 헤드의 차원 (16 / 4 = 4)
```

```
단일 어텐션:
  Q, K, V: [16] → 하나의 관점

멀티헤드 (4개):
  헤드 0: Q[0:4],  K[0:4],  V[0:4]   → 관점 1 (예: 문자 패턴)
  헤드 1: Q[4:8],  K[4:8],  V[4:8]   → 관점 2 (예: 모음/자음)
  헤드 2: Q[8:12], K[8:12], V[8:12]  → 관점 3 (예: 위치 패턴)
  헤드 3: Q[12:16],K[12:16],V[12:16] → 관점 4 (예: 이름 구조)

각 헤드 출력 [4] × 4개 = [16] 연결(concatenate)
```

```python
x_attn = []
for h in range(n_head):
    hs = h * head_dim              # 헤드 슬라이스 시작
    q_h = q[hs:hs+head_dim]        # 이 헤드의 Query [4]
    k_h = [ki[hs:hs+head_dim] for ki in keys[li]]   # [T, 4]
    v_h = [vi[hs:hs+head_dim] for vi in values[li]] # [T, 4]

    # 어텐션 계산 (head_dim=4 기준)
    attn_logits = [...]
    attn_weights = softmax(attn_logits)
    head_out = [...]    # [4]
    x_attn.extend(head_out)  # [16]에 누적
```

---

## 5.6 인과적 마스킹 (Causal Masking)

미래를 보지 않는다! 위치 t는 0~t까지만 볼 수 있습니다.

```
위치 0 (BOS): → 자기 자신만 봄
위치 1 ('E'): → BOS, 'E' 봄
위치 2 ('m'): → BOS, 'E', 'm' 봄
위치 3 ('m'): → BOS, 'E', 'm', 'm' 봄
```

microGPT에서는 KV 캐시가 이를 자동 처리합니다:
```python
keys[li].append(k)    # 현재까지의 K만 저장
values[li].append(v)  # 현재까지의 V만 저장
# → 미래 위치의 K, V가 아직 없으므로 자동으로 마스킹됨
```

---

## 5.7 √head_dim 스케일링

왜 내적값을 `√head_dim`으로 나눌까?

```
head_dim이 클수록 내적값이 커짐
→ softmax 입력이 너무 크면 극단적 확률 분포 (거의 0 또는 1)
→ 기울기 소실(vanishing gradient) 발생

해결: / √head_dim 으로 스케일 조절
  head_dim=4: / √4 = / 2
  head_dim=64: / √64 = / 8
```

---

## 🛠 직접 해보기

```python
import math
import random

random.seed(42)

def softmax(logits):
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

# 간단한 단일 헤드 어텐션 (head_dim=4)
head_dim = 4

# 3개 위치의 Q, K, V (랜덤)
Qs = [[random.gauss(0,1) for _ in range(head_dim)] for _ in range(3)]
Ks = [[random.gauss(0,1) for _ in range(head_dim)] for _ in range(3)]
Vs = [[random.gauss(0,1) for _ in range(head_dim)] for _ in range(3)]

# 위치 2에서의 어텐션 계산
q = Qs[2]
print(f"Query (위치 2): {[round(v,2) for v in q]}")

# 어텐션 점수
scores = [dot(q, Ks[t]) / head_dim**0.5 for t in range(3)]
print(f"Attention scores: {[round(s,2) for s in scores]}")

# 어텐션 가중치
weights = softmax(scores)
print(f"Attention weights: {[round(w,3) for w in weights]}")
# 합계 = 1.0 확인
print(f"가중치 합: {sum(weights):.3f}")

# 출력: 가중 합산
output = [sum(weights[t] * Vs[t][j] for t in range(3)) for j in range(head_dim)]
print(f"Output: {[round(v,2) for v in output]}")
```

---

## ✅ 체크포인트

- [ ] Q·K는 "얼마나 관련있는가"를 측정
- [ ] Softmax로 가중치 합이 1이 되게 정규화
- [ ] 가중치 × V = 중요한 정보 추출
- [ ] 멀티헤드 = 여러 관점에서 동시에 어텐션
- [ ] √head_dim 스케일링으로 기울기 소실 방지
- [ ] KV 캐시로 인과적 마스킹 자동 구현

---

## 🔗 다음 단계

**[6단계: 트랜스포머 블록 →](06_transformer_block.md)**

어텐션과 MLP가 결합된 전체 트랜스포머 블록을 살펴봅니다.
