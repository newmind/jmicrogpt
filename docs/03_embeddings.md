# 3단계: 임베딩 (Embeddings)

> **핵심 한 줄**: 정수 ID를 의미있는 실수 벡터로 변환합니다.

---

## 3.1 왜 임베딩이 필요한가?

토큰 ID는 그냥 숫자입니다:
- `'a'` → 0
- `'b'` → 1
- `'z'` → 25

하지만 이 숫자들 사이에는 아무 관계가 없습니다.
0과 25 사이의 거리가 'a'와 'z'의 의미론적 거리를 나타내지 않습니다.

**임베딩**은 각 토큰을 고차원 공간의 벡터로 표현합니다:

```
'a' → [0.12, -0.34, 0.78, ..., 0.05]   (16차원)
'e' → [0.33, -0.11, 0.45, ..., 0.22]   (16차원)
'm' → [-0.05, 0.67, 0.12, ..., 0.89]   (16차원)
```

학습이 진행되면서 **비슷한 역할을 하는 토큰들이 비슷한 벡터**를 가지게 됩니다.

---

## 3.2 토큰 임베딩 (wte)

**wte** = Word Token Embedding

```python
state_dict = {
    'wte': matrix(vocab_size, n_embd),  # [28, 16] 크기의 행렬
    ...
}
```

```
wte 행렬 (28 × 16):
                  col0   col1   col2  ...  col15
  row 0  ('a'):  [0.12, -0.34,  0.78, ...,  0.05]
  row 1  ('b'):  [0.23,  0.11, -0.22, ...,  0.17]
  row 2  ('c'):  [-0.08, 0.45,  0.33, ..., -0.12]
  ...
  row 27 (BOS):  [0.91, -0.02,  0.56, ...,  0.44]
```

**사용법**: 토큰 ID로 해당 행(row)을 조회
```python
tok_emb = state_dict['wte'][token_id]  # token_id번째 행 선택
```

```
token_id = 4 ('e')
wte[4] = [0.33, -0.11, 0.45, 0.72, -0.28, 0.16, ...]
          ↑ 16차원 벡터
```

---

## 3.3 위치 임베딩 (wpe)

**wpe** = Word Position Embedding

문제: 어텐션은 기본적으로 순서를 모릅니다.
"emma"와 "amma"를 같은 것으로 볼 수 있습니다.

해결: 위치 정보를 벡터로 더해줍니다.

```python
state_dict = {
    'wpe': matrix(block_size, n_embd),  # [16, 16] 크기의 행렬
    ...
}
```

```
wpe 행렬 (16 × 16):
                col0   col1  ...  col15
  row 0 (pos=0): [0.05, 0.12, ..., -0.33]  ← 위치 0의 임베딩
  row 1 (pos=1): [0.22, -0.08,...,  0.41]  ← 위치 1의 임베딩
  row 2 (pos=2): [-0.11, 0.33,...,  0.17]  ← 위치 2의 임베딩
  ...
```

```python
pos_emb = state_dict['wpe'][pos_id]  # pos_id번째 행 선택
```

---

## 3.4 두 임베딩 합산

```python
tok_emb = state_dict['wte'][token_id]  # 토큰 임베딩: [16]
pos_emb = state_dict['wpe'][pos_id]    # 위치 임베딩: [16]
x = [t + p for t, p in zip(tok_emb, pos_emb)]  # 합산: [16]
```

```
"emma"의 임베딩 계산:

위치 0, 토큰 'e'(=4):
  wte[4]  = [0.33, -0.11,  0.45, ...]   ← 'e'의 의미
  wpe[0]  = [0.05,  0.12, -0.08, ...]   ← 위치 0의 정보
  합산   x = [0.38,  0.01,  0.37, ...]   ← "위치 0의 'e'"

위치 1, 토큰 'm'(=12):
  wte[12] = [-0.05, 0.67,  0.12, ...]   ← 'm'의 의미
  wpe[1]  = [ 0.22,-0.08,  0.33, ...]   ← 위치 1의 정보
  합산   x = [ 0.17, 0.59,  0.45, ...]   ← "위치 1의 'm'"
```

---

## 3.5 전체 흐름 다이어그램

```
입력: "emma" (위치 0~3)

토큰 ID:    [27,    4,    12,   12,    0,   27]
             BOS    e     m     m      a    BOS

위치 ID:    [ 0,    1,     2,    3,    4]   (BOS→e→m→m→a)

                    ↓                 ↓
              ┌─────────┐       ┌─────────┐
              │  wte    │       │  wpe    │
              │ [28×16] │       │ [16×16] │
              └────┬────┘       └────┬────┘
                   │                 │
              tok_emb           pos_emb
               [16]               [16]
                   │                 │
                   └────── + ────────┘
                            │
                           x [16]
                            │
                       (다음 단계로)
```

---

## 3.6 임베딩이 학습되는 방식

초기화: 랜덤한 값으로 시작
```python
matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)]
    for _ in range(nout)
]
```

학습 중: 역전파로 점차 의미있는 값으로 업데이트
- 비슷한 맥락에서 등장하는 문자들 → 비슷한 임베딩 벡터
- 예: 이름 시작에 자주 오는 문자들이 비슷한 wte 벡터를 가지게 됨

---

## 3.7 파라미터 수 계산

```
wte:     vocab_size × n_embd = 28 × 16 =   448
wpe:     block_size × n_embd = 16 × 16 =   256
lm_head: vocab_size × n_embd = 28 × 16 =   448

레이어 0:
  attn_wq: 16 × 16 = 256
  attn_wk: 16 × 16 = 256
  attn_wv: 16 × 16 = 256
  attn_wo: 16 × 16 = 256
  mlp_fc1: 64 × 16 = 1024
  mlp_fc2: 16 × 64 = 1024

합계: 448 + 256 + 448 + 256×4 + 1024×2 = 4,192 ✓
```

---

## 🛠 직접 해보기

```python
import random
import math

random.seed(42)

# 간단한 임베딩 테이블 만들기
vocab_size = 28
n_embd = 16

# 임베딩 테이블 초기화 (랜덤)
wte = [[random.gauss(0, 0.08) for _ in range(n_embd)]
       for _ in range(vocab_size)]

# 토큰 조회
token_id = 4  # 'e'
embedding = wte[token_id]
print(f"'e'의 임베딩: {[round(v, 3) for v in embedding]}")

# 두 토큰의 유사도 계산 (코사인 유사도)
def cosine_sim(a, b):
    dot = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai**2 for ai in a))
    norm_b = math.sqrt(sum(bi**2 for bi in b))
    return dot / (norm_a * norm_b)

# 초기 임베딩은 랜덤이라 유사도가 낮음
print(f"'a'와 'b' 유사도: {cosine_sim(wte[0], wte[1]):.3f}")
print(f"'a'와 'e' 유사도: {cosine_sim(wte[0], wte[4]):.3f}")
# 학습 후에는 모음끼리 유사도가 높아짐
```

---

## ✅ 체크포인트

- [ ] wte: 토큰 ID → 의미 벡터 (28×16 행렬)
- [ ] wpe: 위치 ID → 위치 벡터 (16×16 행렬)
- [ ] 두 벡터를 더해서 "이 위치의 이 토큰" 표현
- [ ] 임베딩도 학습 가능한 파라미터 (역전파로 업데이트됨)

---

## 🔗 다음 단계

**[4단계: 자동미분 →](04_autograd.md)**

학습의 핵심인 역전파를 가능하게 하는 Value 클래스를 파헤칩니다.
