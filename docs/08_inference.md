# 8단계: 추론 — 텍스트 생성 (Inference)

> **핵심 한 줄**: 학습된 확률 분포에서 토큰을 하나씩 샘플링합니다.

---

## 8.1 오토레그레시브 생성

**Autoregressive**: 이전 출력이 다음 입력이 됨

```
스텝 0: 입력=[BOS]        → 출력='E' (샘플링)
스텝 1: 입력=[BOS,'E']    → 출력='m' (샘플링)
스텝 2: 입력=[BOS,'E','m']→ 출력='m' (샘플링)
스텝 3: 입력=[BOS,'E','m','m'] → 출력='a' (샘플링)
스텝 4: 입력=[BOS,'E','m','m','a'] → 출력=BOS (종료!)

결과: "Emma"
```

이 과정을 반복해서 새로운 이름 20개를 생성합니다.

---

## 8.2 추론 코드

```python
temperature = 0.5  # 창의성 조절

for sample_idx in range(20):
    # KV 캐시 초기화
    keys   = [[] for _ in range(n_layer)]
    values = [[] for _ in range(n_layer)]

    token_id = BOS  # BOS로 시작
    sample = []

    for pos_id in range(block_size):  # 최대 16토큰
        # 현재 토큰으로 logits 계산
        logits = gpt(token_id, pos_id, keys, values)

        # 온도 스케일링 후 softmax
        probs = softmax([l / temperature for l in logits])

        # 확률 분포에서 샘플링
        token_id = random.choices(
            range(vocab_size),
            weights=[p.data for p in probs]
        )[0]

        if token_id == BOS:  # 종료 신호
            break

        sample.append(uchars[token_id])

    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
```

---

## 8.3 온도(Temperature) 스케일링

**temperature**는 생성의 "창의성"을 조절합니다.

```python
probs = softmax([l / temperature for l in logits])
```

**낮은 temperature (예: 0.1) → 결정적**:
```
원본 logits:    [1.0, 3.0, 0.5, ...]
/temperature:   [10.0, 30.0, 5.0, ...]  ← 차이가 커짐
softmax 후:     [0.00, 0.99, 0.00, ...]  ← 거의 항상 최고 확률 선택
```

**높은 temperature (예: 1.0) → 다양성**:
```
원본 logits:    [1.0, 3.0, 0.5, ...]
/temperature:   [1.0, 3.0, 0.5, ...]   ← 그대로
softmax 후:     [0.09, 0.70, 0.06, ...] ← 더 다양하게 샘플링
```

**시각화**:
```
temp=0.1                temp=0.5                temp=1.0
(거의 탐욕적)           (microGPT 기본값)        (완전 랜덤)
     ↓                       ↓                       ↓
 확률                    확률                    확률
  │                       │                       │
1 ┤  █                  1 ┤                     1 ┤
  │  █                    │                       │
  │  █                    │  █                    │
  │  █                    │  █  █                 │ █  █  █
0 └──────────           0 └──────────           0 └──────────
   a  b  c  ...            a  b  c  ...            a  b  c  ...
```

---

## 8.4 학습 vs 추론 차이

```
학습 시:
  - 정답 토큰(target)이 있음
  - 손실(loss) 계산 후 역전파
  - 파라미터 업데이트
  - KV 캐시 = 각 이름마다 리셋

추론 시:
  - 정답 없음, 모델이 스스로 선택
  - 손실 계산 없음, 역전파 없음
  - 파라미터 고정 (업데이트 안 함)
  - KV 캐시 = 각 샘플마다 리셋
```

---

## 8.5 KV 캐시 효율

추론에서 KV 캐시가 중요한 이유:

```
[BOS] → 'E' → 'm' → 'm' → 'a'

'a'를 처리할 때:
  - BOS, 'E', 'm', 'm'의 K, V는 이미 계산됨 → 재사용!
  - 'a'의 K, V만 새로 계산
  - 중복 계산 없음 → 효율적

keys[0] = [K_BOS, K_E, K_m1, K_m2, K_a]
                                       ↑ 이번에 새로 추가
```

---

## 8.6 생성 결과 예시

1000 스텝 학습 후:

```
--- inference (new, hallucinated names) ---
sample  1: Aria
sample  2: Emmon
sample  3: Liav
sample  4: Noa
sample  5: Emilia
sample  6: Harlo
sample  7: Avan
sample  8: Sela
sample  9: Mira
sample 10: Joele
...
```

완벽하진 않지만 실제 이름 같은 것들을 생성합니다!

---

## 8.7 전체 파이프라인 요약

```
┌─────────────────────────────────────────────────────────┐
│                 microGPT 완전 이해 요약                   │
└─────────────────────────────────────────────────────────┘

데이터: 32K 이름 → 문자 단위 토크나이제이션 → 정수 시퀀스

모델:
  [BOS, 'E', 'm'] 입력
       │
  [임베딩] wte + wpe → x [16]
       │
  [트랜스포머 블록] × 1
  │   RMSNorm
  │   Multi-Head Attention (4헤드)
  │   잔차 연결
  │   RMSNorm
  │   MLP (16→64→16)
  │   잔차 연결
       │
  [LM Head] → logits [28]
       │
  [Softmax] → probs [28]
       │
  학습: -log(probs[target]) → 역전파 → Adam
  추론: random.choices(range(28), weights=probs)

결과: "새로운 이름 생성!"
```

---

## 🛠 직접 해보기

```python
import math, random

def temperature_demo():
    """온도에 따른 샘플링 분포 비교"""
    random.seed(42)
    logits = [1.0, 3.0, 0.5, 0.2, 1.5]
    tokens = ['a', 'e', 'i', 'o', 'u']

    for temp in [0.1, 0.5, 1.0, 2.0]:
        scaled = [l / temp for l in logits]
        max_v = max(scaled)
        exps = [math.exp(l - max_v) for l in scaled]
        total = sum(exps)
        probs = [e / total for e in exps]
        print(f"\ntemperature={temp}:")
        for t, p in zip(tokens, probs):
            bar = '█' * int(p * 30)
            print(f"  '{t}': {p:.3f} {bar}")

temperature_demo()

# 직접 그리디 디코딩 vs 샘플링 비교
def greedy(probs):
    """탐욕적 디코딩: 항상 가장 높은 확률 선택"""
    return probs.index(max(probs))

def sample(probs, temperature=1.0):
    """온도 샘플링"""
    return random.choices(range(len(probs)), weights=probs)[0]

logits = [0.1, 0.5, 0.3, 0.05, 0.05]
print(f"\n그리디: 항상 토큰 {greedy(logits)} 선택")
print("샘플링 10번:", [sample(logits) for _ in range(10)])
```

---

## ✅ 체크포인트

- [ ] 오토레그레시브: 이전 출력 → 다음 입력
- [ ] BOS로 시작, BOS 생성 시 종료
- [ ] 온도가 낮을수록 결정적, 높을수록 다양
- [ ] KV 캐시로 이전 계산 재사용
- [ ] 추론 시 역전파 없음, 파라미터 고정

---

## 🎉 완주 축하합니다!

모든 8단계를 마쳤습니다. 이제 여러분은:

1. **LLM의 본질** — 다음 토큰 예측
2. **토크나이저** — 텍스트 ↔ 정수 변환
3. **임베딩** — 토큰/위치를 벡터로
4. **자동미분** — 역전파의 기반
5. **어텐션** — 중요한 정보에 집중
6. **트랜스포머** — 어텐션 + MLP + 잔차
7. **학습** — 손실 최소화로 파라미터 조정
8. **추론** — 학습된 모델로 텍스트 생성

을 이해했습니다!

---

## 🔗 실습

**[exercises/ 폴더](../exercises/)에서 직접 구현해보세요!**

- `01_value_class.py` — 자동미분 엔진 구현
- `02_softmax_attention.py` — 어텐션 구현
- `03_run_microgpt.py` — 전체 microGPT 실행
