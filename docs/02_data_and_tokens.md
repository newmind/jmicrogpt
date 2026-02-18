# 2단계: 데이터와 토크나이저

> **핵심 한 줄**: 컴퓨터는 텍스트를 모릅니다. 모든 것은 숫자입니다.

---

## 2.1 학습 데이터

microGPT는 **32,033개의 영어 이름**을 학습합니다.

```
input.txt (일부):
emma
olivia
ava
isabella
sophia
charlotte
mia
amelia
harper
evelyn
...
```

- 출처: [makemore](https://github.com/karpathy/makemore) 프로젝트
- 자동 다운로드: `input.txt`가 없으면 urllib으로 가져옴
- 셔플: `random.shuffle(docs)` — 순서 편향 방지

---

## 2.2 토크나이저란?

**토크나이저(Tokenizer)** = 텍스트 ↔ 정수 변환기

```python
# 데이터셋의 모든 고유 문자 수집
uchars = sorted(set(''.join(docs)))
# 결과: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j',
#         'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't',
#         'u', 'v', 'w', 'x', 'y', 'z', '-']
```

microGPT는 **문자(character) 수준** 토크나이저:

```
토큰 사전 (vocabulary):
  'a' → 0
  'b' → 1
  'c' → 2
  'd' → 3
  'e' → 4
  'f' → 5
  'g' → 6
  'h' → 7
  'i' → 8
  'j' → 9
  'k' → 10
  'l' → 11
  'm' → 12
  'n' → 13
  'o' → 14
  'p' → 15
  'q' → 16
  'r' → 17
  's' → 18
  't' → 19
  'u' → 20
  'v' → 21
  'w' → 22
  'x' → 23
  'y' → 24
  'z' → 25
  '-' → 26
  BOS → 27  ← 특수 토큰 (문장 시작/끝)
```

**vocab_size = 28** (27개 문자 + BOS 1개)

---

## 2.3 인코딩 / 디코딩

```
인코딩 (텍스트 → 정수):
  "emma" → [4, 12, 12, 0]
   e=4    m=12  m=12  a=0

디코딩 (정수 → 텍스트):
  [14, 11, 8, 21, 8, 0] → "olivia"
   o    l   i   v   i   a
```

코드:
```python
# 인코딩: 문자 → 정수
token_id = uchars.index(ch)   # 'e' → 4

# 디코딩: 정수 → 문자
char = uchars[token_id]       # 4 → 'e'
```

---

## 2.4 BOS 특수 토큰

**BOS (Beginning Of Sequence)** = 문장의 시작과 끝을 알리는 특수 신호

```
"emma" 이름의 토큰 시퀀스:
  원본:   e   m   m   a
  토큰: [BOS, 4, 12, 12, 0, BOS]
         ↑                   ↑
       시작 신호           끝 신호

학습 목표 (다음 토큰 예측):
  입력 [BOS]            → 목표: 4  ('e')
  입력 [BOS, 4]         → 목표: 12 ('m')
  입력 [BOS, 4, 12]     → 목표: 12 ('m')
  입력 [BOS, 4, 12, 12] → 목표: 0  ('a')
  입력 [BOS, 4,12,12,0] → 목표: 27 (BOS = 끝)
```

BOS가 하는 역할:
1. **시작 신호**: 추론 시 항상 BOS로 시작 → 모델이 이름 첫 글자 생성
2. **끝 신호**: 모델이 BOS를 생성하면 이름 완성

---

## 2.5 토크나이제이션 전체 흐름

```
┌─────────────────────────────────────────────────────┐
│              토크나이제이션 파이프라인                │
└─────────────────────────────────────────────────────┘

원본 텍스트:  "Olivia"

     │
     ▼  소문자화 (input.txt에 이미 소문자)

소문자:  "olivia"

     │
     ▼  문자 분리

문자들:  ['o', 'l', 'i', 'v', 'i', 'a']

     │
     ▼  사전 참조 (uchars.index)

정수들:  [14, 11, 8, 21, 8, 0]

     │
     ▼  BOS 추가

최종:   [27, 14, 11, 8, 21, 8, 0, 27]
         BOS  o   l   i   v   i  a  BOS
```

---

## 2.6 GPT-4와의 차이

| 항목 | microGPT | GPT-4 |
|------|----------|-------|
| 토크나이저 | 문자 단위 | BPE (단어 조각) |
| 어휘 크기 | 28 | ~100,000 |
| 토큰 단위 | 글자 1개 | 단어/접두사 |
| 예시 | 'e','m','m','a' | 'Emma' (1토큰) |

GPT-4의 "Emma"는 토큰 1개지만, microGPT에서는 4개의 토큰입니다.

---

## 🛠 직접 해보기

Python 인터프리터에서 실행:

```python
# 데이터 로드
docs = [line.strip() for line in open('input.txt') if line.strip()]

# 토크나이저 구성
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1

print(f"어휘 목록: {uchars}")
print(f"어휘 크기: {vocab_size}")

# 인코딩 테스트
name = "emma"
tokens = [BOS] + [uchars.index(ch) for ch in name] + [BOS]
print(f"'{name}' 인코딩: {tokens}")

# 디코딩 테스트
decoded = ''.join(uchars[t] for t in tokens[1:-1])
print(f"디코딩: {decoded}")
```

예상 출력:
```
어휘 목록: ['-', 'a', 'b', 'c', 'd', 'e', ...]
어휘 크기: 28
'emma' 인코딩: [27, 4, 12, 12, 0, 27]
디코딩: emma
```

---

## ✅ 체크포인트

- [ ] 토크나이저는 텍스트↔정수 변환기다
- [ ] microGPT는 문자 단위 토크나이저 (vocab_size=28)
- [ ] BOS 토큰은 시작과 끝을 동시에 표시
- [ ] 학습 = 각 위치에서 다음 토큰 예측

---

## 🔗 다음 단계

**[3단계: 임베딩 →](03_embeddings.md)**

정수(토큰 ID)가 어떻게 의미있는 벡터로 변환되는지 알아봅니다.
