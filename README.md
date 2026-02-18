# microGPT로 배우는 LLM 기초

> Andrej Karpathy의 [microGPT](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)를 통해 LLM의 핵심 원리를 단계별로 학습합니다.

**"Everything else is just efficiency." — @karpathy**

---

## microGPT란?

- **243줄**의 순수 Python (외부 라이브러리 없음)
- **4,192개** 파라미터
- **학습 데이터**: 32,000개의 이름 (names.txt)
- **목표**: 새로운 이름을 생성하는 언어 모델

이 tiny 모델은 실제 GPT-4와 **동일한 원리**로 작동합니다.
규모만 다를 뿐, 수식과 구조는 똑같습니다.

---

## 전체 아키텍처 조감도

```
입력 텍스트: "Emma"
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  토크나이저 (Tokenizer)                              │
│  "E","m","m","a" → [14, 22, 22, 0]                  │
└─────────────────────┬───────────────────────────────┘
                      │ 정수 토큰 시퀀스
                      ▼
┌─────────────────────────────────────────────────────┐
│  임베딩 (Embedding)                                  │
│  토큰 ID → 16차원 벡터 (wte)                         │
│  위치  ID → 16차원 벡터 (wpe)                        │
│  합산 → x: [T, 16] 행렬                              │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│  트랜스포머 블록 × n_layer (=1)                      │
│  ┌───────────────────────────────────────────────┐  │
│  │  RMSNorm → 멀티헤드 어텐션 → 잔차연결         │  │
│  │  RMSNorm → MLP (FC1→ReLU→FC2) → 잔차연결     │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│  LM Head (선형 레이어)                               │
│  16차원 → vocab_size(28)개 logits                   │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│  Softmax → 확률 분포                                 │
│  다음에 올 글자의 확률: [0.03, 0.21, 0.08, ...]     │
└─────────────────────────────────────────────────────┘
```

---

## 학습 경로 (Learning Path)

```
[1단계] LLM이란?          ─→  docs/01_what_is_llm.md
    │
    ▼
[2단계] 데이터 & 토큰      ─→  docs/02_data_and_tokens.md
    │
    ▼
[3단계] 임베딩             ─→  docs/03_embeddings.md
    │
    ▼
[4단계] 자동미분           ─→  docs/04_autograd.md        ★ 핵심
    │
    ▼
[5단계] 어텐션 메커니즘    ─→  docs/05_attention.md       ★ 핵심
    │
    ▼
[6단계] 트랜스포머 블록    ─→  docs/06_transformer_block.md
    │
    ▼
[7단계] 학습 루프          ─→  docs/07_training.md
    │
    ▼
[8단계] 텍스트 생성        ─→  docs/08_inference.md
```

---

## 빠른 시작 (Quick Start)

```bash
# Python 3.8 이상 필요. 외부 패키지 불필요!
python microgpt.py
```

실행하면:
1. `input.txt` (names.txt) 자동 다운로드
2. 1000 스텝 학습
3. 20개의 새로운 이름 생성

예시 출력:
```
num docs: 32033
vocab size: 28
num params: 4192
step 1000 / 1000 | loss 2.1234
--- inference (new, hallucinated names) ---
sample  1: Aria
sample  2: Emmon
...
```

---

## 파일 구조

```
jmicrogpt/
├── README.md                        ← 지금 보고 있는 파일
├── microgpt.py                      ← 원본 코드 (한국어 주석 포함)
├── docs/
│   ├── 01_what_is_llm.md            ← 1단계: LLM이란?
│   ├── 02_data_and_tokens.md        ← 2단계: 데이터와 토크나이저
│   ├── 03_embeddings.md             ← 3단계: 임베딩
│   ├── 04_autograd.md               ← 4단계: 자동미분
│   ├── 05_attention.md              ← 5단계: 어텐션
│   ├── 06_transformer_block.md      ← 6단계: 트랜스포머 블록
│   ├── 07_training.md               ← 7단계: 학습
│   └── 08_inference.md              ← 8단계: 텍스트 생성
└── exercises/
    ├── 01_value_class.py            ← 실습: 자동미분 구현
    ├── 02_softmax_attention.py      ← 실습: 어텐션 구현
    ├── 03_run_microgpt.py           ← 실습: 전체 실행
    └── solutions/
        ├── 01_value_class_sol.py
        ├── 02_softmax_attention_sol.py
        └── 03_run_microgpt_sol.py
```

---

## microGPT vs 실제 GPT 비교

| 항목 | microGPT | GPT-3 | GPT-4 (추정) |
|------|----------|-------|--------------|
| 파라미터 수 | 4,192 | 175B | ~1T |
| 레이어 수 | 1 | 96 | ~120 |
| 임베딩 차원 | 16 | 12,288 | ~12,288 |
| 어텐션 헤드 | 4 | 96 | ~96 |
| 컨텍스트 길이 | 16 | 2,048 | 128,000 |
| 학습 데이터 | 32K 이름 | 300B 토큰 | ~45TB |
| 의존성 | **없음** | PyTorch | PyTorch |
| 코드 줄 수 | **~243줄** | 수만 줄 | 수만 줄 |

**원리는 완전히 동일합니다.** 규모만 다를 뿐.

---

*[microGPT 블로그 포스트](http://karpathy.github.io/2026/02/12/microgpt/) by Andrej Karpathy*
