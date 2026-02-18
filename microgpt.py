"""
microGPT — 순수 Python으로 구현한 초소형 GPT
원작: Andrej Karpathy (@karpathy)

"The most atomic way to train and run inference for a GPT
 in pure, dependency-free Python.
 This file is the complete algorithm.
 Everything else is just efficiency."

외부 라이브러리 없이 243줄로 GPT를 완전 구현합니다.
PyTorch, NumPy 없음. 오직 표준 라이브러리만 사용.
"""

import os       # 파일 존재 여부 확인 (os.path.exists)
import math     # 수학 함수 (math.log, math.exp)
import random   # 난수 생성 (샘플링, 가중치 초기화)

random.seed(42)  # 재현 가능한 결과를 위해 시드 고정

# =============================================================
# [1단계] 데이터셋 준비
# =============================================================
# 32,000개의 이름 목록을 학습 데이터로 사용합니다.
# 모델의 목표: 학습 후 새로운 이름을 생성하는 것
# =============================================================

if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')

# 각 줄이 하나의 이름 (문서)
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)  # 순서를 섞어 학습 편향 방지
print(f"num docs: {len(docs)}")  # 약 32,033개

# =============================================================
# [2단계] 토크나이저 (Tokenizer)
# =============================================================
# 텍스트(문자)를 정수 ID로 변환하는 방법을 정의합니다.
# microGPT는 문자(character) 단위 토크나이저를 사용합니다.
#
# 예: "Emma" → [14, 22, 22, 0]
#      'E'=14, 'm'=22, 'm'=22, 'a'=0
# =============================================================

# 데이터셋에 등장하는 모든 고유 문자 수집 → 사전(vocabulary)
uchars = sorted(set(''.join(docs)))  # ['a','b','c',...,'z'] 형태
# 특수 토큰: BOS (Beginning Of Sequence) — 이름의 시작/끝을 표시
BOS = len(uchars)       # BOS 토큰 ID = 알파벳 다음 번호
vocab_size = len(uchars) + 1  # 전체 어휘 크기 (+1은 BOS)
print(f"vocab size: {vocab_size}")  # 약 28 (알파벳 27 + BOS 1)

# 인코딩: 문자 → 정수
# uchars.index('a') == 0, uchars.index('b') == 1, ...
# 디코딩: 정수 → 문자
# uchars[0] == 'a', uchars[1] == 'b', ...

# =============================================================
# [3단계] 자동미분 엔진 (Autograd Engine)
# =============================================================
# 신경망 학습의 핵심: 기울기(gradient) 계산
#
# 기울기란? 손실(loss)을 줄이기 위해 각 파라미터를
#           어느 방향으로 얼마나 변경해야 하는지의 정보
#
# Value 클래스는 하나의 스칼라 값을 감싸며,
# 어떤 연산으로 만들어졌는지 기억해둡니다.
# backward() 호출 시 이 기록을 역으로 따라가며
# 모든 파라미터의 기울기를 계산합니다 (역전파).
# =============================================================

class Value:
    # __slots__: 메모리 최적화 — 이 4개의 속성만 허용
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data          # 이 노드의 실제 숫자 값 (순전파에서 계산)
        self.grad = 0             # 손실에 대한 이 값의 기울기 (역전파에서 채워짐)
        self._children = children     # 이 값을 만든 부모 노드들
        self._local_grads = local_grads  # 부모 노드들에 대한 지역 미분값

    # 덧셈: z = x + y
    # dz/dx = 1, dz/dy = 1
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    # 곱셈: z = x * y
    # dz/dx = y, dz/dy = x
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    # 거듭제곱: z = x^n
    # dz/dx = n * x^(n-1)
    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data**(other-1),))

    # 자연로그: z = ln(x)
    # dz/dx = 1/x
    def log(self):
        return Value(math.log(self.data), (self,), (1/self.data,))

    # 지수함수: z = e^x
    # dz/dx = e^x
    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    # ReLU 활성화: z = max(0, x)
    # dz/dx = 1 if x > 0 else 0
    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    # 아래는 편의 연산자들 (-, +, *, / 의 다양한 순서 지원)
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        """
        역전파 (Backpropagation): 연쇄 법칙(Chain Rule)으로 기울기 계산

        1. 위상 정렬(Topological Sort): 연산 그래프를 순서대로 나열
        2. 출력 노드의 기울기를 1로 초기화 (d(loss)/d(loss) = 1)
        3. 역순으로 순회하며 각 노드의 기울기를 자식에게 전파

        연쇄 법칙: dL/dx = dL/dz * dz/dx
        """
        # 위상 정렬: 모든 노드를 연산 순서대로 나열
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 손실 노드의 기울기 = 1 (시작점)
        self.grad = 1
        # 역순으로 순회: 출력 → 입력 방향
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                # 연쇄 법칙 적용: 누적 기울기 += 지역 기울기 * 상위 기울기
                child.grad += local_grad * v.grad

# =============================================================
# [4단계] 모델 파라미터 초기화
# =============================================================
# 트랜스포머 하이퍼파라미터 설정
# =============================================================

n_layer = 1          # 트랜스포머 레이어 수 (깊이)
n_embd = 16          # 임베딩 차원 (각 토큰을 16차원 벡터로 표현)
block_size = 16      # 최대 컨텍스트 길이 (가장 긴 이름이 15자)
n_head = 4           # 멀티헤드 어텐션의 헤드 수
head_dim = n_embd // n_head  # 각 헤드의 차원 = 16 / 4 = 4

# 파라미터 행렬 생성 헬퍼: (nout × nin) 크기의 행렬을
# 가우시안 분포(평균=0, 표준편차=0.08)로 초기화
matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)]
    for _ in range(nout)
]

# 모델의 모든 파라미터 (가중치 행렬들)
state_dict = {
    # [임베딩 레이어]
    'wte': matrix(vocab_size, n_embd),   # Word Token Embedding:    [28, 16]
    'wpe': matrix(block_size, n_embd),   # Word Position Embedding: [16, 16]
    'lm_head': matrix(vocab_size, n_embd), # 언어 모델 헤드:         [28, 16]
}

# 각 트랜스포머 레이어의 파라미터
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)    # Query 프로젝션:  [16, 16]
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)    # Key 프로젝션:    [16, 16]
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)    # Value 프로젝션:  [16, 16]
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)    # Output 프로젝션: [16, 16]
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4*n_embd, n_embd)  # MLP FC1:        [64, 16]
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4*n_embd)  # MLP FC2:        [16, 64]

# 모든 파라미터를 하나의 리스트로 펼치기 (옵티마이저용)
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")  # 4,192개

# =============================================================
# [5단계] 모델 순전파 함수들 (Forward Pass)
# =============================================================
# GPT-2를 따르되 몇 가지 단순화:
#   - LayerNorm → RMSNorm (더 간단)
#   - 바이어스(bias) 없음
#   - GeLU → ReLU (더 간단)
# =============================================================

def linear(x, w):
    """
    선형 변환 (행렬 곱): y = W @ x
    x: 입력 벡터 [n_in]
    w: 가중치 행렬 [n_out, n_in]
    반환: 출력 벡터 [n_out]
    """
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    """
    소프트맥스: 점수(logits)를 확률 분포로 변환
    수치 안정성을 위해 최댓값을 빼고 계산 (max trick)

    softmax(x_i) = exp(x_i) / Σ exp(x_j)
    """
    max_val = max(val.data for val in logits)  # 오버플로 방지
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    """
    RMS Normalization: 벡터를 정규화하여 학습 안정성 향상
    LayerNorm의 단순화 버전 (평균 빼기 없이 RMS로만 나눔)

    RMSNorm(x_i) = x_i / sqrt(mean(x^2) + ε)
    """
    ms = sum(xi * xi for xi in x) / len(x)  # 평균 제곱값 (mean square)
    scale = (ms + 1e-5) ** -0.5             # 역 RMS = 1 / sqrt(ms + ε)
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    """
    GPT 순전파: 현재 토큰 → 다음 토큰 확률 분포(logits)

    token_id: 현재 입력 토큰 ID
    pos_id:   현재 위치 (0, 1, 2, ...)
    keys:     각 레이어의 Key 캐시 (이전 토큰들의 K)
    values:   각 레이어의 Value 캐시 (이전 토큰들의 V)
    반환:     logits [vocab_size] — 다음 토큰 점수
    """

    # ── 임베딩 ──────────────────────────────────────────────
    tok_emb = state_dict['wte'][token_id]  # 토큰 임베딩: [16]
    pos_emb = state_dict['wpe'][pos_id]    # 위치 임베딩: [16]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]  # 합산: [16]
    x = rmsnorm(x)  # 초기 정규화 (잔차 연결로 인해 필요)

    # ── 트랜스포머 레이어 반복 ────────────────────────────────
    for li in range(n_layer):

        # ── [어텐션 블록] ─────────────────────────────────────
        x_residual = x          # 잔차 연결(Residual Connection)을 위해 저장
        x = rmsnorm(x)          # Pre-Norm: 어텐션 전에 정규화

        # Q, K, V 프로젝션: 각각 선형 변환으로 Query/Key/Value 생성
        q = linear(x, state_dict[f'layer{li}.attn_wq'])  # Query: [16]
        k = linear(x, state_dict[f'layer{li}.attn_wk'])  # Key:   [16]
        v = linear(x, state_dict[f'layer{li}.attn_wv'])  # Value: [16]

        # KV 캐시: 이전 토큰들의 K, V를 저장 (추론 효율화)
        keys[li].append(k)    # keys[li] = [K_0, K_1, ..., K_t]
        values[li].append(v)  # values[li] = [V_0, V_1, ..., V_t]

        # ── 멀티헤드 어텐션 계산 ─────────────────────────────
        x_attn = []

        for h in range(n_head):  # 각 헤드 독립적으로 처리
            hs = h * head_dim    # 헤드 시작 인덱스

            # 현재 헤드의 Q, K, V 슬라이스
            q_h = q[hs:hs+head_dim]                        # [head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]] # [T, head_dim]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]# [T, head_dim]

            # 어텐션 점수: Q·K / √head_dim
            # 현재 토큰이 각 이전 토큰에 얼마나 "집중"할지 계산
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]

            # 소프트맥스로 어텐션 가중치 (합 = 1)
            attn_weights = softmax(attn_logits)

            # 가중 합산: 어텐션 가중치에 따라 Value들을 합침
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)  # 모든 헤드 출력 연결 (concatenate)

        # 출력 프로젝션 + 잔차 연결
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]  # x = x_attn + x_residual

        # ── [MLP 블록] ────────────────────────────────────────
        x_residual = x
        x = rmsnorm(x)   # Pre-Norm

        # 피드포워드 네트워크: FC1 → ReLU → FC2
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])  # [16] → [64]
        x = [xi.relu() for xi in x]                       # 비선형 활성화
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])  # [64] → [16]

        # 잔차 연결
        x = [a + b for a, b in zip(x, x_residual)]

    # ── LM Head: 임베딩 → 어휘 점수(logits) ─────────────────
    logits = linear(x, state_dict['lm_head'])  # [16] → [28]
    return logits

# =============================================================
# [6단계] Adam 옵티마이저
# =============================================================
# Adam: 모멘텀(m) + 적응적 학습률(v)을 조합한 옵티마이저
# SGD보다 훨씬 빠르게 수렴하고 하이퍼파라미터에 덜 민감
# =============================================================

learning_rate = 0.01   # 기본 학습률
beta1 = 0.85           # 1차 모멘텀 계수 (기울기의 지수이동평균)
beta2 = 0.99           # 2차 모멘텀 계수 (기울기 제곱의 지수이동평균)
eps_adam = 1e-8        # 수치 안정성을 위한 작은 값 (0으로 나누기 방지)

m = [0.0] * len(params)  # 1차 모멘트 버퍼 (각 파라미터마다 하나)
v = [0.0] * len(params)  # 2차 모멘트 버퍼 (각 파라미터마다 하나)

# =============================================================
# [7단계] 학습 루프 (Training Loop)
# =============================================================
# 1000 스텝 동안 반복:
#   1. 문서(이름) 하나 선택
#   2. 순전파 → 손실 계산
#   3. 역전파 → 기울기 계산
#   4. Adam으로 파라미터 업데이트
# =============================================================

num_steps = 1000

for step in range(num_steps):

    # ── 데이터 준비 ───────────────────────────────────────────
    # 이름 하나를 BOS로 감싸기: "Emma" → [BOS, 'E', 'm', 'm', 'a', BOS]
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)  # 처리할 토큰 수

    # ── 순전파 (Forward Pass) ─────────────────────────────────
    # KV 캐시 초기화: 각 레이어마다 빈 리스트
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []

    for pos_id in range(n):
        token_id = tokens[pos_id]       # 현재 입력 토큰
        target_id = tokens[pos_id + 1]  # 예측 목표 토큰 (다음 토큰)

        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)

        # 크로스 엔트로피 손실: 정답 토큰의 확률에 -log 적용
        # 정답 확률이 높을수록 손실이 낮아짐
        loss_t = -probs[target_id].log()
        losses.append(loss_t)

    # 시퀀스 평균 손실
    loss = (1 / n) * sum(losses)

    # ── 역전파 (Backward Pass) ────────────────────────────────
    # Value 클래스의 backward()로 모든 파라미터의 기울기 자동 계산
    loss.backward()

    # ── Adam 파라미터 업데이트 ────────────────────────────────
    # 선형 학습률 감쇠: 학습 초반엔 크게, 후반엔 작게 업데이트
    lr_t = learning_rate * (1 - step / num_steps)

    for i, p in enumerate(params):
        # 1차 모멘트 업데이트 (기울기의 지수이동평균)
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        # 2차 모멘트 업데이트 (기울기 제곱의 지수이동평균)
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2

        # 편향 보정 (초기 스텝에서 모멘트가 0에 가까운 문제 수정)
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))

        # 파라미터 업데이트: θ = θ - lr * m̂ / (√v̂ + ε)
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0  # 기울기 초기화 (다음 스텝을 위해)

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end='\r')

# =============================================================
# [8단계] 추론 (Inference) — 텍스트 생성
# =============================================================
# 학습된 모델로 새로운 이름을 자동회귀적으로 생성합니다.
# 오토레그레시브(Autoregressive): 이전에 생성한 토큰을 다음 입력으로 사용
# =============================================================

temperature = 0.5  # 창의성 조절 (0에 가까울수록 결정적, 1에 가까울수록 다양)

print("\n--- inference (new, hallucinated names) ---")

for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS   # BOS 토큰으로 생성 시작
    sample = []

    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)

        # 온도 스케일링: logits를 temperature로 나눠 분포를 날카롭게/부드럽게
        probs = softmax([l / temperature for l in logits])

        # 확률 분포에 따라 다음 토큰 샘플링
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]

        if token_id == BOS:  # BOS를 생성하면 이름 끝
            break

        sample.append(uchars[token_id])

    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
