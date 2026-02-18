"""
실습 3: microGPT 전체 실행 및 실험

목표: 학습된 microGPT로 다양한 실험을 해봅니다.
      temperature, 학습 스텝 수, 하이퍼파라미터 변경 효과를 체험합니다.

사용법:
  python 03_run_microgpt.py          # 기본 실행
  python 03_run_microgpt.py fast     # 빠른 실행 (100스텝)
  python 03_run_microgpt.py temp     # 온도 실험

참고: docs/07_training.md, docs/08_inference.md
"""

import os
import math
import random
import sys

random.seed(42)

# =============================================================
# 하이퍼파라미터 (실험을 위해 수정해보세요!)
# =============================================================

# 모델 크기
N_LAYER  = 1   # 레이어 수 (늘리면 더 강력하지만 느려짐)
N_EMBD   = 16  # 임베딩 차원 (늘리면 표현력 증가)
N_HEAD   = 4   # 어텐션 헤드 수
BLOCK_SIZE = 16

# 학습 설정
NUM_STEPS = 1000   # 학습 스텝 수 (줄이면 빠르지만 성능 저하)
LEARNING_RATE = 0.01
BETA1 = 0.85
BETA2 = 0.99

# 추론 설정
TEMPERATURE = 0.5   # 0.1~2.0 사이 값으로 실험해보세요
N_SAMPLES = 20      # 생성할 이름 수

# 빠른 실행 모드
if 'fast' in sys.argv:
    NUM_STEPS = 100
    print("⚡ 빠른 실행 모드: 100 스텝")

# =============================================================
# microGPT 전체 구현 (주석 참고용)
# =============================================================

class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')
    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))
    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    def backward(self):
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children: build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, lg in zip(v._children, v._local_grads):
                child.grad += lg * v.grad


def load_data():
    if not os.path.exists('input.txt'):
        print("names.txt 다운로드 중...")
        import urllib.request
        urllib.request.urlretrieve(
            'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt',
            'input.txt'
        )
    docs = [line.strip() for line in open('input.txt') if line.strip()]
    random.shuffle(docs)
    return docs


def build_tokenizer(docs):
    uchars = sorted(set(''.join(docs)))
    BOS = len(uchars)
    vocab_size = len(uchars) + 1
    return uchars, BOS, vocab_size


def init_model(vocab_size, n_layer, n_embd, block_size, n_head):
    head_dim = n_embd // n_head
    matrix = lambda r, c, std=0.08: [[Value(random.gauss(0, std)) for _ in range(c)] for _ in range(r)]

    state_dict = {
        'wte': matrix(vocab_size, n_embd),
        'wpe': matrix(block_size, n_embd),
        'lm_head': matrix(vocab_size, n_embd),
    }
    for i in range(n_layer):
        state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc1'] = matrix(4*n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4*n_embd)

    params = [p for mat in state_dict.values() for row in mat for p in row]
    return state_dict, params, head_dim


def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]

def softmax(logits):
    max_val = max(val.data if isinstance(val, Value) else val for val in logits)
    exps = [(val - max_val).exp() if isinstance(val, Value) else math.exp(val - max_val) for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def gpt_forward(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim):
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, state_dict['lm_head'])


def train(docs, uchars, BOS, state_dict, params, n_layer, n_head, head_dim,
          num_steps, learning_rate, beta1, beta2, block_size):
    """학습 루프"""
    m = [0.0] * len(params)
    v_buf = [0.0] * len(params)
    loss_history = []

    print(f"\n{'='*50}")
    print(f"학습 시작: {num_steps} 스텝, LR={learning_rate}")
    print(f"{'='*50}")

    for step in range(num_steps):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
        n = min(block_size, len(tokens) - 1)

        keys_cache = [[] for _ in range(n_layer)]
        vals_cache = [[] for _ in range(n_layer)]
        losses = []

        for pos_id in range(n):
            token_id = tokens[pos_id]
            target_id = tokens[pos_id + 1]
            logits = gpt_forward(token_id, pos_id, keys_cache, vals_cache,
                                 state_dict, n_layer, n_head, head_dim)
            probs = softmax(logits)
            loss_t = -probs[target_id].log()
            losses.append(loss_t)

        loss = (1 / n) * sum(losses)
        loss_history.append(loss.data)

        loss.backward()

        lr_t = learning_rate * (1 - step / num_steps)
        for i, p in enumerate(params):
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            v_buf[i] = beta2 * v_buf[i] + (1 - beta2) * p.grad ** 2
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v_buf[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + 1e-8)
            p.grad = 0

        # 진행 상황 출력
        if (step + 1) % 100 == 0 or step == 0:
            avg_loss = sum(loss_history[-100:]) / len(loss_history[-100:])
            print(f"스텝 {step+1:4d}/{num_steps} | 손실: {loss.data:.4f} | 평균: {avg_loss:.4f}")

    return loss_history


def generate(BOS, uchars, vocab_size, state_dict, n_layer, n_head, head_dim,
             block_size, temperature=0.5, n_samples=20):
    """텍스트 생성"""
    print(f"\n{'='*50}")
    print(f"이름 생성 (temperature={temperature})")
    print(f"{'='*50}")

    samples = []
    for sample_idx in range(n_samples):
        keys_cache = [[] for _ in range(n_layer)]
        vals_cache = [[] for _ in range(n_layer)]
        token_id = BOS
        sample = []

        for pos_id in range(block_size):
            logits = gpt_forward(token_id, pos_id, keys_cache, vals_cache,
                                 state_dict, n_layer, n_head, head_dim)
            scaled_logits = [l.data / temperature for l in logits]
            max_v = max(scaled_logits)
            exps = [math.exp(l - max_v) for l in scaled_logits]
            total = sum(exps)
            probs = [e / total for e in exps]
            token_id = random.choices(range(vocab_size), weights=probs)[0]
            if token_id == BOS:
                break
            sample.append(uchars[token_id])

        name = ''.join(sample)
        samples.append(name)
        print(f"  {sample_idx+1:2d}. {name.capitalize()}")

    return samples


def experiment_temperature(BOS, uchars, vocab_size, state_dict, n_layer,
                            n_head, head_dim, block_size):
    """온도별 생성 결과 비교 실험"""
    print(f"\n{'='*55}")
    print("실험: 온도(Temperature)별 생성 결과")
    print(f"{'='*55}")

    for temp in [0.1, 0.5, 1.0, 2.0]:
        names = []
        for _ in range(5):
            keys_cache = [[] for _ in range(n_layer)]
            vals_cache = [[] for _ in range(n_layer)]
            token_id = BOS
            sample = []
            for pos_id in range(block_size):
                logits = gpt_forward(token_id, pos_id, keys_cache, vals_cache,
                                     state_dict, n_layer, n_head, head_dim)
                scaled = [l.data / temp for l in logits]
                max_v = max(scaled)
                exps = [math.exp(l - max_v) for l in scaled]
                total = sum(exps)
                probs = [e / total for e in exps]
                token_id = random.choices(range(vocab_size), weights=probs)[0]
                if token_id == BOS:
                    break
                sample.append(uchars[token_id])
            names.append(''.join(sample).capitalize())

        creativity = {0.1: "보수적", 0.5: "균형", 1.0: "창의적", 2.0: "매우 창의적"}
        print(f"\ntemp={temp} ({creativity.get(temp, '')}):")
        print(f"  {', '.join(names)}")


# =============================================================
# 메인 실행
# =============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("실습 3: microGPT 전체 실행")
    print("=" * 55)

    # 1. 데이터 로드
    print("\n[1/4] 데이터 로드...")
    docs = load_data()
    uchars, BOS, vocab_size = build_tokenizer(docs)
    print(f"  문서 수: {len(docs)}, 어휘 크기: {vocab_size}")

    # 2. 모델 초기화
    print("\n[2/4] 모델 초기화...")
    state_dict, params, head_dim = init_model(vocab_size, N_LAYER, N_EMBD, BLOCK_SIZE, N_HEAD)
    print(f"  파라미터 수: {len(params):,}")

    # 3. 학습
    print("\n[3/4] 학습...")
    loss_history = train(
        docs, uchars, BOS, state_dict, params, N_LAYER, N_HEAD, head_dim,
        NUM_STEPS, LEARNING_RATE, BETA1, BETA2, BLOCK_SIZE
    )

    final_loss = sum(loss_history[-50:]) / 50
    print(f"\n최종 손실 (마지막 50스텝 평균): {final_loss:.4f}")
    print(f"초기 예상 손실 (무작위): {math.log(vocab_size):.4f}")

    # 4. 생성
    print("\n[4/4] 이름 생성...")
    generate(BOS, uchars, vocab_size, state_dict, N_LAYER, N_HEAD, head_dim,
             BLOCK_SIZE, temperature=TEMPERATURE, n_samples=N_SAMPLES)

    # 온도 실험 (--temp 옵션)
    if 'temp' in sys.argv:
        experiment_temperature(BOS, uchars, vocab_size, state_dict,
                                N_LAYER, N_HEAD, head_dim, BLOCK_SIZE)

    print("\n" + "=" * 55)
    print("실험 아이디어:")
    print("  1. NUM_STEPS를 2000으로 늘려보세요")
    print("  2. N_LAYER를 2로 늘려보세요")
    print("  3. N_EMBD를 32로 늘려보세요")
    print("  4. TEMPERATURE를 0.1/1.0/2.0으로 바꿔보세요")
    print("  5. python 03_run_microgpt.py temp  로 온도 실험")
    print("=" * 55)
