"""
실습 2 정답: Softmax와 어텐션 메커니즘
"""

import math
import random

random.seed(42)


def softmax_naive(logits):
    exps = [math.exp(v) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def softmax_stable(logits):
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def dot_product(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))


def single_head_attention(Q, K, V):
    T = len(Q)
    head_dim = len(Q[0])
    scale = head_dim ** 0.5
    outputs = []
    for t in range(T):
        scores = [dot_product(Q[t], K[s]) / scale for s in range(T)]
        weights = softmax_stable(scores)
        out = [sum(weights[s] * V[s][j] for s in range(T)) for j in range(head_dim)]
        outputs.append(out)
    return outputs


def causal_attention(Q_history, K_history, V_history, q_current):
    head_dim = len(q_current)
    scale = head_dim ** 0.5
    T = len(K_history)
    scores = [dot_product(q_current, K_history[t]) / scale for t in range(T)]
    weights = softmax_stable(scores)
    out = [sum(weights[t] * V_history[t][j] for t in range(T)) for j in range(head_dim)]
    return out, weights


def multi_head_attention(x, Wq, Wk, Wv, Wo, n_head):
    n_embd = len(x)
    head_dim = n_embd // n_head

    def linear(x, w):
        return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]

    q = linear(x, Wq)
    k = linear(x, Wk)
    v = linear(x, Wv)

    x_attn = []
    for h in range(n_head):
        hs = h * head_dim
        q_h = q[hs:hs+head_dim]
        k_h = k[hs:hs+head_dim]
        v_h = v[hs:hs+head_dim]
        score = dot_product(q_h, k_h) / head_dim**0.5
        head_out = [score * v_h_j for v_h_j in v_h]
        x_attn.extend(head_out)

    return linear(x_attn, Wo)


def visualize_attention(name="emma"):
    print(f"=== '{name}' 어텐션 가중치 시각화 ===")
    random.seed(42)
    chars = list(name)
    T = len(chars)
    head_dim = 4
    Q = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]
    K = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]
    print(f"\n어텐션 가중치 행렬 (행=현재위치, 열=집중위치):")
    print("      " + "  ".join(f"'{c}'" for c in chars))
    for t in range(T):
        scores = [dot_product(Q[t], K[s]) / head_dim**0.5 for s in range(t+1)]
        weights = softmax_stable(scores)
        weights_full = weights + [0.0] * (T - t - 1)
        row = f"'{chars[t]}': "
        for w in weights_full:
            blocks = int(w * 10)
            row += f"{'█' * blocks:10s}"
        row += f"  {[round(w, 2) for w in weights_full]}"
        print(row)


if __name__ == "__main__":
    print("softmax([1,2,3]):", [round(p,4) for p in softmax_stable([1,2,3])])
    visualize_attention("emma")
