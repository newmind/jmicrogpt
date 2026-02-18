"""
실습 2: Softmax와 어텐션 메커니즘 구현

목표: microGPT의 핵심인 어텐션을 직접 구현합니다.
      softmax, 내적(dot product), 어텐션 가중치 계산을 체험합니다.

학습 목표:
  - Softmax의 수치 안정성 (max trick)
  - Q·K 내적으로 유사도 계산
  - 스케일된 닷프로덕트 어텐션
  - 멀티헤드 어텐션의 구조

참고: docs/05_attention.md
"""

import math
import random

random.seed(42)


# =============================================================
# 파트 1: Softmax 구현
# =============================================================

def softmax_naive(logits):
    """
    단순한 softmax (수치 불안정)
    softmax(x_i) = exp(x_i) / Σ exp(x_j)
    """
    # TODO: 단순 softmax를 구현하세요
    # 힌트: 각 값에 exp를 취하고 합으로 나눕니다
    exps = ????  # ← 구현하세요
    total = ????  # ← 구현하세요
    return [e / total for e in exps]


def softmax_stable(logits):
    """
    수치 안정적인 softmax (max trick)
    exp(x_i - max(x)) / Σ exp(x_j - max(x))
    """
    # TODO: max trick을 사용한 안정적인 softmax를 구현하세요
    # 힌트: 먼저 최댓값을 구하고, 각 값에서 최댓값을 빼세요
    max_val = ????  # ← 최댓값 구하기
    exps = ????  # ← exp(x - max_val)
    total = ????  # ← 합산
    return [e / total for e in exps]


def test_softmax():
    print("=== Softmax 테스트 ===")
    logits = [1.0, 2.0, 3.0]
    result = softmax_stable(logits)

    print(f"입력: {logits}")
    print(f"softmax: {[round(p, 4) for p in result]}")

    # 확인: 합이 1이어야 함
    total = sum(result)
    print(f"합계: {total:.6f} (기대: 1.0)")
    assert abs(total - 1.0) < 1e-6

    # 확인: 가장 큰 입력이 가장 큰 확률
    assert result[2] > result[1] > result[0]

    # 수치 안정성 테스트: 매우 큰 값
    large_logits = [1000.0, 1001.0, 1002.0]
    try:
        result_naive = softmax_naive(large_logits)
        print(f"naive softmax (큰 값): {result_naive}")
    except OverflowError:
        print("naive softmax: 오버플로 발생! (정상)")

    result_stable = softmax_stable(large_logits)
    print(f"stable softmax (큰 값): {[round(p, 4) for p in result_stable]}")
    print("✓ 통과!\n")


# =============================================================
# 파트 2: 단일 헤드 어텐션
# =============================================================

def dot_product(a, b):
    """두 벡터의 내적"""
    # TODO: 내적을 구현하세요
    # 힌트: sum(ai * bi for ai, bi in zip(a, b))
    return ????  # ← 구현하세요


def single_head_attention(Q, K, V):
    """
    단일 헤드 어텐션 (인과적 마스킹 없는 버전)

    입력:
      Q: Query 행렬 [T, head_dim]  (T = 시퀀스 길이)
      K: Key 행렬 [T, head_dim]
      V: Value 행렬 [T, head_dim]

    출력:
      각 위치의 어텐션 출력 [T, head_dim]
    """
    T = len(Q)
    head_dim = len(Q[0])
    scale = head_dim ** 0.5

    outputs = []
    for t in range(T):
        # TODO: 위치 t에서의 어텐션을 계산하세요
        # 단계 1: Q[t]와 모든 K의 내적 → 어텐션 점수
        # 단계 2: / scale 로 스케일링
        # 단계 3: softmax → 어텐션 가중치
        # 단계 4: 가중치 × V 의 합산 → 출력

        # 단계 1 & 2: 어텐션 점수
        attn_scores = ????  # ← 구현하세요

        # 단계 3: 소프트맥스
        attn_weights = softmax_stable(attn_scores)

        # 단계 4: 가중 합산
        out = ????  # ← 구현하세요

        outputs.append(out)

    return outputs


def causal_attention(Q_history, K_history, V_history, q_current):
    """
    인과적 어텐션: 현재 토큰이 이전 토큰들만 볼 수 있음
    (microGPT의 실제 구현 방식)

    Q_history: 이전까지의 모든 Query (KV 캐시 방식에서는 현재 Q만)
    K_history: 이전까지의 모든 Key [T, head_dim]
    V_history: 이전까지의 모든 Value [T, head_dim]
    q_current: 현재 위치의 Query [head_dim]
    """
    head_dim = len(q_current)
    scale = head_dim ** 0.5
    T = len(K_history)

    # TODO: 인과적 어텐션 계산
    # 현재 Q와 이전 모든 K의 내적
    attn_scores = [dot_product(q_current, K_history[t]) / scale for t in range(T)]
    attn_weights = softmax_stable(attn_scores)

    # TODO: 가중 합산 (V_history[t][j] * attn_weights[t])
    out = ????  # ← 구현하세요
    return out, attn_weights


def test_attention():
    print("=== 단일 헤드 어텐션 테스트 ===")
    random.seed(42)

    T = 4
    head_dim = 4

    # 랜덤 Q, K, V 생성
    Q = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]
    K = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]
    V = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]

    outputs = single_head_attention(Q, K, V)

    print(f"입력 시퀀스 길이: {T}, head_dim: {head_dim}")
    print(f"출력 시퀀스 길이: {len(outputs)}, 출력 차원: {len(outputs[0])}")
    assert len(outputs) == T
    assert len(outputs[0]) == head_dim
    print("✓ 통과!\n")


# =============================================================
# 파트 3: 멀티헤드 어텐션
# =============================================================

def multi_head_attention(x, Wq, Wk, Wv, Wo, n_head):
    """
    멀티헤드 어텐션

    x:      입력 벡터 [n_embd]
    Wq/Wk/Wv: 프로젝션 행렬 [n_embd, n_embd]
    Wo:     출력 프로젝션 [n_embd, n_embd]
    n_head: 헤드 수

    반환: 출력 벡터 [n_embd]
    """
    n_embd = len(x)
    head_dim = n_embd // n_head

    def linear(x, w):
        return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]

    # Q, K, V 프로젝션
    q = linear(x, Wq)  # [n_embd]
    k = linear(x, Wk)  # [n_embd]
    v = linear(x, Wv)  # [n_embd]

    # TODO: 각 헤드별로 어텐션 계산 후 concat
    # 힌트:
    #   for h in range(n_head):
    #     hs = h * head_dim
    #     q_h = q[hs:hs+head_dim]  → 이 헤드의 Q
    #     k_h = k[hs:hs+head_dim]  → 이 헤드의 K
    #     v_h = v[hs:hs+head_dim]  → 이 헤드의 V
    #     score = dot(q_h, k_h) / head_dim**0.5
    #     (단일 토큰이라 softmax 불필요, 자기 자신과의 어텐션)
    #     head_out = [score * v_h_j for v_h_j in v_h]

    x_attn = []
    for h in range(n_head):
        hs = h * head_dim
        q_h = q[hs:hs+head_dim]
        k_h = k[hs:hs+head_dim]
        v_h = v[hs:hs+head_dim]

        # TODO: 이 헤드의 어텐션 계산
        score = ????  # ← dot(q_h, k_h) / scale
        head_out = ????  # ← score × v_h
        x_attn.extend(head_out)

    # 출력 프로젝션
    return linear(x_attn, Wo)


def test_multi_head():
    print("=== 멀티헤드 어텐션 테스트 ===")
    random.seed(42)
    n_embd = 16
    n_head = 4

    matrix = lambda r, c: [[random.gauss(0, 0.1) for _ in range(c)] for _ in range(r)]
    Wq = matrix(n_embd, n_embd)
    Wk = matrix(n_embd, n_embd)
    Wv = matrix(n_embd, n_embd)
    Wo = matrix(n_embd, n_embd)

    x = [random.gauss(0, 1) for _ in range(n_embd)]

    out = multi_head_attention(x, Wq, Wk, Wv, Wo, n_head)
    print(f"입력 차원: {len(x)}")
    print(f"출력 차원: {len(out)}")
    print(f"출력 (처음 4개): {[round(v, 3) for v in out[:4]]}")
    assert len(out) == n_embd
    print("✓ 통과!\n")


# =============================================================
# 파트 4: 어텐션 가중치 시각화
# =============================================================

def visualize_attention(name="emma"):
    """이름의 각 위치별 어텐션 가중치를 시각화"""
    print(f"=== '{name}' 어텐션 가중치 시각화 ===")
    random.seed(42)

    chars = list(name)
    T = len(chars)
    head_dim = 4

    # 임의의 Q, K, V (실제 학습된 값이 아닌 예시)
    Q = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]
    K = [[random.gauss(0, 1) for _ in range(head_dim)] for _ in range(T)]

    print(f"\n어텐션 가중치 행렬 (행=현재위치, 열=집중위치):")
    print("      " + "  ".join(f"'{c}'" for c in chars))

    for t in range(T):
        # 인과적: t번 위치는 0~t만 볼 수 있음
        scores = [dot_product(Q[t], K[s]) / head_dim**0.5 for s in range(t+1)]
        weights = softmax_stable(scores)
        # 패딩 (미래는 볼 수 없음)
        weights_full = weights + [0.0] * (T - t - 1)

        row = f"'{chars[t]}': "
        for w in weights_full:
            blocks = int(w * 10)
            row += f"{'█' * blocks:10s}"
        row += f"  {[round(w, 2) for w in weights_full]}"
        print(row)
    print()


# =============================================================
# 메인 실행
# =============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("실습 2: Softmax와 어텐션 메커니즘")
    print("=" * 55)
    print()

    try:
        test_softmax()
        test_attention()
        test_multi_head()
        print("🎉 모든 테스트 통과!")
        print()
        visualize_attention("emma")
    except Exception as e:
        print(f"❌ 오류: {e}")
        import traceback
        traceback.print_exc()
        print("\n힌트: solutions/02_softmax_attention_sol.py 를 참고하세요")
