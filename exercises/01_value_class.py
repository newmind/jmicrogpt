"""
실습 1: 자동미분 엔진 (Value 클래스) 직접 구현

목표: microGPT의 핵심인 Value 클래스를 처음부터 구현합니다.
      역전파(backpropagation)의 작동 원리를 직접 체험합니다.

학습 목표:
  - 연쇄 법칙(Chain Rule) 이해
  - 연산 그래프(Computation Graph) 이해
  - 수치 미분으로 구현 검증

참고: docs/04_autograd.md
"""

import math


# =============================================================
# 파트 1: Value 클래스 기본 구현
# =============================================================

class Value:
    """
    스칼라 값과 그 기울기를 함께 관리하는 클래스.
    연산 시 자동으로 계산 그래프를 구성합니다.
    """

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    # ── 연산 구현 ──────────────────────────────────────────────

    def __add__(self, other):
        """
        z = self + other
        ∂z/∂self = ?
        ∂z/∂other = ?
        """
        other = other if isinstance(other, Value) else Value(other)
        # TODO: 덧셈의 지역 미분을 채우세요
        # 힌트: z = a + b 일 때, ∂z/∂a = 1, ∂z/∂b = 1
        local_grads = (????, ????)  # ← 수정하세요
        return Value(self.data + other.data, (self, other), local_grads)

    def __mul__(self, other):
        """
        z = self * other
        ∂z/∂self = ?
        ∂z/∂other = ?
        """
        other = other if isinstance(other, Value) else Value(other)
        # TODO: 곱셈의 지역 미분을 채우세요
        # 힌트: z = a * b 일 때, ∂z/∂a = b, ∂z/∂b = a
        local_grads = (????, ????)  # ← 수정하세요
        return Value(self.data * other.data, (self, other), local_grads)

    def __pow__(self, n):
        """
        z = self ** n
        ∂z/∂self = ?
        """
        # TODO: 거듭제곱의 지역 미분을 채우세요
        # 힌트: z = x^n 일 때, ∂z/∂x = n * x^(n-1)
        local_grad = ????  # ← 수정하세요
        return Value(self.data ** n, (self,), (local_grad,))

    def log(self):
        """
        z = ln(self)
        ∂z/∂self = ?
        """
        # TODO: 로그의 지역 미분을 채우세요
        # 힌트: z = ln(x) 일 때, ∂z/∂x = 1/x
        local_grad = ????  # ← 수정하세요
        return Value(math.log(self.data), (self,), (local_grad,))

    def exp(self):
        """
        z = e^self
        ∂z/∂self = ?
        """
        # TODO: 지수함수의 지역 미분을 채우세요
        # 힌트: z = e^x 일 때, ∂z/∂x = e^x
        local_grad = ????  # ← 수정하세요
        return Value(math.exp(self.data), (self,), (local_grad,))

    def relu(self):
        """
        z = max(0, self)
        ∂z/∂self = ?
        """
        # TODO: ReLU의 지역 미분을 채우세요
        # 힌트: self > 0 이면 1, 아니면 0
        local_grad = ????  # ← 수정하세요
        return Value(max(0, self.data), (self,), (local_grad,))

    # 편의 연산자들 (수정 불필요)
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    def __repr__(self): return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def backward(self):
        """
        역전파: 연쇄 법칙으로 모든 노드의 기울기 계산

        TODO: backward() 메서드를 구현하세요.
        단계:
          1. 위상 정렬(topological sort)로 모든 노드 순서화
          2. 출력 노드의 기울기를 1로 초기화
          3. 역순으로 연쇄 법칙 적용
        """
        # 1. 위상 정렬
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 2. 출력 노드의 기울기 = 1
        self.grad = 1

        # 3. TODO: 역순으로 연쇄 법칙 적용
        # 힌트: for v in reversed(topo): ...
        #        child.grad += local_grad * v.grad
        for v in reversed(topo):
            pass  # ← 이 부분을 구현하세요


# =============================================================
# 파트 2: 테스트
# =============================================================

def numerical_grad(f, x, h=1e-5):
    """수치 미분으로 기울기 근사 계산 (검증용)"""
    x_plus = Value(x.data + h)
    x_minus = Value(x.data - h)
    return (f(x_plus).data - f(x_minus).data) / (2 * h)


def test_add():
    print("=== 덧셈 테스트 ===")
    x = Value(2.0)
    y = Value(3.0)
    z = x + y
    z.backward()
    print(f"z = x + y = {z.data}")
    print(f"x.grad = {x.grad} (기대: 1.0)")
    print(f"y.grad = {y.grad} (기대: 1.0)")
    assert abs(x.grad - 1.0) < 1e-5, "x.grad가 틀렸습니다!"
    assert abs(y.grad - 1.0) < 1e-5, "y.grad가 틀렸습니다!"
    print("✓ 통과!\n")


def test_mul():
    print("=== 곱셈 테스트 ===")
    x = Value(2.0)
    y = Value(3.0)
    z = x * y
    z.backward()
    print(f"z = x * y = {z.data}")
    print(f"x.grad = {x.grad} (기대: {y.data})")
    print(f"y.grad = {y.grad} (기대: {x.data})")
    assert abs(x.grad - 3.0) < 1e-5, "x.grad가 틀렸습니다!"
    assert abs(y.grad - 2.0) < 1e-5, "y.grad가 틀렸습니다!"
    print("✓ 통과!\n")


def test_chain_rule():
    print("=== 연쇄 법칙 테스트: z = x*y + b ===")
    x = Value(2.0)
    y = Value(3.0)
    b = Value(1.0)
    z = x * y + b
    z.backward()
    print(f"z = {z.data} (기대: 7.0)")
    print(f"x.grad = {x.grad} (기대: 3.0)")
    print(f"y.grad = {y.grad} (기대: 2.0)")
    print(f"b.grad = {b.grad} (기대: 1.0)")
    assert abs(x.grad - 3.0) < 1e-5
    assert abs(y.grad - 2.0) < 1e-5
    assert abs(b.grad - 1.0) < 1e-5
    print("✓ 통과!\n")


def test_loss():
    print("=== 크로스 엔트로피 손실 테스트 ===")
    # 간단한 소프트맥스 + 크로스 엔트로피
    # logits = [a, b], target = 0
    a = Value(1.0)
    b = Value(0.5)

    # softmax
    ea = a.exp()
    eb = b.exp()
    total = ea + eb
    prob_a = ea / total  # a의 확률

    # 크로스 엔트로피 (target=0 → a가 정답)
    loss = -prob_a.log()
    print(f"prob_a = {prob_a.data:.4f}")
    print(f"loss = {loss.data:.4f}")

    loss.backward()
    print(f"a.grad = {a.grad:.4f}")
    print(f"b.grad = {b.grad:.4f}")

    # 수치 미분으로 검증
    def f_a(a_val):
        ea = a_val.exp()
        eb = Value(b.data).exp()
        total = ea + eb
        return -(ea / total).log()

    num_grad = numerical_grad(f_a, Value(a.data))
    print(f"수치 미분 a.grad = {num_grad:.4f}")
    assert abs(a.grad - num_grad) < 1e-4, f"기울기 불일치: {a.grad:.4f} vs {num_grad:.4f}"
    print("✓ 통과!\n")


# =============================================================
# 파트 3: 도전 과제
# =============================================================

def challenge_sigmoid():
    """
    도전: sigmoid 함수 구현
    σ(x) = 1 / (1 + e^(-x))
    ∂σ/∂x = σ(x) * (1 - σ(x))
    """
    print("=== [도전] Sigmoid 구현 ===")
    x = Value(0.5)

    # TODO: Value 연산만을 사용해서 sigmoid를 구현하세요
    # sigmoid = 1 / (1 + exp(-x))
    sigmoid = ????  # ← 구현하세요

    sigmoid.backward()
    print(f"sigmoid(0.5) = {sigmoid.data:.4f} (기대: 0.6225)")
    print(f"x.grad = {x.grad:.4f} (기대: 0.2350)")


if __name__ == "__main__":
    print("=" * 50)
    print("실습 1: Value 클래스 자동미분 구현")
    print("=" * 50)
    print()

    try:
        test_add()
        test_mul()
        test_chain_rule()
        test_loss()
        print("🎉 모든 테스트 통과!")
        print()
        challenge_sigmoid()
    except Exception as e:
        print(f"❌ 오류: {e}")
        print("힌트: solutions/01_value_class_sol.py 를 참고하세요")
