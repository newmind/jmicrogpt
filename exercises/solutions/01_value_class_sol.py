"""
실습 1 정답: Value 클래스 자동미분 구현
"""

import math


class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        # z = x + y  →  ∂z/∂x = 1, ∂z/∂y = 1
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        # z = x * y  →  ∂z/∂x = y, ∂z/∂y = x
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, n):
        # z = x^n  →  ∂z/∂x = n * x^(n-1)
        return Value(self.data ** n, (self,), (n * self.data ** (n - 1),))

    def log(self):
        # z = ln(x)  →  ∂z/∂x = 1/x
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        # z = e^x  →  ∂z/∂x = e^x
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        # z = max(0, x)  →  ∂z/∂x = 1 if x > 0 else 0
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    def __repr__(self): return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def backward(self):
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# 도전: Sigmoid
def challenge_sigmoid():
    print("=== [도전] Sigmoid 구현 ===")
    x = Value(0.5)
    # sigmoid(x) = 1 / (1 + exp(-x))
    sigmoid = Value(1) / (Value(1) + (-x).exp())
    sigmoid.backward()
    print(f"sigmoid(0.5) = {sigmoid.data:.4f} (기대: 0.6225)")
    print(f"x.grad = {x.grad:.4f} (기대: 0.2350)")
    # ∂σ/∂x = σ(1-σ) = 0.6225 * 0.3775 ≈ 0.2350


if __name__ == "__main__":
    x = Value(2.0); y = Value(3.0); b = Value(1.0)
    z = x * y + b
    z.backward()
    print(f"x.grad={x.grad}, y.grad={y.grad}, b.grad={b.grad}")
    challenge_sigmoid()
