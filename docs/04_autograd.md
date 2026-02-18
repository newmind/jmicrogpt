# 4단계: 자동미분 (Autograd)

> **핵심 한 줄**: 역전파는 연쇄 법칙을 연산 그래프에 적용한 것입니다.

---

## 4.1 왜 미분이 필요한가?

신경망 학습의 목표: **손실(loss)을 최소화**

```
손실 = f(파라미터들)

손실을 줄이려면?
  → 각 파라미터가 손실에 얼마나 영향을 주는지 알아야 함
  → 이것이 바로 "기울기(gradient)"
  → 기울기가 양수면 파라미터를 줄이고, 음수면 늘린다
```

수식:
```
θ = θ - lr × ∂L/∂θ
     ↑          ↑
  파라미터    기울기
```

**자동미분(Autograd)**: 이 기울기를 자동으로 계산해주는 시스템

---

## 4.2 Value 클래스의 구조

```python
class Value:
    def __init__(self, data, children=(), local_grads=()):
        self.data = data          # 실제 숫자 값
        self.grad = 0             # 기울기 (처음엔 0)
        self._children = children     # 이 값을 만든 입력들
        self._local_grads = local_grads  # 지역 미분값
```

Value 객체는 **두 가지**를 동시에 저장합니다:
1. **값(data)**: 순전파 결과
2. **기울기(grad)**: 역전파 결과

---

## 4.3 연산 그래프 (Computation Graph)

`z = x * y + b` 계산 예시:

```python
x = Value(2.0)
y = Value(3.0)
b = Value(1.0)

mul = x * y    # mul.data = 6.0
z = mul + b    # z.data = 7.0
```

이때 만들어지는 연산 그래프:

```
      x(2.0)    y(3.0)
         \       /
          \     /
           [×] mul(6.0)    b(1.0)
              \             /
               \           /
                [+] z(7.0)
                    ↑
                  (출력)
```

각 노드는 **어떻게 만들어졌는지** 기억합니다:
- `mul._children = (x, y)`
- `mul._local_grads = (y.data, x.data)` = `(3.0, 2.0)`
- `z._children = (mul, b)`
- `z._local_grads = (1, 1)`

---

## 4.4 지역 미분 (Local Gradients)

각 연산의 미분:

```
덧셈: z = x + y
  ∂z/∂x = 1
  ∂z/∂y = 1
  → local_grads = (1, 1)

곱셈: z = x * y
  ∂z/∂x = y
  ∂z/∂y = x
  → local_grads = (y.data, x.data)

제곱: z = x^n
  ∂z/∂x = n * x^(n-1)
  → local_grads = (n * x^(n-1),)

exp: z = e^x
  ∂z/∂x = e^x
  → local_grads = (e^x,)

log: z = ln(x)
  ∂z/∂x = 1/x
  → local_grads = (1/x,)

ReLU: z = max(0, x)
  ∂z/∂x = 1 if x > 0 else 0
  → local_grads = (float(x > 0),)
```

---

## 4.5 역전파: 연쇄 법칙

연쇄 법칙(Chain Rule):
```
∂L/∂x = ∂L/∂z × ∂z/∂x
         ↑           ↑
     상위 기울기   지역 기울기
     (이미 계산됨) (forward에서 저장)
```

`z = x * y + b` 예시에서 역전파:

```
초기: z.grad = 1  (손실 자신의 기울기)

1단계: z = mul + b
  mul.grad += z.grad × 1 = 1 × 1 = 1
  b.grad   += z.grad × 1 = 1 × 1 = 1

2단계: mul = x * y
  x.grad += mul.grad × y.data = 1 × 3.0 = 3.0
  y.grad += mul.grad × x.data = 1 × 2.0 = 2.0
```

결과:
```
x.grad = 3.0  → x를 1 늘리면 z가 3 늘어남
y.grad = 2.0  → y를 1 늘리면 z가 2 늘어남
b.grad = 1.0  → b를 1 늘리면 z가 1 늘어남
```

---

## 4.6 backward() 구현

```python
def backward(self):
    # 1. 위상 정렬: 연산 순서대로 모든 노드 나열
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._children:
                build_topo(child)   # 자식 먼저 처리
            topo.append(v)          # 그 후 자신 추가

    build_topo(self)
    # topo = [..., x, y, mul, b, z]  (입력→출력 순)

    # 2. 출력 노드의 기울기 = 1
    self.grad = 1

    # 3. 역순으로 연쇄 법칙 적용
    for v in reversed(topo):  # z → b → mul → y → x
        for child, local_grad in zip(v._children, v._local_grads):
            child.grad += local_grad * v.grad
```

역전파 시각화:
```
순전파 (forward):    x → mul → z
                     y ↗

역전파 (backward):   x ← mul ← z
                     y ↙

z.grad=1 → mul.grad=1 → x.grad=3
                       → y.grad=2
        → b.grad=1
```

---

## 4.7 실제 신경망에서

microGPT에서 실제 사용:

```python
# 순전파: 계산 그래프 생성
logits = gpt(token_id, pos_id, keys, values)
probs = softmax(logits)
loss = -probs[target_id].log()  # 크로스 엔트로피

# 역전파: 모든 파라미터의 기울기 자동 계산
loss.backward()

# 이후 params의 모든 p.grad가 채워짐
for p in params:
    print(p.grad)  # ∂loss/∂p
```

전체 연산 그래프 크기:
- 약 4,192개 파라미터 노드
- 모든 중간 계산 노드 포함
- `backward()` 한 번 호출로 모든 기울기 계산

---

## 🛠 직접 해보기

```python
class Value:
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

# 실험 1: z = x * y + b
x = Value(2.0)
y = Value(3.0)
b = Value(1.0)
z = x * y + b
z.backward()
print(f"x.grad = {x.grad}")  # 기대값: 3.0
print(f"y.grad = {y.grad}")  # 기대값: 2.0
print(f"b.grad = {b.grad}")  # 기대값: 1.0

# 실험 2: 수치 미분으로 검증
h = 0.0001
x2 = Value(2.0 + h)
z2 = x2 * y + b
numerical_grad = (z2.data - z.data) / h
print(f"수치 미분으로 계산한 x의 기울기: {numerical_grad:.4f}")  # ≈ 3.0
```

---

## ✅ 체크포인트

- [ ] Value 클래스는 값(data)과 기울기(grad)를 동시에 관리
- [ ] 각 연산은 연산 그래프에 노드를 추가하며 지역 미분 저장
- [ ] backward()는 위상 정렬 후 연쇄 법칙을 역순으로 적용
- [ ] 한 번의 backward() 호출로 모든 파라미터의 기울기 계산

---

## 🔗 다음 단계

**[5단계: 어텐션 메커니즘 →](05_attention.md)**

트랜스포머의 핵심인 Self-Attention을 자세히 살펴봅니다.
