class Value:
    def __init__(self, data, _preren=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_preren)
        self._op = _op
    def __repr__(self):
        def fmt(x):
            return int(x) if float(x).is_integer() else round(x, 4)
        return f"Value(data={fmt(self.data)}, grad={fmt(self.grad)})"

    def __add__(self, other):
         # Implement addition here
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self,other), 'add')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        # Implement multiplication here
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self,other), 'mul')
        
        def _backward():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        out._backward = _backward

        return out

    def relu(self):
        # Implement ReLU here
        out = Value(max(0, self.data), (self,), 'relu')
        
        def _backward():
            self.grad += out.grad if out.data > 0 else 0            
        out._backward = _backward

        return out

    def backward(self):
        # Implement backward pass here
        q = []
        vis = set()

        def trav(v):
            if v not in vis:
                vis.add(v)
                for prev in v._prev:
                    trav(prev)
                q.append(v)
        trav(self)

        self.grad = 1.0

        for node in reversed(q):
            node._backward()
        