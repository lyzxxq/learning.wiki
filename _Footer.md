class ResidualBlock(Module):
    def __init__(self, in_features, out_features):
        self.fc1 = LinearNoBias(in_features, out_features)
        self.fc2 = LinearNoBias(out_features, out_features)
        self.relu = ReLU()
    
    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out += identity
        out = self.relu(out)
        return out
    
    def backward(self, dy):
        grad = dy
        grad = self.relu.backward(grad)
        grad_identity = grad
        grad = self.fc2.backward(grad)
        grad = self.relu.backward(grad)
        grad = self.fc1.backward(grad)
        return grad + grad_identity

# Your Network with Residual Blocks
net = Sequential(
    LinearNoBias(784, 512), ReLU(),
    ResidualBlock(512, 512),
    LinearNoBias(512, 256), ReLU(),
    ResidualBlock(256, 256),
    LinearNoBias(256, 128), ReLU(),
    ResidualBlock(128, 128),
    LinearNoBias(128, 10),
)
class Adam(Optim):
    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [np.zeros_like(param["val"]) for param in self.params]
        self.v = [np.zeros_like(param["val"]) for param in self.params]
        self.t = 0
    
    def step(self):
        self.t += 1
        for idx in range(len(self.params)):
            self.m[idx] = self.beta1 * self.m[idx] + (1 - self.beta1) * self.params[idx]["grad"]
            self.v[idx] = self.beta2 * self.v[idx] + (1 - self.beta2) * (self.params[idx]["grad"] ** 2)
            m_hat = self.m[idx] / (1 - self.beta1 ** self.t)
            v_hat = self.v[idx] / (1 - self.beta2 ** self.t)
            self.params[idx]["val"] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
