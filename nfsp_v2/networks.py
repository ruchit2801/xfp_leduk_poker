import numpy as np
import torch

# The networks are tiny (batch 128, one hidden layer for Leduc), so torch's per-call overhead dominated training.
# This is the same fully connected ReLU network written in numpy (float32) with a hand-written backward pass and
# plain SGD. Weights are initialised by torch.nn.Linear, so a given seed gives exactly the old initial weights.


class MLP:
    def __init__(self, input_size, num_actions, hidden_sizes):
        sizes = [input_size, *hidden_sizes, num_actions]
        self.weights, self.biases = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layer = torch.nn.Linear(n_in, n_out)
            self.weights.append(layer.weight.detach().numpy().copy())     # (n_out, n_in)
            self.biases.append(layer.bias.detach().numpy().copy())

    def forward(self, x):
        # Returns the outputs and the input of every layer (needed for the backward pass).
        inputs = [x]
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            x = x @ W.T + b
            np.maximum(x, 0, out=x)
            inputs.append(x)
        return x @ self.weights[-1].T + self.biases[-1], inputs

    def __call__(self, x, legal_mask=None):
        out, _ = self.forward(x)
        if legal_mask is not None:
            out = np.where(legal_mask, out, -np.inf)
        return out

    def probabilities(self, x, legal_mask):
        return softmax(self(x, legal_mask))

    def sgd_step(self, inputs, grad_out, learning_rate):
        # grad_out: gradient of the loss w.r.t. the outputs. Backpropagate and update the weights in place.
        for i in reversed(range(len(self.weights))):
            grad_W, grad_b = grad_out.T @ inputs[i], grad_out.sum(axis=0)
            if i > 0:
                grad_out = grad_out @ self.weights[i]
                grad_out *= inputs[i] > 0           # ReLU: inputs[i] is the previous layer's ReLU output
            self.weights[i] -= learning_rate * grad_W
            self.biases[i] -= learning_rate * grad_b

    def copy_from(self, other):
        self.weights = [W.copy() for W in other.weights]
        self.biases = [b.copy() for b in other.biases]

    def move_towards(self, other, tau):
        for W, other_W in zip(self.weights + self.biases, other.weights + other.biases):
            W += tau * (other_W - W)


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)
