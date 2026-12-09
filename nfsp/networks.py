import torch
from torch import nn


class MLP(nn.Module):
    """Fully connected ReLU network with one output per action. Used for both F_Q (action values) and F_S
    (average-policy logits). Illegal actions are masked to -inf."""

    def __init__(self, input_size, num_actions, hidden_sizes):
        super().__init__()
        layers, size = [], input_size
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU()]
            size = hidden
        layers.append(nn.Linear(size, num_actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, states, legal_mask=None):
        out = self.layers(states)
        if legal_mask is not None:
            out = out.masked_fill(~legal_mask, float("-inf"))
        return out

    def probabilities(self, states, legal_mask):
        return torch.softmax(self(states, legal_mask), dim=-1)
