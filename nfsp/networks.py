import torch
from torch import nn


class MLP(nn.Module):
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


class Trunk(nn.Module):
    def __init__(self, input_size, units):
        super().__init__()
        self.fc1 = nn.Linear(input_size, units)
        self.fc2 = nn.Linear(units, units)

    def forward(self, states):
        h = torch.relu(self.fc1(states))
        return torch.relu(self.fc2(h) + h)


class DuelingQNetwork(nn.Module):
    r"""
        Citation: the vanilla MLP best response did not reach as good a policy as the paper's. The paper reached an
        exploitability of 0.06, while the MLP only got to 0.11 after rigorous hyperparameter tuning on the paper's
        settings. This network architecture was inspired by

        @misc{steinberger2019pokerrl,
            author = {Eric Steinberger},
            title = {PokerRL},
            year = {2019},
            publisher = {GitHub},
            journal = {GitHub repository},
            howpublished = {\url{https://github.com/TinkeringCode/PokerRL}},
        }
    """
    def __init__(self, input_size, num_actions, units):
        super().__init__()
        self.trunk = Trunk(input_size, units)
        self.advantage = nn.Sequential(nn.Linear(units, units), nn.ReLU(), nn.Linear(units, num_actions))
        self.value = nn.Sequential(nn.Linear(units, units), nn.ReLU(), nn.Linear(units, 1))

    def forward(self, states, legal_mask):
        h = self.trunk(states)
        mask = legal_mask.float()
        advantage = self.advantage(h) * mask
        num_legal = mask.sum(dim=-1, keepdim=True).clamp(min=1)
        advantage = (advantage - advantage.sum(dim=-1, keepdim=True) / num_legal) * mask
        return (self.value(h) + advantage).masked_fill(~legal_mask, float("-inf"))


class AveragePolicyNetwork(nn.Module):
    def __init__(self, input_size, num_actions, units):
        super().__init__()
        self.trunk = Trunk(input_size, units)
        self.head = nn.Sequential(nn.Linear(units, units), nn.ReLU(), nn.Linear(units, num_actions))

    def forward(self, states, legal_mask=None):
        h = self.trunk(states)
        h = (h - h.mean(dim=-1, keepdim=True)) / torch.sqrt(h.var(dim=-1, keepdim=True) + 1e-10)
        out = self.head(h)
        if legal_mask is not None:
            out = out.masked_fill(~legal_mask, float("-inf"))
        return out

    def probabilities(self, states, legal_mask):
        return torch.softmax(self(states, legal_mask), dim=-1)
