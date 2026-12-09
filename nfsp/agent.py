import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from nfsp.memory import RLMemory, SLMemory
from nfsp.networks import MLP


class NFSPAgent:
    def __init__(self, config, input_size, num_actions, seed):
        self.config = config
        self.num_actions = num_actions
        seeds = seed.spawn(3)
        self.rng = np.random.default_rng(seeds[0])

        self.q_net = MLP(input_size, num_actions, config.hidden_sizes)
        self.policy_net = MLP(input_size, num_actions, config.hidden_sizes)
        self.target_net = copy.deepcopy(self.q_net).requires_grad_(False)
        self.rl_memory = RLMemory(config.rl_memory_size, input_size, num_actions, np.random.default_rng(seeds[1]))
        self.sl_memory = SLMemory(config.sl_memory_size, input_size, num_actions, np.random.default_rng(seeds[2]),
                                  config.sl_sliding_window, config.sl_min_replacement_probability)
        self.q_optimizer = torch.optim.SGD(self.q_net.parameters(), lr=config.rl_learning_rate)
        self.policy_optimizer = torch.optim.SGD(self.policy_net.parameters(), lr=config.sl_learning_rate)

        self.num_steps = 0
        self.num_q_updates = 0
        self.best_response = False
        self.previous = None          # (state, action) of this agent's last decision in the current hand
        self.rl_losses, self.sl_losses = [], []

    @property
    def epsilon(self):
        return self.config.epsilon_start / math.sqrt(1 + self.num_q_updates)

    def start_hand(self):
        self.best_response = self.rng.random() < self.config.eta
        self.previous = None

    def act(self, state, mask):
        if self.previous is not None:
            self.rl_memory.add(self.previous[0], self.previous[1], 0.0, state, mask, False)

        if self.best_response:
            action = self.epsilon_greedy(state, mask)
            self.sl_memory.add(state, action, mask)
        else:
            action = self.average_policy_action(state, mask)

        self.previous = (state, action)
        self.num_steps += 1
        if self.num_steps % self.config.learn_every == 0:
            for _ in range(self.config.updates_per_learn):
                self.update_q()
                self.update_policy()
        return action

    def end_hand(self, reward):
        if self.previous is not None:
            state, action = self.previous
            self.rl_memory.add(state, action, reward, np.zeros_like(state), np.zeros(self.num_actions, np.bool_), True)
        self.previous = None

    def epsilon_greedy(self, state, mask):
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            q = self.q_net(torch.as_tensor(state).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
        return int(q.argmax(dim=-1).item())

    def average_policy_action(self, state, mask):
        with torch.no_grad():
            probs = self.policy_net.probabilities(torch.as_tensor(state).unsqueeze(0),
                                                  torch.from_numpy(mask).unsqueeze(0))[0].numpy().astype(np.float64)
        # Inverse-CDF sampling (float32 probabilities only sum to 1 approximately).
        cumulative = np.cumsum(probs)
        return int(np.searchsorted(cumulative, self.rng.random() * cumulative[-1], side="right"))

    def update_q(self):
        if len(self.rl_memory) < self.config.batch_size:
            return
        states, actions, rewards, next_states, next_masks, dones = self.rl_memory.sample(self.config.batch_size)
        with torch.no_grad():
            # Terminal rows have no legal action, so their max is -inf: replace it with 0.
            next_values = self.target_net(next_states, next_masks).max(dim=-1).values
            targets = rewards + torch.where(dones, torch.zeros_like(next_values), next_values)
        q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(q, targets) if self.config.rl_loss == "mse" else F.huber_loss(q, targets)
        self.q_optimizer.zero_grad()
        loss.backward()
        self.q_optimizer.step()

        self.num_q_updates += 1
        if self.config.soft_target_update:
            tau = 2 / (self.config.target_update_every + 1)
            with torch.no_grad():
                for target, online in zip(self.target_net.parameters(), self.q_net.parameters()):
                    target.lerp_(online, tau)
        elif self.num_q_updates % self.config.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        self.rl_losses.append(loss.item())

    def update_policy(self):
        if len(self.sl_memory) < self.config.batch_size:
            return
        states, actions, masks = self.sl_memory.sample(self.config.batch_size)
        loss = F.cross_entropy(self.policy_net(states, masks), actions)     # -log pi(s, a)
        self.policy_optimizer.zero_grad()
        loss.backward()
        self.policy_optimizer.step()
        self.sl_losses.append(loss.item())

    def pop_losses(self):
        rl = np.mean(self.rl_losses) if self.rl_losses else None
        sl = np.mean(self.sl_losses) if self.sl_losses else None
        self.rl_losses, self.sl_losses = [], []
        return rl, sl
