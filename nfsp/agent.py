import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from nfsp.memory import RLMemory, SLMemory
from nfsp.networks import MLP, AveragePolicyNetwork, DuelingQNetwork


class NFSPAgent:
    def __init__(self, config, states, masks, seed):
        self.config = config
        input_size, num_actions = states.shape[1], masks.shape[1]
        self.num_actions = num_actions
        self.infoset = {s.tobytes(): k for k, s in enumerate(states)}     # encoding -> infoset id
        self.terminal = len(states)        # infoset id used for the terminal state in M_RL
        self.states = torch.as_tensor(states, dtype=torch.float32)
        self.masks = torch.as_tensor(masks)
        seeds = seed.spawn(3)
        self.rng = np.random.default_rng(seeds[0])

        if config.deep_networks:
            self.q_net = DuelingQNetwork(input_size, num_actions, config.hidden_sizes[0])
            self.policy_net = AveragePolicyNetwork(input_size, num_actions, config.hidden_sizes[0])
        else:
            self.q_net = MLP(input_size, num_actions, config.hidden_sizes)
            self.policy_net = MLP(input_size, num_actions, config.hidden_sizes)
        self.target_net = copy.deepcopy(self.q_net).requires_grad_(False)
        self.rl_memory = RLMemory(config.rl_memory_size, input_size, num_actions, np.random.default_rng(seeds[1]))
        self.sl_memory = SLMemory(config.sl_memory_size, input_size, num_actions, np.random.default_rng(seeds[2]),
                                  config.sl_sliding_window, config.sl_min_replacement_probability)
        self.q_optimizer = torch.optim.SGD(self.q_net.parameters(), lr=config.rl_learning_rate)
        self.policy_optimizer = torch.optim.SGD(self.policy_net.parameters(), lr=config.sl_learning_rate)

        self.num_steps = 0
        self.num_iterations = 0
        self.num_q_updates = 0
        self.best_response = False
        self.previous = None
        self.rl_losses, self.sl_losses = [], []
        self.refresh()
        self.refresh_target()

    def refresh(self):
        with torch.no_grad():
            self.greedy_actions = self.q_net(self.states, self.masks).argmax(dim=-1).tolist()
            probs = self.policy_net.probabilities(self.states, self.masks).double().numpy()
        self.cumulative = np.cumsum(probs, axis=1)

    def refresh_target(self):
        with torch.no_grad():
            q = self.target_net(self.states, self.masks)
        zeros = torch.zeros(1, q.shape[1])
        self.target_q = torch.cat([q.masked_fill(~self.masks, 0), zeros])        # double DQN
        self.target_values = torch.cat([q.max(dim=-1).values, zeros[0, :1]])     # max over legal actions

    @property
    def epsilon(self):
        if self.config.slow_epsilon:
            return self.config.epsilon_start / (1 + 0.01 * math.sqrt(self.num_iterations))
        return self.config.epsilon_start / math.sqrt(max(self.num_iterations, 1))

    def start_hand(self):
        self.best_response = self.rng.random() < self.config.eta
        self.previous = None

    def act(self, state, mask):
        k = self.infoset[state.tobytes()]
        if self.previous is not None:
            self.rl_memory.add(self.previous[0], self.previous[1], self.previous[2], 0.0, state, mask, k)

        if self.best_response:
            action = self.epsilon_greedy(k, mask)
            self.sl_memory.add(state, action, mask)
        else:
            action = self.average_policy_action(k)

        self.previous = (state, mask, action)
        self.num_steps += 1
        if self.num_steps % self.config.learn_every == 0:
            self.num_iterations += 1
            for _ in range(self.config.updates_per_learn):
                self.update_q()
                self.update_policy()
            self.refresh()
        return action

    def end_hand(self, reward):
        if self.previous is not None:
            state, mask, action = self.previous
            self.rl_memory.add(state, mask, action, reward / self.config.reward_scale, np.zeros_like(state),
                               np.zeros(self.num_actions, np.bool_), self.terminal)
        self.previous = None

    def epsilon_greedy(self, k, mask):
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy_actions[k]

    def average_policy_action(self, k):
        # Inverse-CDF sampling (float32 probabilities only sum to 1 approximately).
        cumulative = self.cumulative[k]
        return int(np.searchsorted(cumulative, self.rng.random() * cumulative[-1], side="right"))

    def update_q(self):
        if len(self.rl_memory) < self.config.batch_size:
            return
        batch = self.rl_memory.sample(self.config.batch_size)
        states, masks, actions, rewards, next_states, next_masks, next_ids = batch
        with torch.no_grad():
            if self.config.double_dqn:
                # terminal rows have no legal action: argmax 0, and target_q's terminal row is 0
                next_actions = self.q_net(next_states, next_masks).argmax(dim=-1)
                next_values = self.target_q[next_ids, next_actions]
            else:
                next_values = self.target_values[next_ids]
            targets = rewards + next_values
        q = self.q_net(states, masks).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(q, targets) if self.config.rl_loss == "mse" else F.huber_loss(q, targets)
        self.q_optimizer.zero_grad()
        loss.backward()
        if self.config.grad_norm_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.grad_norm_clip)
        self.q_optimizer.step()

        self.num_q_updates += 1
        if self.config.soft_target_update:
            tau = 2 / (self.config.target_update_every + 1)
            with torch.no_grad():
                for target, online in zip(self.target_net.parameters(), self.q_net.parameters()):
                    target.lerp_(online, tau)
            self.refresh_target()
        elif self.num_q_updates % self.config.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
            self.refresh_target()
        self.rl_losses.append(loss.item())

    def update_policy(self):
        if len(self.sl_memory) < self.config.batch_size:
            return
        states, actions, masks = self.sl_memory.sample(self.config.batch_size)
        loss = F.cross_entropy(self.policy_net(states, masks), actions)     # -log pi(s, a)
        self.policy_optimizer.zero_grad()
        loss.backward()
        if self.config.grad_norm_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.grad_norm_clip)
        self.policy_optimizer.step()
        self.sl_losses.append(loss.item())

    def pop_losses(self):
        rl = np.mean(self.rl_losses) if self.rl_losses else None
        sl = np.mean(self.sl_losses) if self.sl_losses else None
        self.rl_losses, self.sl_losses = [], []
        return rl, sl
