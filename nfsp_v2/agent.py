import copy
import math

import numpy as np

from nfsp_v2.memory import RLMemory, SLMemory
from nfsp_v2.networks import MLP, softmax

# Speed-ups compared to nfsp/agent.py (same algorithm):
#  * Leduc has only 144 information sets per seat, so after every learning step the agent evaluates both networks
#    on all of them at once (refresh) and each decision is a table lookup by infoset id.
#  * The networks are numpy (nfsp_v2/networks.py) instead of torch.
#  * Uniform random numbers are drawn 4096 at a time instead of one numpy call per number.
#  * The target network's max Q-value of every infoset is computed once per target update (target_values), so a
#    Q update looks up its targets instead of running the target network on the batch.


class NFSPAgent:
    def __init__(self, config, states, masks, seed):
        # states, masks: encodings and legal actions of this seat's infosets, one row per infoset id
        self.config = config
        seeds = seed.spawn(3)
        self.rng = np.random.default_rng(seeds[0])
        self.uniforms, self.next_uniform = [], 0
        self.terminal = len(states)     # id of the all-zero terminal state (last table row)
        self.state_table = np.vstack([states, np.zeros((1, states.shape[1]), np.float32)]).astype(np.float32)
        self.mask_table = np.vstack([masks, np.zeros((1, masks.shape[1]), np.bool_)])
        self.legal = [np.flatnonzero(m).tolist() for m in masks]

        input_size, num_actions = states.shape[1], masks.shape[1]
        self.q_net = MLP(input_size, num_actions, config.hidden_sizes)
        self.policy_net = MLP(input_size, num_actions, config.hidden_sizes)
        self.target_net = copy.deepcopy(self.q_net)
        self.refresh_target()
        self.rl_memory = RLMemory(config.rl_memory_size, self.state_table, self.mask_table,
                                  np.random.default_rng(seeds[1]))
        self.sl_memory = SLMemory(config.sl_memory_size, self.state_table, self.mask_table,
                                  np.random.default_rng(seeds[2]), config.sl_sliding_window,
                                  config.sl_min_replacement_probability)

        self.num_steps = 0
        self.num_iterations = 0      # learning steps
        self.num_q_updates = 0
        self.best_response = False
        self.previous = None          # (infoset id, action) of this agent's last decision in the current hand
        self.rl_losses, self.sl_losses = [], []
        self.refresh()

    def uniform(self):
        if self.next_uniform == len(self.uniforms):
            self.uniforms, self.next_uniform = self.rng.random(4096).tolist(), 0
        self.next_uniform += 1
        return self.uniforms[self.next_uniform - 1]

    def refresh(self):
        states, masks = self.state_table[:-1], self.mask_table[:-1]
        self.greedy_actions = self.q_net(states, masks).argmax(axis=1).tolist()
        self.probs = self.policy_net.probabilities(states, masks).astype(np.float64)
        self.cumulative = np.cumsum(self.probs, axis=1).tolist()

    def refresh_target(self):
        # max over legal actions of the target network's Q-values, and 0 for the terminal state (gamma = 1)
        q = self.target_net(self.state_table[:-1], self.mask_table[:-1])
        self.target_values = np.append(q.max(axis=1), np.float32(0))

    @property
    def epsilon(self):
        return self.config.epsilon_start / math.sqrt(max(self.num_iterations, 1))

    def start_hand(self):
        self.best_response = self.uniform() < self.config.eta
        self.previous = None

    def act(self, k):
        # k: infoset id of the current state
        if self.previous is not None:
            self.rl_memory.add(self.previous[0], self.previous[1], 0.0, k, False)

        if self.best_response:
            if self.uniform() < self.epsilon:
                legal = self.legal[k]
                action = legal[int(self.uniform() * len(legal))]
            else:
                action = self.greedy_actions[k]
            self.sl_memory.add(k, action)
        else:
            # Inverse-CDF sampling (float32 probabilities only sum to 1 approximately).
            c0, c1, c2 = self.cumulative[k]
            u = self.uniform() * c2
            action = 0 if u < c0 else 1 if u < c1 else 2

        self.previous = (k, action)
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
            self.rl_memory.add(self.previous[0], self.previous[1], reward, self.terminal, True)
        self.previous = None

    def greedy_table(self):
        table = np.zeros_like(self.probs)
        table[np.arange(len(table)), self.greedy_actions] = 1.0
        return table

    def update_q(self):
        batch_size = self.config.batch_size
        if len(self.rl_memory) < batch_size:
            return
        states, actions, rewards, next_states = self.rl_memory.sample(batch_size)
        targets = rewards + self.target_values[next_states]
        out, inputs = self.q_net.forward(states)
        rows = np.arange(batch_size)
        diff = out[rows, actions] - targets
        if self.config.rl_loss == "mse":
            loss, grad = np.mean(diff * diff), 2 * diff / batch_size
        else:   # Huber with delta 1, like torch's F.huber_loss
            loss = np.mean(np.where(np.abs(diff) < 1, 0.5 * diff * diff, np.abs(diff) - 0.5))
            grad = np.clip(diff, -1, 1) / batch_size
        grad_out = np.zeros_like(out)
        grad_out[rows, actions] = grad
        self.q_net.sgd_step(inputs, grad_out, self.config.rl_learning_rate)

        self.num_q_updates += 1
        if self.config.soft_target_update:
            self.target_net.move_towards(self.q_net, 2 / (self.config.target_update_every + 1))
            self.refresh_target()
        elif self.num_q_updates % self.config.target_update_every == 0:
            self.target_net.copy_from(self.q_net)
            self.refresh_target()
        self.rl_losses.append(float(loss))

    def update_policy(self):
        batch_size = self.config.batch_size
        if len(self.sl_memory) < batch_size:
            return
        states, actions, masks = self.sl_memory.sample(batch_size)
        out, inputs = self.policy_net.forward(states)
        probs = softmax(np.where(masks, out, -np.inf))
        rows = np.arange(batch_size)
        loss = -np.mean(np.log(probs[rows, actions]))      # cross-entropy, -log pi(s, a)
        probs[rows, actions] -= 1                           # gradient of the mean cross-entropy w.r.t. the logits
        self.policy_net.sgd_step(inputs, probs / batch_size, self.config.sl_learning_rate)
        self.sl_losses.append(float(loss))

    def pop_losses(self):
        rl = np.mean(self.rl_losses) if self.rl_losses else None
        sl = np.mean(self.sl_losses) if self.sl_losses else None
        self.rl_losses, self.sl_losses = [], []
        return rl, sl
