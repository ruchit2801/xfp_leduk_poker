import numpy as np
import torch


class RLMemory:
    """
        M_RL: circular buffer of transitions (s, legal actions at s, a, r, s', legal actions at s', infoset id of s').
        The terminal state has its own infoset id (NFSPAgent.terminal), so it also marks the end of a hand.
    """

    def __init__(self, capacity, input_size, num_actions, rng):
        self.capacity = capacity
        self.states = np.zeros((capacity, input_size), dtype=np.bool_)    # encodings are binary
        self.masks = np.zeros((capacity, num_actions), dtype=np.bool_)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, input_size), dtype=np.bool_)
        self.next_masks = np.zeros((capacity, num_actions), dtype=np.bool_)
        self.next_ids = np.zeros(capacity, dtype=np.int64)
        self.index = 0
        self.size = 0
        self.rng = rng

    def __len__(self):
        return self.size

    def add(self, state, mask, action, reward, next_state, next_mask, next_id):
        i = self.index
        self.states[i], self.masks[i], self.actions[i], self.rewards[i] = state, mask, action, reward
        self.next_states[i], self.next_masks[i], self.next_ids[i] = next_state, next_mask, next_id
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return (torch.from_numpy(self.states[idx].astype(np.float32)), torch.from_numpy(self.masks[idx]),
                torch.from_numpy(self.actions[idx]), torch.from_numpy(self.rewards[idx]),
                torch.from_numpy(self.next_states[idx].astype(np.float32)),
                torch.from_numpy(self.next_masks[idx]), torch.from_numpy(self.next_ids[idx]))


class SLMemory:
    """
        M_SL: reservoir of the agent's best-response (s, a) pairs, so it holds a uniform sample of all of them.
    """

    def __init__(self, capacity, input_size, num_actions, rng, sliding_window=False, min_replacement_probability=0.0):
        self.capacity = capacity
        self.states = np.zeros((capacity, input_size), dtype=np.bool_)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.masks = np.zeros((capacity, num_actions), dtype=np.bool_)
        self.sliding_window = sliding_window
        self.min_replacement_probability = min_replacement_probability
        self.num_seen = 0
        self.size = 0
        self.rng = rng

    def __len__(self):
        return self.size

    def add(self, state, action, mask):
        self.num_seen += 1
        if self.size < self.capacity:
            i = self.size
            self.size += 1
        elif self.sliding_window:
            i = (self.num_seen - 1) % self.capacity
        else:
            if self.rng.random() >= max(self.capacity / self.num_seen, self.min_replacement_probability):
                return
            i = self.rng.integers(self.capacity)
        self.states[i], self.actions[i], self.masks[i] = state, action, mask

    def sample(self, batch_size):
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return (torch.from_numpy(self.states[idx].astype(np.float32)), torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.masks[idx]))
