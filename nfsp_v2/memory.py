import numpy as np

# Both memories store infoset ids instead of encodings. The agent's state_table / mask_table turn ids back into
# encodings when a batch is sampled (the last row of each table is the all-zero terminal state).


class RLMemory:
    """M_RL: circular buffer of transitions (s, a, r, s', done). s' is returned as an id, not an encoding."""

    def __init__(self, capacity, state_table, mask_table, rng):
        self.capacity = capacity
        self.state_table, self.mask_table = state_table, mask_table
        self.states = np.zeros(capacity, dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros(capacity, dtype=np.int64)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.index = 0
        self.size = 0
        self.rng = rng

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, done):
        i = self.index
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, done
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return self.state_table[self.states[idx]], self.actions[idx], self.rewards[idx], self.next_states[idx]


class SLMemory:
    """M_SL: reservoir of the agent's best-response (s, a) pairs, so it holds a uniform sample of all of them."""

    def __init__(self, capacity, state_table, mask_table, rng, sliding_window=False, min_replacement_probability=0.0):
        self.capacity = capacity
        self.state_table, self.mask_table = state_table, mask_table
        self.states = np.zeros(capacity, dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.sliding_window = sliding_window
        self.min_replacement_probability = min_replacement_probability
        self.num_seen = 0
        self.size = 0
        self.rng = rng

    def __len__(self):
        return self.size

    def add(self, state, action):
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
        self.states[i], self.actions[i] = state, action

    def sample(self, batch_size):
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        states = self.states[idx]
        return self.state_table[states], self.actions[idx], self.mask_table[states]
