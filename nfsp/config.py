from dataclasses import dataclass


@dataclass(frozen=True)
class NFSPConfig:
    hidden_sizes: tuple = (128,)
    deep_networks: bool = True      # Dueling F_Q and deeper F_S (networks.py); False: the paper's MLP
    rl_memory_size: int = 200000
    sl_memory_size: int = 2000000
    rl_learning_rate: float = 0.1
    sl_learning_rate: float = 0.005
    batch_size: int = 128
    learn_every: int = 128          # one iteration: 128 own steps, then 2 SGD updates per network
    updates_per_learn: int = 2
    target_update_every: int = 300
    soft_target_update: bool = False    # True: move the target net a little after every update instead
    double_dqn: bool = True         # Q target: the online net picks the next action, the target net scores it
    grad_norm_clip: float = 10.0    # clip each SGD step's gradient norm (both networks); 0: no clipping
    reward_scale: float = 2.6       # RL rewards are divided by this (13 chips / 5, as in PokerRL)
    eta: float = 0.1                # anticipatory parameter
    epsilon_start: float = 0.06
    slow_epsilon: bool = True       # epsilon_start / (1 + 0.01 sqrt(iterations)); False: / sqrt(iterations)
    rl_loss: str = "mse"
    sl_sliding_window: bool = False
    sl_min_replacement_probability: float = 0.0

PAPER = NFSPConfig(hidden_sizes=(64,), deep_networks=False, double_dqn=False, grad_norm_clip=0.0, reward_scale=1.0,
                   slow_epsilon=False)
