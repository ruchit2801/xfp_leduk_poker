from dataclasses import dataclass


@dataclass(frozen=True)
class NFSPConfig:
    hidden_sizes: tuple = (64,)
    rl_memory_size: int = 200000
    sl_memory_size: int = 2000000
    rl_learning_rate: float = 0.1
    sl_learning_rate: float = 0.05
    batch_size: int = 128
    learn_every: int = 64           # 2 SGD updates per network every 64 own steps (~128 game steps)
    updates_per_learn: int = 2
    target_update_every: int = 300
    soft_target_update: bool = False    # True: move the target net a little after every update instead
    eta: float = 0.1                # anticipatory parameter
    epsilon_start: float = 0.06     # decays as epsilon_start / sqrt(1 + Q updates)
    rl_loss: str = "mse"
    sl_sliding_window: bool = False
    sl_min_replacement_probability: float = 0.0
