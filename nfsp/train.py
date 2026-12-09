import argparse
import csv
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from evaluation.leduc_exploitability import LeducExploitability, greedy_policy, network_policy
from games.leduc import ENCODING_SIZE, NUM_ACTIONS, new_state
from nfsp.agent import NFSPAgent
from nfsp.config import NFSPConfig

FIELDS = ["hand", "average_exploitability", "greedy_q_exploitability", "epsilon", "rl_loss", "sl_loss",
          "sl_memory", "seconds"]


def train(config, num_hands, seed=0, eval_every=1000, eval_at=None, output=None, verbose=True):
    torch.manual_seed(seed)
    deal_seed, *agent_seeds = np.random.SeedSequence(seed).spawn(3)
    deal_rng = np.random.default_rng(deal_seed)
    agents = [NFSPAgent(config, ENCODING_SIZE, NUM_ACTIONS, s) for s in agent_seeds]
    evaluator = LeducExploitability()
    eval_at = set(eval_at) if eval_at is not None else set(range(eval_every, num_hands + 1, eval_every))

    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        f = open(output, "w", newline="")
        f.write(f"# {asdict(config)}, seed={seed}\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

    rows, start = [], time.time()
    for hand in range(1, num_hands + 1):
        state = new_state(deal_rng)
        for agent in agents:
            agent.start_hand()
        while not state.is_terminal():
            p = state.current_player
            state.apply_action(agents[p].act(state.information_state_tensor(p), state.legal_actions_mask()))
        returns = state.returns()
        for p, agent in enumerate(agents):
            agent.end_hand(float(returns[p]))

        if hand in eval_at:
            losses = [agent.pop_losses() for agent in agents]
            row = {
                "hand": hand,
                "average_exploitability": evaluator.exploitability([network_policy(a.policy_net) for a in agents]),
                "greedy_q_exploitability": evaluator.exploitability([greedy_policy(a.q_net) for a in agents]),
                "epsilon": agents[0].epsilon,
                "rl_loss": mean([rl for rl, _ in losses]),
                "sl_loss": mean([sl for _, sl in losses]),
                "sl_memory": len(agents[0].sl_memory),
                "seconds": round(time.time() - start, 1),
            }
            rows.append(row)
            if output:
                writer.writerow(row)
                f.flush()
            if verbose:
                print(f"hand {hand:>9}  exploitability {row['average_exploitability']:.4f}  "
                      f"greedy-Q {row['greedy_q_exploitability']:.4f}  {row['seconds']:>6.0f}s", flush=True)
    if output:
        f.close()
    return agents, rows


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", type=int, default=4000000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64])
    parser.add_argument("--sl-learning-rate", type=float, default=0.05)
    parser.add_argument("--soft-target-update", action="store_true")
    parser.add_argument("--learn-every", type=int, default=64)   # own decisions per learning step; 64 ~ 128 game steps
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--output", default=None)     # e.g. runs/leduc/nfsp_h64_seed0.csv; default: only print
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = NFSPConfig(hidden_sizes=tuple(args.hidden_sizes), sl_learning_rate=args.sl_learning_rate,
                        soft_target_update=args.soft_target_update, learn_every=args.learn_every)
    train(config, args.hands, args.seed, args.eval_every, output=args.output)
