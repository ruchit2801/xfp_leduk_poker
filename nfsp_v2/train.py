import argparse
import csv
import itertools
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from nfsp_v2.agent import NFSPAgent
from nfsp_v2.config import NFSPConfig
from nfsp_v2.exploitability import LeducExploitability
from nfsp_v2.leduc import DECK

FIELDS = ["iteration", "hand", "average_exploitability", "greedy_q_exploitability", "epsilon", "rl_loss",
          "sl_loss", "sl_memory", "seconds"]


# Trains until agent 0 has done num_iterations learning steps and evaluates every eval_every iterations.
# greedy_q=False skips the greedy-Q exploitability (only Figure 5's DQN curve needs it), halving evaluation time.
def train(config, num_iterations, seed=0, eval_every=100, output=None, verbose=True, greedy_q=True):
    torch.manual_seed(seed)
    deal_seed, *agent_seeds = np.random.SeedSequence(seed).spawn(3)
    deal_rng = np.random.default_rng(deal_seed)
    evaluator = LeducExploitability()     # also the game tree that the hands are played on
    agents = [NFSPAgent(config, evaluator.states[p], evaluator.masks[p], s) for p, s in enumerate(agent_seeds)]
    # The 120 equally likely deals (ordered draws of 3 of the 6 cards), dealt by index, 4096 indices at a time.
    deals = [evaluator.deal_nodes[(DECK[a], DECK[b], DECK[c])] for a, b, c in itertools.permutations(range(6), 3)]
    deal_indices = []

    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        f = open(output, "w", newline="")
        f.write(f"# {asdict(config)}, seed={seed}\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

    rows, start = [], time.time()
    hand, next_eval = 0, eval_every
    while agents[0].num_iterations < num_iterations:
        hand += 1
        if not deal_indices:
            deal_indices = deal_rng.integers(len(deals), size=4096).tolist()
        node = deals[deal_indices.pop()]
        for agent in agents:
            agent.start_hand()
        while node.returns is None:
            node = node.next[agents[node.player].act(node.infoset)]
        for p, agent in enumerate(agents):
            agent.end_hand(node.returns[p])

        if agents[0].num_iterations >= next_eval:      # an agent does at most one learning step per hand
            next_eval += eval_every
            losses = [agent.pop_losses() for agent in agents]
            row = {
                "iteration": agents[0].num_iterations,
                "hand": hand,
                "average_exploitability": evaluator.exploitability_of_tables([a.probs for a in agents]),
                "greedy_q_exploitability": (evaluator.exploitability_of_tables([a.greedy_table() for a in agents])
                                            if greedy_q else None),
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
                greedy = row["greedy_q_exploitability"]
                greedy = "" if greedy is None else f"greedy-Q {greedy:.4f}  "
                print(f"iteration {row['iteration']:>8}  hand {hand:>10}  "
                      f"exploitability {row['average_exploitability']:.4f}  {greedy}{row['seconds']:>6.0f}s",
                      flush=True)
    if output:
        f.close()
    return agents, rows


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=3000000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64])
    parser.add_argument("--sl-learning-rate", type=float, default=0.005)
    parser.add_argument("--soft-target-update", action="store_true")
    parser.add_argument("--learn-every", type=int, default=128)  # own decisions per iteration
    parser.add_argument("--eval-every", type=int, default=100)   # iterations
    parser.add_argument("--output", default=None)     # e.g. runs/leduc_v2/nfsp_h64_seed0.csv; default: only print
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = NFSPConfig(hidden_sizes=tuple(args.hidden_sizes), sl_learning_rate=args.sl_learning_rate,
                        soft_target_update=args.soft_target_update, learn_every=args.learn_every)
    train(config, args.iterations, args.seed, args.eval_every, output=args.output)
