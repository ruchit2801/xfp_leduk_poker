"""Fast full-width fictitious play (XFP) on Leduc Hold'em: Figures 1 and 2 of
Heinrich & Silver (2016), Section 4.1.

  * Figure 1, "The impact of constant stepsizes on the performance of full-width
    fictitious play in Leduc Hold'em": XFP with stepsize 1/T and with constant
    stepsizes 1, 0.5, 0.1, 0.05 and 0.01.
  * Figure 2, "The performance of XFP in Leduc Hold'em with uniform-random noise
    added to the best response computation": XFP with stepsize 1/T, where at each
    backward-induction step the best response takes a uniform-random action with
    probability 0.5, 0.4, 0.3, 0.2, 0.1 (or never, "no noise").

Each run plots the exploitability of the average strategy profile over 1000
iterations on log-log axes.

Same algorithm as ``leduc_tree.run_xfp``, but the game tree from
``leduc_tree.build_tree`` is compiled once into flat numpy arrays, and every pass
over it is vectorised one depth level at a time (about 10 steps per pass)
instead of visiting the tree's nodes one by one in Python.

A policy is an array of shape [num_infosets, 3]: the probabilities of fold,
check/call and bet/raise at each information set (0 if illegal), for both players.

Usage:
    python xfp_fast.py [--figures 1 2] [--iterations 1000] [--seed 0]
"""

import argparse
import csv
import os
import time

import numpy as np

from leduc_tree import build_tree, information_set_key

# Each figure: (name, legend location, curves). Each curve: (legend label,
# run_xfp arguments, line colour), in the order of the paper's legend.
FIGURES = {
    1: ("xfp_figure1", "lower left", [
        ("XFP, stepsize 1/T", {"stepsize": "1/T"}, "red"),
        ("XFP, stepsize 1", {"stepsize": 1.0}, "blue"),
        ("XFP, stepsize 0.5", {"stepsize": 0.5}, "cyan"),
        ("XFP, stepsize 0.1", {"stepsize": 0.1}, "green"),
        ("XFP, stepsize 0.05", {"stepsize": 0.05}, "orange"),
        ("XFP, stepsize 0.01", {"stepsize": 0.01}, "violet"),
    ]),
    2: ("xfp_figure2", "upper right", [
        ("XFP, no noise", {"noise": 0.0}, "red"),
        ("XFP, noise 0.5", {"noise": 0.5}, "blue"),
        ("XFP, noise 0.4", {"noise": 0.4}, "cyan"),
        ("XFP, noise 0.3", {"noise": 0.3}, "green"),
        ("XFP, noise 0.2", {"noise": 0.2}, "orange"),
        ("XFP, noise 0.1", {"noise": 0.1}, "violet"),
    ]),
}

ACTION_SLOTS = {'f': 0, 'c': 1, 'b': 2}

# Action values closer than this are treated as tied, so that floating-point
# round-off (which depends on summation order) cannot decide between two equally
# good actions. Ties go to the first action: fold, then check/call, then bet/raise.
TIE_TOLERANCE = 1e-9


class FlatTree:
    """The game tree as flat arrays.

    Nodes are numbered breadth-first and every edge is created together with its
    child, so edge e always leads to node e + 1. As a result, the nodes at one
    depth, and the edges leaving them, occupy contiguous index ranges.
    """

    def __init__(self, root):
        nodes, depth, parent, slot, prob = [root], [0], [], [], []
        i = 0
        while i < len(nodes):
            node = nodes[i]
            for outcome, child in node.children.items():
                nodes.append(child)
                depth.append(depth[i] + 1)
                parent.append(i)
                if node.player_to_act == -1:
                    slot.append(-1)
                    prob.append(node.chance_probs[outcome])
                else:
                    slot.append(ACTION_SLOTS[outcome])
                    prob.append(0.0)
            i += 1

        self.num_nodes = n = len(nodes)
        self.num_edges = n - 1
        depth = np.array(depth)
        self.parent = np.array(parent)
        slot, prob = np.array(slot), np.array(prob)
        player = np.array([-2 if node.is_terminal else node.player_to_act for node in nodes])

        # Payoffs of both players at every node (0 except at terminal nodes).
        self.utility = np.zeros((2, n))
        terminal = np.flatnonzero(player == -2)
        self.utility[:, terminal] = np.array([nodes[k].utility for k in terminal]).T

        # Information sets: index, owner, legal actions and one representative node
        # (all nodes of a set share the acting player's own reach probability).
        keys = {}
        infoset = np.full(n, -1)
        for k in np.flatnonzero(player >= 0):
            infoset[k] = keys.setdefault(information_set_key(nodes[k]), len(keys))
        self.infoset_keys = list(keys)
        self.num_infosets = len(keys)
        self.legal = np.zeros((self.num_infosets, 3), dtype=bool)
        self.infoset_player = np.zeros(self.num_infosets, dtype=int)
        self.infoset_node = np.zeros(self.num_infosets, dtype=int)
        for k in np.flatnonzero(player >= 0):
            s = infoset[k]
            self.infoset_player[s] = player[k]
            self.infoset_node[s] = k
            for action in nodes[k].children:
                self.legal[s, ACTION_SLOTS[action]] = True

        # Edges: who chose them, and where to read their probability in a
        # flattened [num_infosets, 3] policy.
        edge_player = player[self.parent]
        self.edge_flat = np.where(edge_player >= 0, infoset[self.parent] * 3 + slot, 0)
        self.player_edges = [np.flatnonzero(edge_player == p) for p in (0, 1)]
        self.player_edge_flat = [self.edge_flat[e] for e in self.player_edges]
        chance_edges = np.flatnonzero(edge_player == -1)
        # Edge weights with only the chance probabilities filled in.
        self.chance_weights = np.zeros(self.num_edges)
        self.chance_weights[chance_edges] = prob[chance_edges]
        self.reach_weights = np.ones((3, self.num_edges))
        self.reach_weights[0, chance_edges] = prob[chance_edges]

        # Depth levels: the nodes at depth d and the edges leaving them, plus each
        # player's edges and information sets at that depth.
        edge_depth = depth[self.parent]
        self.levels = []
        for d in range(depth.max()):
            n_lo, n_hi = np.searchsorted(depth, [d, d + 1])
            e_lo, e_hi = np.searchsorted(edge_depth, [d, d + 1])
            own = []
            for p in (0, 1):
                edges = self.player_edges[p][(self.player_edges[p] >= e_lo) &
                                             (self.player_edges[p] < e_hi)]
                own.append((edges, np.unique(infoset[self.parent[edges]])))
            self.levels.append((n_lo, n_hi, e_lo, e_hi, own))

    def reach_probabilities(self, policy):
        """Top-down pass. Returns an array [3, num_nodes] whose rows are chance's,
        player 0's and player 1's contribution to the probability of reaching each
        node; the full reach probability is their product."""
        flat = policy.ravel()
        weights = self.reach_weights.copy()
        for p in (0, 1):
            weights[p + 1, self.player_edges[p]] = flat[self.player_edge_flat[p]]
        reach = np.ones((3, self.num_nodes))
        for _, _, e_lo, e_hi, _ in self.levels:
            reach[:, e_lo + 1:e_hi + 1] = reach[:, self.parent[e_lo:e_hi]] * weights[:, e_lo:e_hi]
        return reach

    def best_response(self, player, policy, reach, noise=0.0, rng=None):
        """Exact best response of ``player`` to the opponent's part of ``policy``,
        given ``reach = reach_probabilities(policy)``.

        Bottom-up pass. All nodes of an information set are at the same depth, so
        when a depth is processed every decision below it is already made.

        With ``noise`` > 0 (Figure 2), at each information set the backward
        induction takes a uniform-random legal action with probability ``noise``
        instead of the best one, and passes that action's value back up the tree.

        Returns:
            (best_response_policy, value): a deterministic policy (rows set only
            for ``player``'s information sets) and its expected payoff.
        """
        opponent = 1 - player
        # Reach through chance and the opponent only: the best responder's own
        # actions are what we are choosing.
        opp_reach = reach[0] * reach[opponent + 1]
        # Weight of each edge in the expected value: chance probability, opponent's
        # policy, and (filled in level by level) the best response's own choice.
        weights = self.chance_weights.copy()
        weights[self.player_edges[opponent]] = policy.ravel()[self.player_edge_flat[opponent]]
        value = self.utility[player].copy()
        br = np.zeros(self.num_infosets * 3)

        for n_lo, n_hi, e_lo, e_hi, own in reversed(self.levels):
            own_edges, own_infosets = own[player]
            if len(own_infosets):
                # Value of each action for a whole information set: the sum over its
                # nodes (one per possible opponent card) weighted by their reach.
                q = np.bincount(self.edge_flat[own_edges],
                                opp_reach[self.parent[own_edges]] * value[own_edges + 1],
                                minlength=self.num_infosets * 3).reshape(-1, 3)[own_infosets]
                q = np.where(self.legal[own_infosets], q, -np.inf)
                # First action within TIE_TOLERANCE of the best value.
                near_best = q >= q.max(axis=1, keepdims=True) - TIE_TOLERANCE
                action = np.argmax(near_best, axis=1)
                if noise > 0:
                    # With probability `noise`, a uniform-random legal action instead.
                    legal = self.legal[own_infosets]
                    random_action = np.argmax(np.where(legal, rng.random(legal.shape), -1.0), axis=1)
                    action = np.where(rng.random(len(own_infosets)) < noise, random_action, action)
                br[own_infosets * 3 + action] = 1.0
                weights[own_edges] = br[self.edge_flat[own_edges]]
            value[n_lo:n_hi] += np.bincount(self.parent[e_lo:e_hi] - n_lo,
                                            weights[e_lo:e_hi] * value[e_lo + 1:e_hi + 1],
                                            minlength=n_hi - n_lo)
        return br.reshape(-1, 3), value[0]

    def realization_probabilities(self, reach):
        """x(s) for every information set: the acting player's own contribution to
        the reach probability (product of its own action probabilities)."""
        return reach[self.infoset_player + 1, self.infoset_node]


def uniform_policy(tree):
    """Uniform-random probabilities over the legal actions at every information set."""
    return tree.legal / tree.legal.sum(axis=1, keepdims=True)


def exploitability(tree, policy):
    """0.5 * [u_0(BR(pi_1), pi_1) + u_1(pi_0, BR(pi_0))]."""
    reach = tree.reach_probabilities(policy)
    _, value_0 = tree.best_response(0, policy, reach)
    _, value_1 = tree.best_response(1, policy, reach)
    return 0.5 * (value_0 + value_1)


def update_average_policy(tree, average, average_reach, best_resp, alpha):
    """Equation (1): mix ``best_resp`` into ``average`` with weight ``alpha``,
    weighting each strategy by how likely it is to reach each information set:

        new(s, a) ∝ (1 - alpha) x_avg(s) avg(s, a) + alpha x_br(s) br(s, a)

    Information sets reached by neither strategy keep their old probabilities.
    """
    x_avg = tree.realization_probabilities(average_reach)
    x_br = tree.realization_probabilities(tree.reach_probabilities(best_resp))
    w_avg = ((1 - alpha) * x_avg)[:, None]
    w_br = (alpha * x_br)[:, None]
    total = w_avg + w_br
    mixed = (w_avg * average + w_br * best_resp) / np.where(total > 0, total, 1.0)
    return np.where(total > 0, mixed, average)


def run_xfp(tree, num_iterations, stepsize="1/T", noise=0.0, seed=0, label="XFP", log_every=250):
    """Run XFP and return the exploitability of the average policy after each iteration.

    Each iteration the new best response is mixed into the average with weight
    alpha = ``stepsize``:
      * "1/T": alpha = 1/T, so the average is exactly (1/T) * sum of the T best
        responses (the uniform starting policy only seeds the first best response).
      * a number: a constant alpha, i.e. an exponentially weighted average that
        favours recent best responses. alpha = 1 plays only the latest one.

    With ``noise`` > 0, the best responses mixed into the average are noisy (see
    ``FlatTree.best_response``); exploitability is always measured with exact
    best responses.
    """
    rng = np.random.default_rng(seed)

    def best_responses(average, reach):
        """Best responses of both players to ``average`` for the update, and the
        exploitability of ``average`` (from exact best responses)."""
        exact_0, value_0 = tree.best_response(0, average, reach)
        exact_1, value_1 = tree.best_response(1, average, reach)
        if noise > 0:
            noisy_0, _ = tree.best_response(0, average, reach, noise, rng)
            noisy_1, _ = tree.best_response(1, average, reach, noise, rng)
            return noisy_0 + noisy_1, 0.5 * (value_0 + value_1)
        # Without noise the exact best responses serve both purposes.
        return exact_0 + exact_1, 0.5 * (value_0 + value_1)

    average = uniform_policy(tree)
    reach = tree.reach_probabilities(average)
    br, _ = best_responses(average, reach)
    exploitabilities = []
    start = time.time()
    for t in range(1, num_iterations + 1):
        alpha = 1 / t if stepsize == "1/T" else float(stepsize)
        average = update_average_policy(tree, average, reach, br, alpha)
        reach = tree.reach_probabilities(average)
        br, expl = best_responses(average, reach)
        exploitabilities.append(expl)
        if log_every and (t == 1 or t % log_every == 0):
            print(f"{label:>20}  iter {t:5d}  exploitability {expl:.5f}  "
                  f"({time.time() - start:.2f}s)", flush=True)
    return exploitabilities


def save_csv(results, path):
    """One column of exploitabilities per curve, one row per iteration."""
    labels = list(results)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration"] + labels)
        for t, row in enumerate(zip(*(results[label] for label in labels)), start=1):
            writer.writerow([t, *row])


def plot_curves(results, colors, legend_loc, path):
    """Log-log plot of exploitability vs iteration, one line per curve, styled
    after Figures 1 and 2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_iterations = max(len(e) for e in results.values())
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, exploitabilities in results.items():
        ax.plot(range(1, len(exploitabilities) + 1), exploitabilities,
                color=colors[label], linewidth=1, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, num_iterations)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Exploitability")
    ax.legend(loc=legend_loc, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Figures 1 and 2: XFP in Leduc Hold'em.")
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the noisy best responses.")
    parser.add_argument("--output-dir", default="runs",
                        help="Each figure is saved to <output-dir>/xfp_figure<N>/.")
    args = parser.parse_args()

    tree = FlatTree(build_tree())
    for figure in args.figures:
        name, legend_loc, curves = FIGURES[figure]
        results = {label: run_xfp(tree, args.iterations, seed=args.seed, label=label, **kwargs)
                   for label, kwargs, _ in curves}
        colors = {label: color for label, _, color in curves}

        out_dir = os.path.join(args.output_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f"{name}.csv")
        png_path = os.path.join(out_dir, f"{name}.png")
        save_csv(results, csv_path)
        plot_curves(results, colors, legend_loc, png_path)
        print(f"Saved {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
