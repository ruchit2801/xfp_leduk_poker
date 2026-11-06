import argparse
import csv
import itertools
import os
import time
from collections import Counter

DECK = [0,0,1,1,2,2]
MAX_RAISES = 2

class Node:
    def __init__(self, history, player_to_act, is_terminal=False, utility=None):
        self.history = history
        self.player_to_act = player_to_act
        self.is_terminal = is_terminal
        self.utility = utility
        self.children = {} # Action -> Node
        self.chance_probs = {} # Chance nodes only: outcome -> probability

    def __repr__(self):
        return f"Node(hist='{self.history}', p={self.player_to_act}, term={self.is_terminal})"


def get_winner(p1_card, p2_card, public_card):
    if p1_card == public_card:
        return 1
    if p2_card == public_card:
        return -1

    if p1_card > p2_card:
        return 1
    if p2_card > p1_card:
        return -1

    return 0

def calculate_payoff(history, p1_card, p2_card, public_card):
    ante = 1
    p1_put_in = ante
    p2_put_in = ante

    parts = history.split('|')
    round1 = parts[1] if len(parts) > 1 else ""
    round2 = parts[3] if len(parts) > 3 else ""

    for i, action in enumerate(round1):
        player = i%2
        if action == 'b':
            if player == 0: p1_put_in = p2_put_in + 2
            else: p2_put_in = p1_put_in + 2
        elif action == 'c':
            if player == 0: p1_put_in = p2_put_in
            else: p2_put_in = p1_put_in

    for i, action in enumerate(round2):
        player = i%2
        if action == 'b':
            if player == 0: p1_put_in = p2_put_in + 4
            else: p2_put_in = p1_put_in + 4
        elif action == 'c':
            if player == 0: p1_put_in = p2_put_in
            else: p2_put_in = p1_put_in

    if history.endswith('f'):
        # The 'f' is the last action of the round, made by player (len - 1) % 2.
        folder = (len(round2) - 1) % 2 if round2 else (len(round1) - 1) % 2
        if folder == 0:
            return -p1_put_in, p1_put_in
        else:
            return p2_put_in, -p2_put_in

    winner = get_winner(p1_card, p2_card, public_card)
    pot = p1_put_in + p2_put_in

    if winner == 1:
        return pot - p1_put_in ,-(pot - p1_put_in)
    elif winner == -1:
        return -(pot - p2_put_in), pot - p2_put_in
    else:
        return 0, 0

def build_tree(history=""):
    parts = history.split('|')

    if not history:
        node = Node(history, player_to_act=-1)
        # All 30 ordered deals are equally likely; same-rank deals share a child,
        # so each child's probability is (number of deals giving it) / 30.
        deals = Counter(itertools.permutations(DECK, 2))
        total_deals = sum(deals.values())
        for (p1_card, p2_card), num_deals in deals.items():
            next_hist = f"{p1_card},{p2_card}|"
            node.children[next_hist] = build_tree(next_hist)
            node.chance_probs[next_hist] = num_deals / total_deals
        return node

    private_cards = parts[0].split(',')
    p1_card, p2_card = int(private_cards[0]), int(private_cards[1])
    round1 = parts[1]

    round1_over = (len(round1) >= 2 and round1[-1] in ['c', 'f']) or (round1 == "cc")

    if round1_over and round1[-1] != 'f' and len(parts) == 2:
        node = Node(history, player_to_act=-1)
        remaining_deck = DECK[:]
        remaining_deck.remove(p1_card)
        remaining_deck.remove(p2_card)

        # Each remaining card is equally likely, so a rank's probability is
        # (copies of it left) / (cards left).
        for pub_card, num_copies in Counter(remaining_deck).items():
            next_hist = f"{history}|{pub_card}|"
            node.children[str(pub_card)] = build_tree(next_hist)
            node.chance_probs[str(pub_card)] = num_copies / len(remaining_deck)
        return node

    # Round 2 ends on a check-check or a call ('c' after at least one action).
    if history.endswith('f') or (len(parts) == 4 and len(parts[3]) >= 2 and parts[3].endswith('c')):
        pub_card = int(parts[2]) if len(parts) > 2 else None
        payoff = calculate_payoff(history, p1_card, p2_card, pub_card)
        return Node(history, player_to_act=None, is_terminal=True, utility=payoff)

    current_round = round1 if len(parts) == 2 else parts[3]
    player = len(current_round) % 2
    node = Node(history, player_to_act=player)

    if 'b' in current_round:
        node.children['f'] = build_tree(history + 'f')
        node.children['c'] = build_tree(history + 'c')
    else:
        node.children['c'] = build_tree(history + 'c')

    if current_round.count('b') < MAX_RAISES:
        node.children['b'] = build_tree(history + 'b')

    return node


# ---------------------------------------------------------------------------
# Full-width extensive-form fictitious play (XFP), Heinrich & Silver (2016).
#
# A policy is a dict: information-set key -> {action: probability}, holding the
# information sets of both players.
# ---------------------------------------------------------------------------

def information_set_key(node):
    """What the acting player knows: their own card, the public card and the
    betting so far, but not the opponent's card."""
    parts = node.history.split('|')
    own_card = parts[0].split(',')[node.player_to_act]
    return f"{node.player_to_act}|{own_card}|" + '|'.join(parts[1:])


def index_tree(root):
    """Give every node its depth and every decision node its information-set key.

    Returns:
        Dict mapping information-set key -> list of the decision nodes in it.
    """
    infosets = {}

    def visit(node, depth):
        node.depth = depth
        if not node.is_terminal and node.player_to_act != -1:
            node.infoset = information_set_key(node)
            infosets.setdefault(node.infoset, []).append(node)
        for child in node.children.values():
            visit(child, depth + 1)

    visit(root, 0)
    return infosets


def uniform_policy(infosets):
    """Uniform-random probabilities over the legal actions at every information set."""
    policy = {}
    for key, nodes in infosets.items():
        actions = list(nodes[0].children)
        policy[key] = {a: 1.0 / len(actions) for a in actions}
    return policy


def best_response(root, infosets, player, policy):
    """Exact best response of ``player`` to the opponent's part of ``policy``.

    Returns:
        (best_response_policy, value): a deterministic policy over ``player``'s
        information sets, and its expected payoff against the opponent.
    """
    # 1. Top-down: probability of reaching each node through chance and the
    #    opponent's actions only. The best responder's own actions are excluded,
    #    because they are what we are choosing.
    reach = {}

    def visit(node, prob):
        reach[node] = prob
        if node.is_terminal:
            return
        for action, child in node.children.items():
            if node.player_to_act == -1:
                visit(child, prob * node.chance_probs[action])
            elif node.player_to_act == player:
                visit(child, prob)
            else:
                visit(child, prob * policy[node.infoset][action])

    visit(root, 1.0)

    # 2. Bottom-up: decide the deepest information sets first, so that the value
    #    of each action only depends on decisions further down that are already made.
    br_actions = {}
    values = {}

    def value(node):
        if node in values:
            return values[node]
        if node.is_terminal:
            v = node.utility[player]
        elif node.player_to_act == -1:
            v = sum(p * value(node.children[o]) for o, p in node.chance_probs.items())
        elif node.player_to_act == player:
            v = value(node.children[br_actions[node.infoset]])
        else:
            v = sum(p * value(node.children[a]) for a, p in policy[node.infoset].items())
        values[node] = v
        return v

    own_infosets = [k for k, nodes in infosets.items() if nodes[0].player_to_act == player]
    for key in sorted(own_infosets, key=lambda k: -infosets[k][0].depth):
        nodes = infosets[key]
        best_action, best_value = None, float('-inf')
        # One action for the whole information set: weight each node (one per
        # possible opponent card) by how likely it is to be reached.
        # Ties go to the first action (f, c, b). Values closer than 1e-9 count as
        # tied, so floating-point round-off cannot pick between equally good actions.
        for action in nodes[0].children:
            v = sum(reach[n] * value(n.children[action]) for n in nodes)
            if v > best_value + 1e-9:
                best_action, best_value = action, v
        br_actions[key] = best_action

    br_policy = {key: {a: float(a == br_actions[key]) for a in infosets[key][0].children}
                 for key in own_infosets}
    return br_policy, value(root)


def realization_probabilities(root, policy):
    """x(s) for every information set s: the product of the acting player's own
    action probabilities on the path to s (chance and opponent excluded)."""
    x = {}

    def visit(node, own_reach):
        if node.is_terminal:
            return
        if node.player_to_act == -1:
            for child in node.children.values():
                visit(child, own_reach)
            return
        p = node.player_to_act
        x[node.infoset] = own_reach[p]
        for action, child in node.children.items():
            next_reach = list(own_reach)
            next_reach[p] *= policy[node.infoset][action]
            visit(child, next_reach)

    visit(root, [1.0, 1.0])
    return x


def update_average_policy(root, average, best_resp, alpha):
    """Equation (1): mix ``best_resp`` into ``average`` with weight ``alpha``,
    weighting each strategy by how likely it is to reach each information set:

        new(s, a) ∝ (1 - alpha) x_avg(s) avg(s, a) + alpha x_br(s) br(s, a)
    """
    x_avg = realization_probabilities(root, average)
    x_br = realization_probabilities(root, best_resp)
    new_average = {}
    for key, probs in average.items():
        w_avg = (1 - alpha) * x_avg[key]
        w_br = alpha * x_br[key]
        total = w_avg + w_br
        if total == 0:  # neither strategy reaches this information set
            new_average[key] = dict(probs)
        else:
            new_average[key] = {a: (w_avg * probs[a] + w_br * best_resp[key][a]) / total
                                for a in probs}
    return new_average


def exploitability(root, infosets, policy):
    """0.5 * [u_0(BR(pi_1), pi_1) + u_1(pi_0, BR(pi_0))]."""
    _, value_0 = best_response(root, infosets, 0, policy)
    _, value_1 = best_response(root, infosets, 1, policy)
    return 0.5 * (value_0 + value_1)


def run_xfp(num_iterations, paper_stepsize=False, log_every=50):
    """Run XFP and return the exploitability of the average policy after each iteration.

    By default the new best response is mixed in with weight 1/(T+1), as in
    OpenSpiel's XFPSolver: the initial uniform policy counts as one of the
    averaged strategies. With ``paper_stepsize`` the weight is 1/T, so the
    average is exactly (1/T) * sum of the T best responses, as in the paper.
    """
    root = build_tree()
    infosets = index_tree(root)
    average = uniform_policy(infosets)
    exploitabilities = []
    start = time.time()
    for t in range(1, num_iterations + 1):
        # Both players best-respond to the averages from the previous iteration.
        br_0, _ = best_response(root, infosets, 0, average)
        br_1, _ = best_response(root, infosets, 1, average)
        alpha = 1 / t if paper_stepsize else 1 / (t + 1)
        average = update_average_policy(root, average, {**br_0, **br_1}, alpha)
        exploitabilities.append(exploitability(root, infosets, average))
        if t == 1 or t % log_every == 0:
            print(f"iter {t:5d}  exploitability {exploitabilities[-1]:.5f}  "
                  f"({time.time() - start:.0f}s)", flush=True)
    return exploitabilities


def save_csv(exploitabilities, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "exploitability"])
        for t, e in enumerate(exploitabilities, start=1):
            writer.writerow([t, e])


def load_csv(path):
    """Exploitability column of a CSV written by ``save_csv``, or None if missing."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return [float(row["exploitability"]) for row in csv.DictReader(f)]


def plot_exploitability(exploitabilities, path, reference=None):
    """Log-log plot of exploitability vs iteration, styled after Figure 1.
    ``reference`` (e.g. the OpenSpiel run) is drawn as a dashed line if given."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(range(1, len(exploitabilities) + 1), exploitabilities,
            color="red", label="XFP from scratch, stepsize 1/T")
    if reference:
        ax.plot(range(1, len(reference) + 1), reference, color="black",
                linestyle="--", linewidth=1, label="OpenSpiel XFPSolver")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, len(exploitabilities))
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Exploitability")
    ax.set_title("Full-width fictitious play in Leduc Hold'em")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="XFP on Leduc Hold'em, from scratch.")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output-dir", default=os.path.join("runs", "xfp_scratch"))
    parser.add_argument("--paper-stepsize", action="store_true",
                        help="Mix with weight 1/T (paper) instead of 1/(T+1) (OpenSpiel).")
    parser.add_argument("--compare-csv", default=os.path.join("runs", "xfp", "xfp_exploitability.csv"),
                        help="OpenSpiel run to overlay on the plot, if the file exists.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    exploitabilities = run_xfp(args.iterations, paper_stepsize=args.paper_stepsize)

    csv_path = os.path.join(args.output_dir, "xfp_exploitability.csv")
    png_path = os.path.join(args.output_dir, "xfp_exploitability.png")
    save_csv(exploitabilities, csv_path)
    reference = load_csv(args.compare_csv)
    plot_exploitability(exploitabilities, png_path,
                        reference[:len(exploitabilities)] if reference else None)
    print(f"Saved {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
