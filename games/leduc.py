# Leduc Hold'em and its 30-dim information-state encoding (Heinrich & Silver, 2016, Section 4.2).
#
# Deck J J Q Q K K (ranks 0, 1, 2). Each player antes 1 and gets one private card. Two betting rounds with bet
# sizes 2 and 4, at most 2 raises per round, player 0 acts first in both. The public card is revealed after
# round 1. A pair with the public card wins, otherwise the higher card, equal ranks split.
#
# Encoding: private card one-hot (3) + public card one-hot (3) + betting history (24), where the betting history
# is a {player, round, raises before the action, call/raise} tensor of shape 2 x 2 x 3 x 2. Folds are not encoded
# because a fold ends the hand.

import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
DECK = (0, 0, 1, 1, 2, 2)
BET_SIZES = (2, 4)
MAX_RAISES = 2
ENCODING_SIZE = 30
NUM_ACTIONS = 3


class LeducState:
    def __init__(self, private_cards, public_card):
        self.private_cards = private_cards
        self.hidden_public_card = public_card    # dealt up front, only visible in round 2
        self.round = 0
        self.contributions = [1, 1]
        self.num_raises = 0
        self.round_actions = [[], []]            # per round: (player, raises before, action)
        self.current_player = 0
        self.folded_player = None
        self.terminal = False

    def is_terminal(self):
        return self.terminal

    def legal_actions_mask(self):
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        if self.terminal:
            return mask
        p = self.current_player
        mask[FOLD] = self.contributions[p] < self.contributions[1 - p]
        mask[CALL] = True
        mask[RAISE] = self.num_raises < MAX_RAISES
        return mask

    def legal_actions(self):
        return [int(a) for a in np.flatnonzero(self.legal_actions_mask())]

    def apply_action(self, action):
        p = self.current_player
        actions = self.round_actions[self.round]
        actions.append((p, self.num_raises, action))

        if action == FOLD:
            self.folded_player = p
            self.terminal = True
        elif action == RAISE:
            self.contributions[p] = self.contributions[1 - p] + BET_SIZES[self.round]
            self.num_raises += 1
            self.current_player = 1 - p
        else:
            # A call ends the round, except as the round's first action (a check).
            self.contributions[p] = self.contributions[1 - p]
            if len(actions) == 1:
                self.current_player = 1 - p
            elif self.round == 0:
                self.round, self.num_raises, self.current_player = 1, 0, 0
            else:
                self.terminal = True

    def returns(self):
        loser = self.folded_player
        if loser is None:
            c0, c1 = self.private_cards
            public = self.hidden_public_card
            if c0 == c1:
                return np.zeros(2, dtype=np.float32)
            if c0 == public or c1 == public:
                loser = 1 if c0 == public else 0
            else:
                loser = 1 if c0 > c1 else 0
        result = np.zeros(2, dtype=np.float32)
        result[loser] = -self.contributions[loser]
        result[1 - loser] = self.contributions[loser]
        return result

    def information_state_tensor(self, player):
        x = np.zeros(ENCODING_SIZE, dtype=np.float32)
        x[self.private_cards[player]] = 1
        if self.round == 1:
            x[3 + self.hidden_public_card] = 1
        for r, actions in enumerate(self.round_actions):
            for actor, raises_before, action in actions:
                if action != FOLD:
                    x[6 + ((actor * 2 + r) * 3 + raises_before) * 2 + action - 1] = 1
        return x


def new_state(rng=None, cards=None):
    """Deal a hand: cards = (player 0's card, player 1's card, public card), drawn from DECK if not given."""
    if cards is None:
        cards = [DECK[i] for i in rng.choice(len(DECK), size=3, replace=False)]
    return LeducState((cards[0], cards[1]), cards[2])
