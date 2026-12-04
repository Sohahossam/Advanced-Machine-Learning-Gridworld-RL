from math import lcm
import numpy as np

# ------------------------------------------------------------------
# 1. settings
# ------------------------------------------------------------------
N = 6                                   # grid is N x N, cells are (row, col)
START = (0, 0)
GOAL = (5, 5)
WALLS = {(1, 1), (3, 3), (4, 1)}        # fixed obstacles
COINS = [(0, 4), (3, 0), (5, 2)]        # collectibles

# each moving obstacle walks along its path and bounces back at the ends
PATROLS = [
    [(2, 1), (2, 2), (2, 3)],           # obstacle A: left <-> right on row 2
    [(3, 4), (4, 4), (5, 4)],           # obstacle B: up <-> down on column 4
]

STEP_PENALTY = -1.0                     # every move costs a little
WALL_PENALTY = -2.0                     # extra cost for bumping a wall / the border
COIN_REWARD = 10.0
GOAL_REWARD = 50.0
COLLISION_PENALTY = -50.0               # hit a moving obstacle (episode ends)

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
N_ACTIONS = 4
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# ------------------------------------------------------------------
# 2. helpers
# ------------------------------------------------------------------
N_COINS = len(COINS)
COIN_BIT = {pos: i for i, pos in enumerate(COINS)}   # coin cell -> bit in the mask
MASKS = 1 << N_COINS


def _patrol_pos(path, t):
    """Where an obstacle is at time t (ping-pong along its path)."""
    period = 2 * (len(path) - 1)
    i = t % period
    if i >= len(path):
        i = period - i
    return path[i]


# the whole obstacle movement repeats after PHASES steps
PHASES = lcm(*[2 * (len(p) - 1) for p in PATROLS])
OBS_AT = [tuple(_patrol_pos(p, t) for p in PATROLS) for t in range(PHASES)]

# a state is (row, col, phase, coin_mask). phase is part of the state on purpose:
# the obstacles move on a fixed schedule, so (position, phase, mask) is Markov
# and Value Iteration gets a real transition model.
N_STATES = N * N * PHASES * MASKS


def encode(r, c, phase, mask):
    return ((r * N + c) * PHASES + phase) * MASKS + mask


def decode(idx):
    mask = idx % MASKS
    idx //= MASKS
    phase = idx % PHASES
    idx //= PHASES
    return idx // N, idx % N, phase, mask


def is_terminal(state):
    r, c, phase, _ = state
    return (r, c) == GOAL or (r, c) in OBS_AT[phase]


# ------------------------------------------------------------------
# 3. the game rules (pure function, no randomness)
# ------------------------------------------------------------------
def transition(state, action):
    """Return (next_state, reward, done) for taking `action` in `state`."""
    if is_terminal(state):
        return state, 0.0, True

    r, c, phase, mask = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    reward = STEP_PENALTY

    # walls and the border just block the move
    if not (0 <= nr < N and 0 <= nc < N) or (nr, nc) in WALLS:
        nr, nc = r, c
        reward += WALL_PENALTY

    # obstacles move at the same time as the agent
    new_phase = (phase + 1) % PHASES
    old_obs, new_obs = OBS_AT[phase], OBS_AT[new_phase]

    # collision 1: agent lands on an obstacle
    hit = (nr, nc) in new_obs
    # collision 2: agent and obstacle swap cells (they would pass through each other)
    for i in range(len(PATROLS)):
        if old_obs[i] == (nr, nc) and new_obs[i] == (r, c):
            hit = True
    if hit:
        return (nr, nc, new_phase, mask), COLLISION_PENALTY, True

    # coin: only pays the first time
    if (nr, nc) in COIN_BIT and not (mask >> COIN_BIT[(nr, nc)]) & 1:
        mask |= 1 << COIN_BIT[(nr, nc)]
        reward += COIN_REWARD

    # goal
    if (nr, nc) == GOAL:
        return (nr, nc, new_phase, mask), reward + GOAL_REWARD, True

    return (nr, nc, new_phase, mask), reward, False


# ------------------------------------------------------------------
# 4. full model for Value Iteration
# ------------------------------------------------------------------
def build_model():
    """
    Returns three arrays of shape (N_STATES, N_ACTIONS):
      next_state[s, a]  index of the state we end up in
      reward[s, a]      reward we get
      done[s, a]        True if the episode ends
    The game is deterministic, so P(next_state | s, a) = 1.
    """
    nxt = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
    rew = np.zeros((N_STATES, N_ACTIONS))
    done = np.zeros((N_STATES, N_ACTIONS), dtype=bool)
    for s in range(N_STATES):
        st = decode(s)
        for a in range(N_ACTIONS):
            ns, r, d = transition(st, a)
            nxt[s, a], rew[s, a], done[s, a] = encode(*ns), r, d
    return nxt, rew, done


# ------------------------------------------------------------------
# 5. the environment
# ------------------------------------------------------------------
class CoinMazeEnv:
    """
    Usage
        env = CoinMazeEnv()
        s = env.reset()                      # state index (int)
        s, r, done, info = env.step(action)  # action in {0,1,2,3}

    random_start=True starts every episode from a random free cell and
    phase, which gives different evaluation episodes for greedy agents.
    """

    def __init__(self, max_steps=100, random_start=False, seed=None):
        self.max_steps = max_steps
        self.random_start = random_start
        self.rng = np.random.default_rng(seed)
        self.n_states = N_STATES
        self.n_actions = N_ACTIONS
        self.state = None
        self.steps = 0

    def reset(self):
        self.steps = 0
        if self.random_start:
            while True:
                r, c = self.rng.integers(N), self.rng.integers(N)
                phase = int(self.rng.integers(PHASES))
                st = (int(r), int(c), phase, 0)
                if (r, c) not in WALLS and not is_terminal(st):
                    break
            self.state = st
        else:
            self.state = (START[0], START[1], 0, 0)
        return encode(*self.state)

    def step(self, action):
        assert self.state is not None, "call reset() first"
        self.state, reward, done = transition(self.state, int(action))
        self.steps += 1
        r, c, phase, mask = self.state
        success = (r, c) == GOAL
        collision = (not success) and (r, c) in OBS_AT[phase]
        timeout = (not done) and self.steps >= self.max_steps
        info = {
            "success": success,
            "collision": collision,
            "timeout": timeout,
            "coins": bin(mask).count("1"),
        }
        return encode(*self.state), reward, done or timeout, info

    def features(self):
        """
        Small float vector for function approximation / policy gradient:
        [row, col] scaled to 0..1, one-hot phase, one bit per coin.
        (A one-hot of the state index also works, see N_STATES.)
        """
        r, c, phase, mask = self.state
        f = [r / (N - 1), c / (N - 1)]
        f += [1.0 if phase == p else 0.0 for p in range(PHASES)]
        f += [float((mask >> i) & 1) for i in range(N_COINS)]
        return np.array(f, dtype=np.float32)

    def render(self):
        """Print the grid in the terminal. A agent, X obstacle, # wall, $ coin, G goal."""
        r, c, phase, mask = self.state
        grid = [["." for _ in range(N)] for _ in range(N)]
        for wr, wc in WALLS:
            grid[wr][wc] = "#"
        for (cr, cc), bit in COIN_BIT.items():
            if not (mask >> bit) & 1:
                grid[cr][cc] = "$"
        grid[GOAL[0]][GOAL[1]] = "G"
        for orow, ocol in OBS_AT[phase]:
            grid[orow][ocol] = "X"
        grid[r][c] = "A"
        print("\n".join(" ".join(row) for row in grid))
        print(f"step {self.steps}  phase {phase}  coins {bin(mask).count('1')}/{N_COINS}\n")
