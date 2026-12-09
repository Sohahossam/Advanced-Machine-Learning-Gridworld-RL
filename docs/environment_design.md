# Environment Design: 6×6 Coin Maze (`CoinMazeEnv`)

## 1. Overview
`CoinMazeEnv` is a deterministic-by-default (optionally stochastic) 6×6 gridworld with static walls, collectible coins, a terminal goal, and two moving patrol obstacles on deterministic schedules. Every algorithm—Value Iteration, Policy Iteration, Tabular Q-learning, and REINFORCE—interacts with this identical environment implementation in `environment/coin_maze.py`.

## 2. Grid Layout
- **Grid Dimensions**: $6 \times 6$ cells indexed $(r, c)$ with $r, c \in \{0, 1, 2, 3, 4, 5\}$.
- **Start State**: $(0, 0)$ at obstacle phase $0$ with coin bitmask `000` (state index `0`).
- **Goal Cell**: $(5, 5)$ (terminal, success).
- **Static Walls**: $(1, 1)$, $(3, 3)$, $(4, 1)$. Attempting to move into a wall or outside the $6 \times 6$ boundary keeps the agent in place and incurs `wall_penalty`.
- **Collectible Coins**: $(0, 4)$, $(3, 0)$, $(5, 2)$ (3 coins total, tracked via a 3-bit mask `0..7`). Each coin pays `coin_reward` **at most once per episode**.
- **Moving Patrol Obstacles**:
  - **Obstacle A**: ping-pongs along row 2: $(2, 1) \leftrightarrow (2, 2) \leftrightarrow (2, 3)$ (period 4).
  - **Obstacle B**: ping-pongs along column 4: $(3, 4) \leftrightarrow (4, 4) \leftrightarrow (5, 4)$ (period 4).
  - Joint obstacle schedule period: $\text{lcm}(4, 4) = 4$ phases (`phase in {0, 1, 2, 3}`).

## 3. Markov State Encoding (`environment/state_encoder.py`)
Because moving obstacles follow a periodic schedule, including `phase` and `coin_mask` makes the environment **fully Markov**:
$$s = ((r \cdot 6 + c) \cdot 4 + \text{phase}) \cdot 8 + \text{mask}$$
- Total discrete states: $6 \times 6 \times 4 \times 8 = 1{,}152$.
- Bijective `encode(r, c, phase, mask)` and `decode(idx)` functions map cleanly between coordinates and state indices `0..1151`.
- `state_to_features()` exposes a 9-dimensional normalized `float32` vector `[r/5, c/5, one_hot(phase, 4), coin_bits(3)]`.

## 4. Action Space and Transition Rules (`environment/transition_model.py`)
- **Actions**: `0 = UP (-1, 0)`, `1 = DOWN (+1, 0)`, `2 = LEFT (0, -1)`, `3 = RIGHT (0, +1)`.
- **Simultaneous Movement & Collision Detection**:
  1. The agent attempts its move (blocked by walls/borders).
  2. Obstacles advance simultaneously from `phase` to `(phase + 1) % 4`.
  3. **Landing collision**: agent's next cell equals an obstacle's next cell.
  4. **Swap collision**: agent moves into an obstacle's old cell while that obstacle moves into the agent's old cell (head-on pass-through).
  5. Both collision types terminate the episode immediately with `collision_penalty` and `info["collision"] = True`.
- **Truncation**: Episodes terminate via `timeout = True, truncated = True, terminated = False` when `steps >= max_steps` (default `100`).

## 5. Reward Function (`environment/rewards.py`)
| Event | Default Reward |
| --- | --- |
| Regular step | `-1.0` |
| Wall / border bump (in addition to step) | `-2.0` (total `-3.0`) |
| First-time coin collection (in addition to step) | `+10.0` (total `+9.0`) |
| Reaching goal `(5, 5)` (in addition to step) | `+50.0` (total `+49.0`) |
| Obstacle collision (terminal) | `-50.0` |

## 6. Environment Variants (`configs/`)
1. `configs/original.json`: Fixed start `(0, 0, 0, 0)`, deterministic (`slip_prob=0.0`), default rewards.
2. `configs/unseen_starts.json`: Random valid non-terminal start excluding `(0, 0, 0, 0)`.
3. `configs/stochastic.json`: 20% probability of slipping uniformly to one of the other 3 actions.
4. `configs/modified_rewards.json`: Reduced coin reward (`2.0` instead of `10.0`).
