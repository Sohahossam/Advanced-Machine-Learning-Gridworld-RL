import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
import rl_env as E

COL = {"wall": "#4a4a4a", "goal": "#4caf50", "coin": "#ffc107",
       "obs": "#e53935", "agent": "#1e88e5", "path": "#e53935"}


def draw_frame(ax, state, title="", show_paths=False):
    r, c, phase, mask = state
    ax.clear()
    ax.set_xlim(0, E.N)
    ax.set_ylim(E.N, 0)                       # row 0 on top, like the arrays
    ax.set_aspect("equal")
    ax.set_xticks(range(E.N + 1))
    ax.set_yticks(range(E.N + 1))
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.grid(True, color="#cccccc")

    for wr, wc in E.WALLS:
        ax.add_patch(Rectangle((wc, wr), 1, 1, color=COL["wall"]))
    ax.add_patch(Rectangle((E.GOAL[1], E.GOAL[0]), 1, 1, color=COL["goal"]))
    ax.text(E.GOAL[1] + .5, E.GOAL[0] + .5, "G", ha="center", va="center",
            color="white", fontsize=16, weight="bold")

    for (cr, cc), bit in E.COIN_BIT.items():
        if not (mask >> bit) & 1:
            ax.add_patch(Circle((cc + .5, cr + .5), .22, color=COL["coin"]))

    if show_paths:                            # faint line showing each patrol route
        for path in E.PATROLS:
            ax.plot([p[1] + .5 for p in path], [p[0] + .5 for p in path],
                    "--", color=COL["path"], alpha=.5)

    for orow, ocol in E.OBS_AT[phase]:
        ax.add_patch(Rectangle((ocol + .15, orow + .15), .7, .7, color=COL["obs"]))
    ax.add_patch(Circle((c + .5, r + .5), .3, color=COL["agent"]))
    ax.set_title(title, fontsize=10)


def save_map(path="map.png"):
    """Level layout at phase 0 with the patrol routes drawn in."""
    fig, ax = plt.subplots(figsize=(5, 5.4))
    draw_frame(ax, (E.START[0], E.START[1], 0, 0),
               "Coin Maze, phase 0\nblue agent | red obstacles | yellow coins | green goal",
               show_paths=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def animate_episode(policy_fn, path="episode.gif", max_steps=100, fps=3, env=None):
    """Run one episode with policy_fn and save it as a GIF. Returns a small summary dict."""
    env = env or E.CoinMazeEnv(max_steps=max_steps)
    s = env.reset()
    frames = [(env.state, 0, 0.0, None)]       # (state, step, total reward, last action)
    total, info, done = 0.0, {}, False
    while not done:
        a = int(policy_fn(s))
        s, r, done, info = env.step(a)
        total += r
        frames.append((env.state, env.steps, total, a))

    fig, ax = plt.subplots(figsize=(5, 5.4))

    def update(i):
        st, step, tot, act = frames[i]
        name = E.ACTION_NAMES[act] if act is not None else "-"
        end = ""
        if i == len(frames) - 1:
            end = "  GOAL!" if info["success"] else ("  CRASH" if info["collision"] else "  TIMEOUT")
        draw_frame(ax, st, f"step {step}   action {name}   reward {tot:.0f}{end}")

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 // fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return {"steps": env.steps, "reward": total, "coins": info["coins"],
            "success": info["success"], "collision": info["collision"]}
