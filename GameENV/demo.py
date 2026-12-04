import argparse
import numpy as np
import rl_env as E
from visualize import animate_episode, save_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", help="path to a .npy greedy policy")
    p.add_argument("--out", default="episode.gif", help="where to save the GIF")
    p.add_argument("--map", action="store_true", help="just save map.png and quit")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.map:
        save_map("map.png")
        print("saved map.png")
        return

    if args.policy:
        table = np.load(args.policy)
        assert table.shape == (E.N_STATES,), f"policy must have shape ({E.N_STATES},)"
        policy_fn = lambda s: int(table[s])
        name = args.policy
    else:
        rng = np.random.default_rng(args.seed)
        policy_fn = lambda s: int(rng.integers(E.N_ACTIONS))
        name = "random agent"

    # text version first
    env = E.CoinMazeEnv()
    s = env.reset()
    env.render()
    done = False
    while not done:
        s, r, done, info = env.step(policy_fn(s))
        env.render()

    # gif version (same policy, fresh episode)
    stats = animate_episode(policy_fn, args.out)
    print(f"{name}: {stats}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
