from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .agent import QLearningAgent


@dataclass(frozen=True)
class EpisodeMetrics:
    episode: int
    reward: float
    steps: int
    success: bool
    coins: int = 0
    collision: bool = False
    timeout: bool = False


@dataclass
class SeedRun:
    seed: int
    metrics: list[EpisodeMetrics]
    q_table: dict[Hashable, dict[Hashable, float]]
    training_time: float = 0.0
    agent: QLearningAgent | None = None


@dataclass
class TrainingExperiment:
    parameters: dict[str, Any]
    runs: list[SeedRun]


def train_across_seeds(
    env_factory: Callable[[], Any],
    actions: Sequence[Hashable] = (0, 1, 2, 3),
    *,
    episodes: int,
    seeds: Sequence[int],
    max_steps: int,
    agent_parameters: Mapping[str, Any] | None = None,
) -> TrainingExperiment:
    """Train one fresh agent/environment pair per seed.

    Observations are used as-is as Q-table keys. Environments must therefore
    return hashable states that preserve any dynamic variables needed for the
    Markov state, such as obstacle positions and movement phases.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    parameters = dict(agent_parameters or {})
    runs: list[SeedRun] = []
    for seed in seeds:
        env = env_factory()
        agent = QLearningAgent(actions, seed=seed, **parameters)
        metrics: list[EpisodeMetrics] = []
        start_time = time.perf_counter()

        try:
            for episode in range(episodes):
                state, _ = _reset(env, seed if episode == 0 else None)
                total_reward = 0.0
                steps = 0
                success = False
                coins = 0
                collision = False
                timeout = False

                for steps in range(1, max_steps + 1):
                    action = agent.select_action(state, explore=True)
                    next_state, reward, terminated, truncated, info = _step(
                        env, action
                    )
                    agent.update(
                        state,
                        action,
                        reward,
                        next_state,
                        terminated=terminated,
                    )
                    total_reward += reward
                    state = next_state

                    if terminated or truncated:
                        success = bool(info.get("success", terminated and not truncated))
                        coins = int(info.get("coins", 0))
                        collision = bool(info.get("collision", False))
                        timeout = bool(info.get("timeout", truncated))
                        break

                metrics.append(
                    EpisodeMetrics(
                        episode=episode + 1,
                        reward=total_reward,
                        steps=steps,
                        success=success,
                        coins=coins,
                        collision=collision,
                        timeout=timeout,
                    )
                )
                agent.decay_exploration()
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()

        elapsed = time.perf_counter() - start_time
        agent.training_time = elapsed
        agent.metadata = {
            "algorithm": "q_learning",
            "seed": seed,
            "episodes": episodes,
            "max_steps": max_steps,
            "training_time": elapsed,
            **parameters,
        }
        runs.append(
            SeedRun(
                seed=seed,
                metrics=metrics,
                q_table=agent.q_table,
                training_time=elapsed,
                agent=agent,
            )
        )

    return TrainingExperiment(parameters=parameters, runs=runs)


def evaluate_frozen_policy(
    agent: QLearningAgent,
    env_factory: Callable[[], Any],
    *,
    episodes: int,
    seed_start: int,
    max_steps: int,
) -> list[EpisodeMetrics]:
    """Evaluate a frozen Q-learning policy (explore=False) on held-out episodes."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    env = env_factory()
    results: list[EpisodeMetrics] = []
    try:
        for idx in range(episodes):
            state, _ = _reset(env, seed_start + idx)
            total_reward = 0.0
            steps = 0
            success = False
            coins = 0
            collision = False
            timeout = False

            for steps in range(1, max_steps + 1):
                action = agent.select_action(state, explore=False)
                next_state, reward, terminated, truncated, info = _step(env, action)
                total_reward += reward
                state = next_state
                if terminated or truncated:
                    success = bool(info.get("success", terminated and not truncated))
                    coins = int(info.get("coins", 0))
                    collision = bool(info.get("collision", False))
                    timeout = bool(info.get("timeout", truncated))
                    break

            results.append(
                EpisodeMetrics(
                    episode=idx + 1,
                    reward=total_reward,
                    steps=steps,
                    success=success,
                    coins=coins,
                    collision=collision,
                    timeout=timeout,
                )
            )
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    return results


def run_hyperparameter_search(
    env_factory: Callable[[], Any],
    actions: Sequence[Hashable],
    parameter_sets: Sequence[Mapping[str, Any]],
    *,
    episodes: int,
    seeds: Sequence[int],
    max_steps: int,
) -> list[TrainingExperiment]:
    """Run each parameter configuration over the same seeds."""
    if not parameter_sets:
        raise ValueError("parameter_sets must contain at least one configuration")
    return [
        train_across_seeds(
            env_factory,
            actions,
            episodes=episodes,
            seeds=seeds,
            max_steps=max_steps,
            agent_parameters=parameters,
        )
        for parameters in parameter_sets
    ]


def _reset(env: Any, seed: int | None) -> tuple[Hashable, Mapping[str, Any]]:
    if seed is None:
        result = env.reset()
    else:
        try:
            parameters = inspect.signature(env.reset).parameters.values()
        except (TypeError, ValueError):
            parameters = ()
        accepts_seed = any(
            parameter.name == "seed"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        result = env.reset(seed=seed) if accepts_seed else env.reset()
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
        state, info = result
    else:
        state, info = result, {}
    hash(state)
    return state, info


def _step(
    env: Any, action: Hashable
) -> tuple[Hashable, float, bool, bool, Mapping[str, Any]]:
    result = env.step(action)
    if not isinstance(result, tuple):
        raise TypeError("env.step() must return a tuple")

    if len(result) == 5:
        state, reward, terminated, truncated, info = result
    elif len(result) == 4:
        state, reward, done, info = result
        if not isinstance(info, Mapping):
            raise TypeError("env.step() info must be a mapping")
        truncated = bool(info.get("truncated", info.get("timeout", False)))
        terminated = bool(info.get("terminated", bool(done) and not truncated))
    else:
        raise ValueError("env.step() must return 4 or 5 values")

    hash(state)
    if not isinstance(info, Mapping):
        raise TypeError("env.step() info must be a mapping")
    return state, float(reward), bool(terminated), bool(truncated), info
