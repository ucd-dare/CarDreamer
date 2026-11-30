r"""Collect a DiPA-WM offline dataset from a CarDreamer task, driven by CARLA's BasicAgent.

Needs one Python 3.10 env with CarDreamer and DiPA-WM installed, and a running CARLA server.

    python -m dipawm_integration.collect_offline --task dipawm_right_turn_simple --episodes 3 \
        --output datasets/right_turn_simple.pt

The expert acts through the same env as training, so observations, rewards and terminal
conditions are the same, and each recorded action is the one the env applied. The output is the
format read by DiPA-WM's ``load_offline_episodes``; it is rewritten after every episode, so an
interrupted run keeps the finished ones. An existing output file is never overwritten.

Flags this script does not know are CarDreamer config overrides (e.g. ``--env.world.carla_port``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from dipawm.data import load_offline_episodes

from .env import TERMINATING, TIME_LIMIT, CarDreamerEnv


def collect_episode(env: CarDreamerEnv, make_expert: Callable[[], Any], seed: int) -> tuple[dict, dict]:
    """Drive one episode with a fresh expert.

    Returns the episode (``states [T+1, obs]``, ``actions [T, act]``, ``rewards [T]``,
    ``dones [T]``, where done means terminated, not time limit) and a summary for checking it.
    """
    obs, _ = env.reset(seed=seed)
    expert = make_expert()
    states, actions, rewards, dones, waypoint_distances = [obs], [], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_from_control(expert.run_step())
        obs, reward, terminated, truncated, info = env.step(action)
        states.append(obs)
        actions.append(action)
        rewards.append(reward)
        dones.append(float(terminated))
        waypoint_distances.append(info["wpt_dis"])

    episode = {
        "states": torch.from_numpy(np.stack(states)),
        "actions": torch.from_numpy(np.stack(actions)),
        "rewards": torch.tensor(rewards, dtype=torch.float32),
        "dones": torch.tensor(dones, dtype=torch.float32),
    }
    summary = {
        "ended_by": [flag for flag in (*TERMINATING, TIME_LIMIT) if info[flag]],
        "steps": len(actions),
        "return": float(sum(rewards)),
        # Observation element 0 is the forward speed (features.py).
        "mean_forward_speed": float(np.mean([state[0] for state in states[1:]])),
        "max_waypoint_distance": float(max(waypoint_distances)),
    }
    return episode, summary


def save_dataset(episodes: list[dict], path: Path) -> None:
    """Replace ``path`` in one step, so it is never left half written."""
    partial = path.with_name(path.name + ".partial")
    torch.save({"episodes": episodes}, partial)
    os.replace(partial, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="dipawm_right_turn_simple")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="episode i is reset with seed + i")
    args, cardreamer_args = parser.parse_known_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose another --output")

    # Imported here so that --help works without carla / car_dreamer.
    from .task import make_task_env

    task_env = make_task_env(args.task, cardreamer_args)
    env = CarDreamerEnv(task_env)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    episodes: list[dict] = []
    try:
        for index in range(args.episodes):
            episode, summary = collect_episode(env, task_env.unwrapped.make_expert, seed=args.seed + index)
            episodes.append(episode)
            save_dataset(episodes, args.output)
            print(
                f"[collect] episode {index + 1}/{args.episodes}: ended by {', '.join(summary['ended_by'])} | "
                f"steps {summary['steps']} | return {summary['return']:.1f} | "
                f"mean forward speed {summary['mean_forward_speed']:.2f} m/s | "
                f"max waypoint distance {summary['max_waypoint_distance']:.2f} m"
            )
    finally:
        env.close()

    loaded = load_offline_episodes(args.output)
    transitions = sum(episode.actions.shape[0] for episode in loaded)
    print(f"[collect] saved {len(loaded)} episodes, {transitions} transitions to {args.output}")


if __name__ == "__main__":
    main()
