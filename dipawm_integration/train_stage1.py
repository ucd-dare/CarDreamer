r"""Stage 1 DiPA-WM training on a CarDreamer task.

Needs one Python 3.10 env with CarDreamer and DiPA-WM installed, and a running CARLA server.

    python -m dipawm_integration.train_stage1 --task dipawm_right_turn_simple --experiment-name cardreamer-s1 \
        --set train_steps=20000 --env.world.carla_port 2000

Flags this script does not know are CarDreamer config overrides (CarDreamer rejects unknown
ones). Any ``Stage1Config`` field can be set with ``--set field=value`` (value parsed as a Python
literal; unknown fields are an error). Architecture fields must match the checkpoints used in
later stages. ``--init-world-model-checkpoint`` starts from a Stage 0 checkpoint; omit it to
train the world model from scratch on the environment's own data.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
from pathlib import Path

from dipawm.config import Stage1Config
from dipawm.envs import GymEnv
from dipawm.trainers import run_stage1

from .env import CarDreamerEnv


def parse_overrides(pairs: list[str]) -> dict:
    fields = {f.name: f for f in dataclasses.fields(Stage1Config)}
    overrides = {}
    for pair in pairs:
        name, sep, raw = pair.partition("=")
        if not sep or name not in fields:
            raise SystemExit(f"--set expects field=value with a Stage1Config field, got {pair!r}")
        try:
            overrides[name] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            overrides[name] = raw  # bare strings such as device=cuda
        if "Path" in str(fields[name].type):
            overrides[name] = Path(overrides[name])
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="dipawm_right_turn_simple")
    parser.add_argument("--experiment-name", default="cardreamer-stage1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-world-model-checkpoint", type=Path, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="FIELD=VALUE")
    args, cardreamer_args = parser.parse_known_args()

    # Imported here so that --help works without carla / car_dreamer.
    from .task import make_task_env

    env = GymEnv(CarDreamerEnv(make_task_env(args.task, cardreamer_args)))
    try:
        config = Stage1Config(
            experiment_name=args.experiment_name,
            env_id=args.task,
            seed=args.seed,
            init_world_model_checkpoint=args.init_world_model_checkpoint,
        )
        config = dataclasses.replace(config, **parse_overrides(args.overrides))
        run_stage1(config, env=env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
