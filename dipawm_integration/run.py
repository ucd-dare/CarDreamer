r"""Run a DiPA-WM stage on a CarDreamer task.

Needs one Python 3.10 env with CarDreamer and DiPA-WM installed. Stages that use the env also
need a running CARLA server.

    python -m dipawm_integration.run stage1 --task dipawm_right_turn_simple \
        --set init_world_model_checkpoint=PATH --set train_steps=20000 --env.world.carla_port 2001

Every setting is ``--set field=value`` on the stage's DiPA-WM config class; fields that are not
set keep that class's default, except ``experiment_name`` (``cardreamer-<stage>``). ``--task``
sets ``env_id``. Lists are written as Python literals (``"imagination_sampling_schedule=[1.0, 0.0]"``)
and optional fields accept ``None``.

``world_model``, ``diffusion_pretrain`` and ``warmstart`` with ``eval_episodes=0`` run offline.
Every other run starts the CarDreamer env, and flags this script does not know are CarDreamer
config overrides (CarDreamer rejects unknown ones). Offline data collection is in
``collect_offline``.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, Callable

from dipawm.config import (
    BaselineDsrlConfig,
    BaselineFpoConfig,
    DiffusionPretrainConfig,
    EvalConfig,
    GaussianDirectPGConfig,
    GaussianSACConfig,
    RunConfig,
    Stage0Config,
    Stage0GaussianWarmstartConfig,
    Stage1Config,
    Stage2Config,
    Stage2DsrlConfig,
)
from dipawm.envs import GymEnv
from dipawm.eval import run_policy_eval
from dipawm.trainers import (
    run_baseline_dsrl,
    run_baseline_fpo,
    run_diffusion_pretraining,
    run_gaussian_direct_pg,
    run_gaussian_direct_sac,
    run_stage0,
    run_stage0_warmstart,
    run_stage1,
    run_stage2_dsrl,
    run_stage2_fpo,
)

from .env import CarDreamerEnv


@dataclasses.dataclass(frozen=True)
class Stage:
    config_class: type[RunConfig]
    run: Callable[..., None]  # takes the config, plus env= when needs_env(config)
    needs_env: Callable[[Any], bool]


def _always(config: RunConfig) -> bool:
    return True


def _never(config: RunConfig) -> bool:
    return False


STAGES = {
    "world_model": Stage(Stage0Config, run_stage0, _never),
    "warmstart": Stage(Stage0GaussianWarmstartConfig, run_stage0_warmstart, lambda config: config.eval_episodes > 0),
    "stage1": Stage(Stage1Config, run_stage1, _always),
    "diffusion_pretrain": Stage(DiffusionPretrainConfig, run_diffusion_pretraining, _never),
    "stage2_fpo": Stage(Stage2Config, run_stage2_fpo, _always),
    "stage2_dsrl": Stage(Stage2DsrlConfig, run_stage2_dsrl, _always),
    "baseline_fpo": Stage(BaselineFpoConfig, run_baseline_fpo, _always),
    "baseline_dsrl": Stage(BaselineDsrlConfig, run_baseline_dsrl, _always),
    "direct_pg": Stage(GaussianDirectPGConfig, run_gaussian_direct_pg, _always),
    "direct_sac": Stage(GaussianSACConfig, run_gaussian_direct_sac, _always),
    "eval": Stage(EvalConfig, run_policy_eval, _always),
}


def parse_value(raw: str, annotation: Any) -> Any:
    """``raw`` as the config field type ``annotation``; ``ValueError`` if it is not one."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        options = typing.get_args(annotation)
        if len(options) != 2 or type(None) not in options:
            raise TypeError(f"--set cannot parse the field type {annotation}.")
        if raw == "None":
            return None
        annotation = next(option for option in options if option is not type(None))

    if annotation is str:
        return raw
    if annotation is Path:
        if not raw:
            raise ValueError("empty path")
        return Path(raw)
    if annotation is bool:
        if raw.lower() not in ("true", "false"):
            raise ValueError("not True or False")
        return raw.lower() == "true"
    if annotation in (int, float):
        return annotation(raw)
    if annotation in (list[float], list[str]):
        (item_type,) = typing.get_args(annotation)
        try:
            items = ast.literal_eval(raw)
        except SyntaxError as error:
            raise ValueError("not a list") from error
        accepted = (int, float) if item_type is float else (str,)
        if not isinstance(items, list) or not all(type(item) in accepted for item in items):
            raise ValueError(f"not a list of {item_type.__name__}")
        return [item_type(item) for item in items]
    raise TypeError(f"--set cannot parse the field type {annotation}.")


def parse_overrides(config_class: type[RunConfig], pairs: list[str]) -> dict[str, Any]:
    """``field=value`` strings as typed keyword arguments for ``config_class``."""
    fields = {field.name: field for field in dataclasses.fields(config_class)}
    annotations = typing.get_type_hints(config_class)
    overrides: dict[str, Any] = {}
    for pair in pairs:
        name, separator, raw = pair.partition("=")
        if not separator:
            raise ValueError(f"--set expects field=value, got {pair!r}.")
        if name == "env_id":
            raise ValueError("env_id is set by --task, not by --set.")
        if name not in fields:
            raise ValueError(f"{config_class.__name__} has no field {name!r}.")
        if name in overrides:
            raise ValueError(f"--set {name} is given more than once.")
        try:
            overrides[name] = parse_value(raw, annotations[name])
        except ValueError as error:
            raise ValueError(f"--set {name} expects {fields[name].type}, got {raw!r}.") from error
    return overrides


def build_config(stage_name: str, task: str, pairs: list[str]) -> RunConfig:
    config_class = STAGES[stage_name].config_class
    settings = {"experiment_name": f"cardreamer-{stage_name}", **parse_overrides(config_class, pairs)}
    return config_class(env_id=task, **settings)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--task", required=True, help="CarDreamer task, e.g. dipawm_right_turn_simple")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="FIELD=VALUE")
    args, cardreamer_args = parser.parse_known_args(argv)

    stage = STAGES[args.stage]
    try:
        config = build_config(args.stage, args.task, args.overrides)
    except ValueError as error:
        parser.error(str(error))

    if not stage.needs_env(config):
        if cardreamer_args:
            parser.error(
                f"{args.stage} runs offline with these settings, so it does not accept: {' '.join(cardreamer_args)}"
            )
        stage.run(config)
        return

    # Imported here so that --help and offline stages work without carla / car_dreamer.
    from .task import make_task_env

    env = GymEnv(CarDreamerEnv(make_task_env(args.task, cardreamer_args)))
    try:
        stage.run(config, env=env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
