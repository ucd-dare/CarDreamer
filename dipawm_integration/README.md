# DiPA-WM ↔ CarDreamer glue

DiPA-WM runs in the same process as CarDreamer, in one Python 3.10 env: CarDreamer's install (carla 0.9.15, gym 0.12.5, numpy 1.24.3) plus DiPA-WM and gymnasium. `gym` and `gymnasium` are separate packages and coexist; DiPA-WM supports Python >= 3.10.

```
CARLA server <-> CarDreamer env (task.py) <-> env.CarDreamerEnv (gymnasium) -> DiPA-WM
```

## Run

1. Follow CarDreamer's install (`CARLA_ROOT`, `PYTHONPATH`, `flit install --symlink` in a Python 3.10 env), then
   `pip install torch gymnasium tensorboard pytest` and `pip install --no-deps -e <DiPA-WM>`.
   pip warns that torch's newer `typing_extensions` conflicts with CarDreamer's pin; `car_dreamer` does not import it.
2. Start CARLA 0.9.15: `$CARLA_ROOT/CarlaUE4.sh -RenderOffScreen -carla-port=2000 -benchmark -fps=10`.
3. From this repo root:
   `python -m dipawm_integration.run stage1 --task dipawm_right_turn_simple --set train_steps=20000`

## Stages

`python -m dipawm_integration.run <stage> --task <task> [--set field=value ...] [CarDreamer flags]`

| Stage | Runs | Needs CARLA | Config class (`dipawm.config`) |
|---|---|---|---|
| `world_model` | Stage 0 world-model pretraining | no | `Stage0Config` |
| `warmstart` | Gaussian policy warmstart | only if `eval_episodes > 0` | `Stage0GaussianWarmstartConfig` |
| `stage1` | Stage 1 | yes | `Stage1Config` |
| `diffusion_pretrain` | Diffusion policy pretraining | no | `DiffusionPretrainConfig` |
| `stage2_fpo` | Stage 2, FPO | yes | `Stage2Config` |
| `stage2_dsrl` | Stage 2, DSRL | yes | `Stage2DsrlConfig` |
| `baseline_fpo` | FPO baseline | yes | `BaselineFpoConfig` |
| `baseline_dsrl` | DSRL baseline | yes | `BaselineDsrlConfig` |
| `direct_pg` | Diagnostic: PPO on the env | yes | `GaussianDirectPGConfig` |
| `direct_sac` | Diagnostic: SAC on the env | yes | `GaussianSACConfig` |
| `eval` | Checkpoint evaluation | yes | `EvalConfig` |

- Every setting is `--set field=value` on the stage's config class. Unknown fields, repeated fields and values of the wrong type are errors, reported before CARLA is contacted. Lists are Python literals (`"imagination_sampling_schedule=[1.0, 0.0]"`); optional fields accept `None`.
- `--task` is required and sets `env_id`. `experiment_name` defaults to `cardreamer-<stage>`.
- CarDreamer config overrides are passed as extra flags (e.g. `--env.world.carla_port 2001`). Unknown ones are an error, as is passing any to an offline run.
- Offline runs do not check the task name; it only labels the results. Artifacts are filed under `dataset_id`, or under the task name if that is not set.

Examples:

```bash
python -m dipawm_integration.run world_model --task dipawm_right_turn_simple \
    --set dataset_path=datasets/right_turn_simple.pt --set dataset_id=right_turn_simple
python -m dipawm_integration.run eval --task dipawm_right_turn_simple \
    --set checkpoint=PATH --set checkpoint_type=stage1 --set num_episodes=5
```

## Python

```python
from dipawm_integration.env import CarDreamerEnv
from dipawm_integration.task import make_task_env
env = CarDreamerEnv(make_task_env("dipawm_right_turn_simple", []))
```

`pytest dipawm_integration/tests` runs the CARLA-free tests (features, the env wrapper and the collection loop against a stub env).

## Offline data collection

With CARLA running:

```bash
python -m dipawm_integration.collect_offline --task dipawm_right_turn_simple --episodes 3 --output datasets/right_turn_simple.pt
```

- CARLA's `BasicAgent` drives through the same env as training, so observations, rewards and terminal conditions match, and each recorded action is the one the env applied.
- It follows the env's own route, at `reward.desired_speed`.
- Output is the format of DiPA-WM's `load_offline_episodes`; `dones` marks termination only, not the time limit.
