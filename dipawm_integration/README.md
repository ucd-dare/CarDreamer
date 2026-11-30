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
   `python -m dipawm_integration.train_stage1 --task dipawm_right_turn_simple --experiment-name cardreamer-s1 --set train_steps=20000`
   CarDreamer config overrides are passed as extra flags (e.g. `--env.world.carla_port 2001`); unknown ones are an error.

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
- It follows the env's own route, at `reward.desired_speed`. Tasks whose route has straight-line segments are rejected.
- It **ignores traffic lights**, which the observation does not show. Other vehicles are not in the observation either, so `medium` / `hard` data would contain braking and collisions it cannot explain.
- There is no action noise yet: on `right_turn_simple` (fixed start and route, no traffic) expect episodes to be nearly identical.
- Output is the format of DiPA-WM's `load_offline_episodes`; `dones` marks termination only, not the time limit.

Changes inside `car_dreamer` for this: `FixedPathPlanner.get_carla_route()`, `CarlaBaseEnv.get_action_from_control()`, and a `LocalPlanner` fix so that `opt_dict["dt"]` reaches its PID controllers.

## Conventions

- **Observation** (`features.py`): 23 floats, ego frame with x forward / y **left**: forward & lateral speed, yaw rate, then 5 lookahead waypoints as (forward, left, sin, cos of relative heading).
- **Action**: normalized `[-1, 1]^2` on the DiPA-WM side, rescaled to CarDreamer's `(acceleration in [-3, 3], steer in [-1, 1])` (`env.py`). Positive steer = left (CarDreamer negates it for CARLA).
- **Termination**: collision / out of lane / destination -> `terminated`; time limit -> `truncated` (DiPA-WM keeps `cont = 1`). `info` carries the flags and reward parts; DiPA-WM currently discards `info`.
- **Seeding**: `reset(seed)` seeds `np.random` (car-flow spacing) only; CARLA physics and the traffic manager (`world.traffic.tm_seed`) are not reseeded.
- One env = one CARLA server and port (CarDreamer binds one env to one server).

## Known limits

- Vector observation only; waypoint-conditioned `DiffusionPolicyCrossAttn` is not wired up.
- Real CARLA (0.9.15, Linux) has been tried with `dipawm_right_turn_simple` only: a 30-step scripted drive (observation shape, forward speed, steering / yaw-rate / waypoint signs, second reset) and a 50-step Stage 1 run that saved a checkpoint. `medium` and `hard` have not been run.
- Offline data collection ran on real CARLA with `dipawm_right_turn_simple`: 3 of 3 episodes reached the destination (391 transitions, mean forward speed 3.1-3.7 m/s, max waypoint distance 1.75 m) and the dataset loaded in DiPA-WM.
- Collision and out-of-lane endings are covered by the stub tests only. Learning performance is untested.
- CarDreamer's `EnvMonitorOpenCV` starts a Flask thread on `0.0.0.0:<carla_port+7000>` even with `display.enable: False` (existing behavior, untouched).
