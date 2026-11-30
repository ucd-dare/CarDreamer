"""Glue between CarDreamer and DiPA-WM (no DiPA-WM source is vendored here).

* ``task`` — a vector-observation CarDreamer task (needs carla and gym 0.12.5).
* ``env`` — the gymnasium env DiPA-WM trains on, wrapping that task.
* ``features`` — numpy-only observation construction.
* ``run`` — entry point for every training stage and evaluation.
* ``collect_offline`` — offline dataset collection with CARLA's autopilot.
"""
