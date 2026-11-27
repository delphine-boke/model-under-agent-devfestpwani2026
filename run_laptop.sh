#!/usr/bin/env bash
set -e
python -c "import jax; print('jax', jax.__version__, jax.devices())"
python train.py
python train.py --repro
python router_tool.py
python breaks/02_recompile.py
python bench_step.py
python breaks/01_async_timing.py
python breaks/05_precision.py
