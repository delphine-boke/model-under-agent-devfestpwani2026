"""Time the SAME train_step on any backend. Run on the laptop, then on Kaggle TPU.

Uses a bigger config than the live demo: at toy size, launch overhead hides
any speedup. Data is synthetic from a fixed key, so both machines see
identical inputs and the final losses can be compared.

    python bench_step.py
    python bench_step.py --steps 50 --batch 2048     # heavier, for the TPU
"""
import argparse
import time

import jax

from train import init_params, train_step, tx   # same step as the live demo

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--features", type=int, default=2048)
ap.add_argument("--hidden", type=int, default=2048)
ap.add_argument("--classes", type=int, default=16)
ap.add_argument("--steps", type=int, default=20)
args = ap.parse_args()

print("jax", jax.__version__, "| backend:", jax.default_backend())
print("devices:", jax.devices())
print(f"config: batch {args.batch}, features {args.features}, "
      f"hidden {args.hidden}x2, classes {args.classes}")

key = jax.random.key(0)
kx, ky, kinit, kstep = jax.random.split(key, 4)
x = jax.random.normal(kx, (args.batch, args.features))
y = jax.random.randint(ky, (args.batch,), 0, args.classes)
params = init_params(kinit, (args.features, args.hidden, args.hidden, args.classes))
opt_state = tx.init(params)

# First call: trace + compile + run.
t0 = time.perf_counter()
params, opt_state, m = train_step(params, opt_state, x, y, jax.random.fold_in(kstep, 0))
jax.block_until_ready(m)
print(f"first step (compile + run): {(time.perf_counter() - t0) * 1e3:10.1f} ms")

# Warm steps: queue them all, then wait once for the device to finish.
t0 = time.perf_counter()
for i in range(1, args.steps + 1):
    params, opt_state, m = train_step(params, opt_state, x, y,
                                      jax.random.fold_in(kstep, i))
jax.block_until_ready(params)
print(f"warm step:                  {(time.perf_counter() - t0) * 1e3 / args.steps:10.3f} ms")
print(f"final loss: {float(m['loss']):.8f}   (compare across machines)")
