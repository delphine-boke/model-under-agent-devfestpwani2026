"""Break 6: pulling a value into Python every step.

float(loss) makes the host wait for the device, so the device can't run
ahead on the next step. Keep metrics on device; fetch them every N steps.
Small cost on CPU, much bigger on TPU.

Uses the real train_step from train.py.

    python breaks/06_host_sync.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402

from train import init_params, train_step, tx  # noqa: E402

STEPS = 50
print("backend:", jax.default_backend())
key = jax.random.key(0)
kx, ky, kinit = jax.random.split(key, 3)
x = jax.random.normal(kx, (512, 2048))
y = jax.random.randint(ky, (512,), 0, 16)


def run(sync_every_step):
    params = init_params(kinit, (2048, 1024, 1024, 16))
    opt_state = tx.init(params)
    params, opt_state, m = train_step(params, opt_state, x, y, key)  # compile
    jax.block_until_ready(m)
    losses = []
    t0 = time.perf_counter()
    for i in range(STEPS):
        params, opt_state, m = train_step(params, opt_state, x, y,
                                          jax.random.fold_in(key, i))
        losses.append(float(m["loss"]) if sync_every_step else m["loss"])
    losses = [float(l) for l in losses]            # fetch at the end
    return (time.perf_counter() - t0) * 1e3 / STEPS


print(f"float(loss) every step: {run(True):8.3f} ms/step")
print(f"fetch at the end:       {run(False):8.3f} ms/step")
