"""Break 2: a new input shape means a new compile.

jit keeps one compiled program per input shape. A short last batch
(2000 rows / 128 leaves 80) triggers one extra compile. Variable-length
inputs trigger one per new length. Compiles are far slower on TPU.

Uses the real train_step from train.py.

    python breaks/02_recompile.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402

from train import init_params, train_step, tx  # noqa: E402

print("backend:", jax.default_backend())
key = jax.random.key(0)
kx, ky, kinit = jax.random.split(key, 3)
X = jax.random.normal(kx, (128, 2048))
Y = jax.random.randint(ky, (128,), 0, 16)
params = init_params(kinit, (2048, 256, 256, 16))
opt_state = tx.init(params)

seen = set()
for step, b in enumerate([128, 128, 128, 80, 128, 80, 33]):
    t0 = time.perf_counter()
    params, opt_state, m = train_step(params, opt_state, X[:b], Y[:b],
                                      jax.random.fold_in(key, step))
    jax.block_until_ready(m)
    ms = (time.perf_counter() - t0) * 1e3
    note = "" if b in seen else "  <- new shape: compile"
    seen.add(b)
    print(f"batch {b:4d}: {ms:9.2f} ms{note}")

print("\nFix: keep shapes fixed (drop or pad the last batch; "
      "pad text to a few length buckets).")
