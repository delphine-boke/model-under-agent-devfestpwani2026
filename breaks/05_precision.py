"""Break 5: same seed, different numbers on TPU.

On TPU, float32 matmuls use bfloat16 passes by default for speed.
Same inputs, same code, a different answer from the CPU. The run is still
reproducible on one backend; it is not bit-identical across backends.

    python breaks/05_precision.py

Whole-program fix, set before anything compiles:
    jax.config.update("jax_default_matmul_precision", "highest")
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

print("backend:", jax.default_backend())
ka, kb = jax.random.split(jax.random.key(0))
a = jax.random.normal(ka, (1024, 1024))
b = jax.random.normal(kb, (1024, 1024))
ref = np.asarray(a, np.float64) @ np.asarray(b, np.float64)   # exact-ish reference

for p in [lax.Precision.DEFAULT, lax.Precision.HIGH, lax.Precision.HIGHEST]:
    out = np.asarray(jnp.matmul(a, b, precision=p))
    rel = np.abs(out - ref).max() / np.abs(ref).max()
    print(f"{p.name:8s} max relative error: {rel:.2e}")

if jax.default_backend() == "cpu":
    print("\nCPU always does full float32, so all three match. "
          "Run this on TPU: DEFAULT should come out much worse.")
    