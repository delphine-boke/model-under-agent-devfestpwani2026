"""Break 1: timing without waiting.

JAX dispatches work and returns immediately; the device finishes later.
Time it without waiting and you measure the dispatch, not the work.
The gap is small on a laptop CPU and huge on a TPU.

    python breaks/01_async_timing.py
"""
import time

import jax
import jax.numpy as jnp

N = 2048


@jax.jit
def work(a):
    for _ in range(4):
        a = jnp.tanh(a @ a)          # tanh keeps the values bounded
    return a


print("backend:", jax.default_backend())
a = jax.random.normal(jax.random.key(0), (N, N))
work(a).block_until_ready()          # compile first, so we time only the run

t0 = time.perf_counter()
out = work(a)                        # returns as soon as the work is queued
wrong = (time.perf_counter() - t0) * 1e3
out.block_until_ready()              # drain the queue before the next timing

t0 = time.perf_counter()
out = work(a)
out.block_until_ready()              # wait for the device
right = (time.perf_counter() - t0) * 1e3

print(f"without block_until_ready: {wrong:9.3f} ms   <- dispatch only")
print(f"with block_until_ready:    {right:9.3f} ms   <- the real time")
