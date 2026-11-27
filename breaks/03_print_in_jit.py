"""Break 3: print() inside jit runs once, while tracing.

jit runs your Python once to record the computation, then replays the
compiled program. Python side effects happen only during that first run,
and they see placeholders (tracers), not values.

    python breaks/03_print_in_jit.py
"""
import jax
import jax.numpy as jnp


@jax.jit
def f(x):
    print("print():           x =", x)            # trace time only
    jax.debug.print("jax.debug.print(): x = {}", x)  # every call, real value
    return x * 2


for i in range(3):
    f(jnp.float32(i))
