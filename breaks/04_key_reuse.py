"""Break 4: reusing a key.

Nothing crashes. The same key gives the same "random" numbers, so every
step gets the same dropout mask. Derive a new key per step instead.

    python breaks/04_key_reuse.py
"""
import jax

key = jax.random.key(0)


def mask(k):
    m = jax.random.bernoulli(k, 0.8, (24,))       # keep prob 0.8, like dropout
    return "".join("1" if v else "." for v in m.tolist())


print("same key every step (wrong):")
for step in range(3):
    print(f"  step {step}: {mask(key)}")

print("fold_in(key, step) (right):")
for step in range(3):
    print(f"  step {step}: {mask(jax.random.fold_in(key, step))}")
