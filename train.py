"""The model under the agent: a JAX training step.

Reads top to bottom

    python train.py              # train, eval, timing
    python train.py --repro      # same seed twice (identical), new seed (different)

Failure demos live in breaks/.
"""
import argparse
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

# ---------------------------------------------------------------- 1. Config
SEED = 0
HIDDEN = (256, 256)
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 128
EPOCHS = 15
# EPOCHS = 6 # for live demo
DROPOUT = 0.2
DATA = "data/router.npz"


# ------------------------------------------------------------------ 2. Data
def load_data(path=DATA):
    d = np.load(path)
    return (d["X_train"], d["y_train"], d["X_test"], d["y_test"],
            [str(l) for l in d["labels"]])


# ------------------------------------------------------------------ 3. Init
def init_params(key, sizes):
    """sizes e.g. (2048, 256, 256, 16) -> list of {"w", "b"} dicts.

    Params are a plain pytree: lists and dicts of arrays. No Module class.
    The key is an argument, so the same key always gives the same weights.
    """
    keys = jax.random.split(key, len(sizes) - 1)          # one key per layer
    params = []
    for k, n_in, n_out in zip(keys, sizes[:-1], sizes[1:]):
        w = jax.random.normal(k, (n_in, n_out)) * jnp.sqrt(2.0 / n_in)  # He init
        params.append({"w": w, "b": jnp.zeros((n_out,))})
    return params


# --------------------------------------------------------------- 4. Forward
def apply(params, x, key=None, dropout=0.0):
    """Logits for a batch. key=None means eval mode (no dropout)."""
    *hidden, last = params
    for layer in hidden:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
        if key is not None and dropout > 0:
            key, sub = jax.random.split(key)               # fresh mask per layer
            keep = jax.random.bernoulli(sub, 1.0 - dropout, x.shape)
            x = jnp.where(keep, x / (1.0 - dropout), 0.0)
    return x @ last["w"] + last["b"]


# ------------------------------------------------------ 5. Pure loss (LIVE)
def loss_fn(params, x, y, key):
    """Everything it needs comes in as arguments; it returns values, mutates nothing."""
    logits = apply(params, x, key, DROPOUT)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
    acc = (logits.argmax(-1) == y).mean()
    return loss, acc            # (value to differentiate, auxiliary output)


# ------------------------------------------------------ 6. Optimizer (LIVE)
# An Optax transform is a pair of pure functions: init(params) and update(...).
tx = optax.adamw(LR, weight_decay=WEIGHT_DECAY)


# ------------------------------------------------------------ 7. Step (LIVE)
@jax.jit
def train_step(params, opt_state, x, y, key):
    """State in, new state out. This function is what runs on CPU and on TPU."""
    (loss, acc), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        params, x, y, key)                       # grads has the same shape as params
    updates, opt_state = tx.update(grads, opt_state, params)  # adamw needs params
    params = optax.apply_updates(params, updates)
    return params, opt_state, {"loss": loss, "acc": acc}


# ------------------------------------------------------------- 8. Eval step
@jax.jit
def eval_step(params, x, y):
    return (apply(params, x).argmax(-1) == y).mean()


# --------------------------------------------------------------- 9. Batches
def batches(key, n, batch_size, drop_last=True):
    """Yield shuffled index arrays. Same key -> same order.

    drop_last=True keeps every batch the same shape, so jit compiles once.
    """
    perm = np.asarray(jax.random.permutation(key, n))
    stop = n - n % batch_size if drop_last else n
    for i in range(0, stop, batch_size):
        yield perm[i:i + batch_size]


# ------------------------------------------------------------ 10. Main loop
def train(seed=SEED, epochs=EPOCHS, drop_last=True, verbose=True):
    X_tr, y_tr, X_te, y_te, labels = load_data()
    if verbose:
        print("devices:", jax.devices())
        print(f"train {X_tr.shape}  test {X_te.shape}  classes {len(labels)}")

    # One seed in; every source of randomness is split from it.
    key = jax.random.key(seed)
    init_key, data_key, step_key = jax.random.split(key, 3)

    params = init_params(init_key, (X_tr.shape[1], *HIDDEN, len(labels)))
    opt_state = tx.init(params)

    step = 0
    first_step_ms = None
    for epoch in range(epochs):
        t_epoch = time.perf_counter()
        n_steps = 0
        for idx in batches(jax.random.fold_in(data_key, epoch), len(X_tr),
                           BATCH, drop_last):
            t0 = time.perf_counter()
            params, opt_state, m = train_step(
                params, opt_state, X_tr[idx], y_tr[idx],
                jax.random.fold_in(step_key, step))      # new dropout key per step
            if first_step_ms is None:
                jax.block_until_ready(m)                 # wait: JAX returns before work is done
                first_step_ms = (time.perf_counter() - t0) * 1e3
            step += 1
            n_steps += 1

        # float() pulls values to the host, which waits for the device.
        # Do it once per epoch, not every step.
        test_acc = float(eval_step(params, X_te, y_te))
        epoch_ms = (time.perf_counter() - t_epoch) * 1e3
        if verbose:
            print(f"epoch {epoch:2d}  loss {float(m['loss']):.4f}  "
                  f"train_acc {float(m['acc']):.3f}  test_acc {test_acc:.3f}  "
                  f"({epoch_ms / n_steps:.2f} ms/step)")

    if verbose:
        print(f"first step (compile + run): {first_step_ms:.0f} ms")
    return params, labels, float(m["loss"])


def check_repro():
    _, _, a = train(seed=0, epochs=3, verbose=False)
    _, _, b = train(seed=0, epochs=3, verbose=False)
    _, _, c = train(seed=1, epochs=3, verbose=False)
    print(f"seed 0: {a:.8f}\nseed 0: {b:.8f}\nseed 1: {c:.8f}")
    print("same seed identical:", a == b, "| new seed differs:", a != c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", action="store_true")
    args = ap.parse_args()

    if args.repro:
        check_repro()
    else:
        params, labels, _ = train()
        with open("params.pkl", "wb") as f:              # for router_tool.py
            pickle.dump({"params": jax.device_get(params), "labels": labels}, f)
