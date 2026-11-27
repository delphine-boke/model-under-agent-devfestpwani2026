# JAX training step cheat sheet

## The step pattern

The whole training step from `train.py`. Everything else is plain Python around it.

```python
def loss_fn(params, x, y, key):
    logits = apply(params, x, key, DROPOUT)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
    acc = (logits.argmax(-1) == y).mean()
    return loss, acc                    # (value to differentiate, extra output)

tx = optax.adamw(LR, weight_decay=WEIGHT_DECAY)

@jax.jit
def train_step(params, opt_state, x, y, key):
    (loss, acc), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        params, x, y, key)
    updates, opt_state = tx.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, {"loss": loss, "acc": acc}
```

Setup and loop:

```python
params = init_params(init_key, sizes)     # a pytree: lists/dicts of arrays
opt_state = tx.init(params)
for step, (x, y) in enumerate(batches):
    params, opt_state, m = train_step(params, opt_state, x, y,
                                      jax.random.fold_in(step_key, step))
```

## PyTorch to JAX

| PyTorch | JAX + Optax |
|---|---|
| `nn.Module` with parameters inside | A pytree of arrays (dicts/lists) passed in explicitly |
| `model(x)` | `apply(params, x)`, a plain function |
| `loss.backward()` | `jax.value_and_grad(loss_fn)(params, ...)` returns the grads |
| `optimizer.step()` | `updates, opt_state = tx.update(grads, opt_state, params)` then `optax.apply_updates(params, updates)` |
| `optimizer.zero_grad()` | Not needed: grads are returned fresh each call |
| `torch.manual_seed(0)` | `key = jax.random.key(0)`, passed as an argument |
| `torch.compile` | `@jax.jit` |
| `model.train()` / `model.eval()` | Pass a key for dropout, or `None` for eval |
| `.to("cuda")` | Nothing: JAX uses the best device it finds |
| `tensor.item()` | `float(x)` (forces a host sync, so not every step) |

## Random keys

```python
key = jax.random.key(0)                         # one seed for the whole run
init_key, data_key, step_key = jax.random.split(key, 3)
epoch_key = jax.random.fold_in(data_key, epoch) # new key per epoch
k1, k2 = jax.random.split(k)                    # two independent keys
```

Never use the same key twice for different random draws.

## Pitfalls and fixes

| Symptom | Cause | Fix |
|---|---|---|
| Step time looks impossibly fast | JAX returns before the device finishes | `jax.block_until_ready(out)` before stopping the timer |
| First step is very slow | It includes compiling | Time warm steps; report compile time separately |
| Slow steps that come and go | A new input shape triggers a recompile | Fixed batch shapes: drop or pad the last batch; pad text to a few lengths |
| `print` shows once, then never; shows `Traced<...>` | `print` runs only while tracing | `jax.debug.print("x = {}", x)` |
| Dropout mask is the same every step | Same key reused | `jax.random.fold_in(key, step)` or `split` |
| Training slower than expected | `float(loss)` every step makes the device wait | Keep metrics on device; fetch every N steps |
| Different loss on TPU vs CPU, same seed | TPU's default matmul precision is lower | `jax.config.update("jax_default_matmul_precision", "highest")` (slower) |

## Useful switches

```python
jax.devices()                                   # what JAX can see
jax.default_backend()                           # "cpu", "gpu" or "tpu"
jax.config.update("jax_log_compiles", True)     # log every compilation
jax.config.update("jax_default_matmul_precision", "highest")
```

## Notebooks with a TPU

Run scripts with `%run script.py`, not `!python script.py`. Only one process
can use the TPU at a time, and the notebook already holds it.

## Free accelerators

- **Colab:** Runtime, Change runtime type, TPU (or GPU). Free tier when available; paid compute units otherwise.
- **Kaggle:** Settings, Accelerator, TPU or GPU. Needs a phone-verified account; weekly quota; TPUs can queue.
- **TPU Research Cloud:** free Cloud TPU time for researchers, students and tinkerers who apply.

## Docs

- JAX: https://docs.jax.dev
- Optax: https://optax.readthedocs.io
- Flax NNX (when you want modules): https://flax.readthedocs.io
