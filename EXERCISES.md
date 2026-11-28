# Exercises to try at home

Ordered from quick to ambitious. Each one says where to look and how you know
you're done. No solutions included: the fun is in getting there.

Set up first: follow the [README](README.md) until `python train.py` runs.

---

## Warm-up (5–15 minutes)

### 1. Prove the run is reproducible
Run `python train.py --repro`. It trains three short runs (seed 0, seed 0
again, seed 1) and checks that the two seed-0 losses match and the seed-1 loss
doesn't. Then change `SEED` at the top of `train.py`, run `python train.py`
twice, and compare the epoch losses.
- **Done when:** you can explain why the same seed always gives the same loss
  to 8 decimal places, and which three keys come from that one seed.

### 2. Break it on purpose
Run every script in `breaks/` and read its docstring.
- **Done when:** for each one, you can say the symptom, the cause and the fix
  in one sentence each. [CHEATSHEET.md](CHEATSHEET.md) has the answers to check against.

### 3. Talk to the router
Edit the sentences at the bottom of `router_tool.py` and try your own requests.
- **Done when:** you've found one request it routes wrongly with high
  confidence, and one that falls below the threshold and returns `None`.

---

## Going further (an evening)

### 4. Tune the confidence threshold
`route_request` uses `threshold=0.5`. Measure what that choice costs.
- **Where:** load `data/router.npz` and run `predict_proba` on `X_test`.
- **Measure:** at thresholds 0.3, 0.5, 0.7 and 0.9, how many out-of-scope
  requests are caught, and how many correct tool calls get thrown away?
- **Done when:** you can argue for a threshold with numbers.

### 5. Teach the router a new tool
CLINC150 has 150 intents; we used 15. Add one or two, such as `reminder` or
`calendar`.
- **Where:** the `TOOLS` list in `prep_data.py`, then rerun `prep_data.py` and `train.py`.
- **Done when:** `router_tool.py` routes a request for your new tool correctly,
  and you've checked whether overall test accuracy went up or down.

### 6. Pad the last batch instead of dropping it
`batches()` drops the short last batch so shapes stay fixed. That throws away
data. Keep every row without causing a recompile.
- **Hint:** pad the last batch up to `BATCH` rows, and pass a 0/1 mask so
  padded rows don't count in the loss or accuracy.
- **Check:** `jax.config.update("jax_log_compiles", True)` should show
  `train_step` compiling exactly once.
- **Done when:** all 2,000 training rows are used and there's no recompile.

### 7. Compare precision on a TPU
On Colab or Kaggle, add
`jax.config.update("jax_default_matmul_precision", "highest")` at the top of
`bench_step.py` and run it.
- **Done when:** you can say how much closer the final loss gets to the laptop's
  `0.04573259`, and how much slower the warm step is.

---

## Ambitious (a weekend)

### 8. Use all 8 TPU cores
Kaggle's TPU has 8 cores; our step uses one. Split each batch across all of them.
- **Hint:** build a mesh with `jax.make_mesh`, put the batch on it with a
  `NamedSharding` split along a `"batch"` axis, and keep the params replicated.
  `jax.jit` handles the rest. Search the JAX docs for "distributed arrays and
  automatic parallelization".
- **Done when:** `bench_step.py` runs with a batch 8x larger and the warm step
  time stays about the same.

### 9. Rewrite the model in Flax NNX
Swap the hand-written params and `apply` for a Flax NNX module.
- **Done when:** you reach the same test accuracy, and can say what Flax saved
  you and what it hid from you.

### 10. Put the router under a real agent
Register `TOOL_SPEC` from `router_tool.py` as a tool with an LLM that supports
tool calling. Let the LLM call your router first, and handle requests itself
when the router returns `None`.
- **Done when:** a request like "set a timer for 10 minutes" is routed by your
  model in milliseconds, and "write me a poem" goes to the LLM.

---

Did one? Share it with **#DevFestPwani**, **#GDGPWani**, and/or **#DevFest2026**. You may tag the repo.
