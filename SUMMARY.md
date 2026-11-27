# The model under the agent: a JAX training step on TPU

*DevFest Pwani 2026 · Delphine Nyaboke*

## The idea

Agents are good at deciding which tool to call. But some tools aren't APIs;
they're decisions that need a model you trained yourself. We built one: a
**tool router** that reads a request like *"wake me up at 6:30"* and picks the
tool (alarm, timer, weather...). When it isn't sure, it answers **"none"** and
hands the request back to the LLM.

## What we built, in plain JAX + Optax

1. **A pure loss.** Everything comes in as an argument (weights, batch, labels,
   random key), and values come out. Nothing is changed in place.
2. **A jitted training step.** `jax.value_and_grad` gives the loss and
   gradients, Optax updates the weights, and `@jax.jit` compiles the whole step.
3. **An explicit random key.** One seed, split for weights, shuffling and
   dropout. Same seed, same result, every run.

## Results

- **92.7%** test accuracy on 600 requests the model never saw, trained in
  seconds on a laptop.
- The same `train_step`, unchanged, went from **109 ms** per step on a MacBook
  to **0.74 ms** on one TPU chip: about **148x faster**.

Full numbers for laptop, Kaggle GPU and Colab TPU: [RESULTS.md](RESULTS.md).

## What breaks when the step leaves your laptop

- **The first step lies.** It includes compiling: 0.6 s on the laptop, **27 s**
  on a fresh TPU. Time warm steps only.
- **New shapes recompile.** Each new input shape costs about a second on TPU.
  Keep batch shapes fixed.
- **Timing without waiting is wrong.** JAX returns before the device finishes.
  Use `block_until_ready()`.
- **Same seed, different answer across hardware.** TPUs multiply at lower
  precision by default. Runs are reproducible on one backend, not
  bit-identical across backends.

## Keep going

- [CHEATSHEET.md](CHEATSHEET.md): the step pattern, PyTorch to JAX, pitfalls and fixes.
- [EXERCISES.md](EXERCISES.md): things to try at home, from five minutes to a weekend.
- [README.md](README.md): setup and how to run everything.
