# What breaks when the step leaves the laptop

Run from the repo root: `python breaks/0N_name.py`. Each file runs on CPU and TPU.

| File | What goes wrong | Where to show it |
|---|---|---|
| 01_async_timing.py | Timing without `block_until_ready` measures dispatch, not work | Recording (TPU), dramatic gap |
| 02_recompile.py | New input shape = new compile (ragged last batch) | Live (CPU) |
| 03_print_in_jit.py | `print` runs once at trace time; use `jax.debug.print` | Q&A / backup |
| 04_key_reuse.py | Same key = same dropout mask every step | Q&A / backup |
| 05_precision.py | TPU default matmul precision differs from CPU | Recording (TPU) |
| 06_host_sync.py | `float(loss)` every step stalls the device | Q&A / backup |
