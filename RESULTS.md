# Benchmark results: laptop vs Kaggle GPU vs Colab TPU

Recorded 27 Nov 2026. Same code on every machine; only the hardware changed.

| Machine | Hardware | JAX |
|---|---|---|
| Laptop | MacBook Pro, Apple M2, 8 GB, CPU only | 0.12.1 |
| Kaggle | 2 × NVIDIA T4 GPU (`CudaDevice` ×2) (TPU was queued, #694) | 0.11.1 |
| Colab | TPU v5e-1, one chip (`TpuDevice`) | 0.11.2 |

---

## 1. Laptop vs Colab TPU (the recording)

| | Laptop (M2 CPU) | Colab TPU (v5e-1) | Meaning |
|---|---|---|---|
| Device | `CpuDevice(id=0)` | `TpuDevice(id=0, ...)` | Device string changes, same code |
| `bench_step` warm step | 108.964 ms | 0.738 ms | ~148x faster |
| `bench_step` first step (compile) | 597.6 ms | 27,344.9 ms | Fresh TPU's first step takes ~27 s |
| `bench_step` final loss | 0.04573259 | 0.04561332 | Same seed, slightly different number |
| Precision DEFAULT | 6.64e-07 | 2.38e-03 | TPU default is low precision |
| Precision HIGH | 6.64e-07 | 1.25e-05 | |
| Precision HIGHEST | 6.64e-07 | 1.37e-07 | Ask for full precision, get it |
| Async: without block | 0.060 ms | 0.083 ms | |
| Async: with block (real) | 153.784 ms | 0.581 ms | Gap 2,500x laptop, only 7x TPU |
| Compile per new shape | 405–457 ms | 1,137–1,196 ms | ~2.7x costlier on TPU |
| Small-model step (recompile demo) | 1.8–2.3 ms | 0.8–1.2 ms | Toy model barely benefits |

## 2. Laptop vs Kaggle GPU

| | Laptop (M2 CPU) | Kaggle (2 × T4 GPU) | Meaning |
|---|---|---|---|
| Device | `CpuDevice(id=0)` | `CudaDevice(id=0), CudaDevice(id=1)` | GPU, not TPU |
| `train.py` first step (compile) | 438 ms | 1,056 ms | Compiling costs more off the laptop |
| `train.py` warm step | ~2.07 ms | ~2.05 ms | Live model too small to benefit |
| `train.py` loss, epoch 2 | 1.2547 | 1.2548 | Same seed, last digit differs across hardware |
| `train.py` final test acc | 0.927 | 0.927 | |
| Async: without block | 0.060 ms | 0.191 ms | |
| Async: with block (real) | 153.784 ms | 10.246 ms | GPU ~15x faster on this work |
| Precision (all three levels) | 6.64e-07 | 5.13e-07 | T4 has no reduced-precision mode |
| Compile per new shape | 405–457 ms | 1,210–1,365 ms | ~3x costlier on GPU |
| `bench_step` | 108.964 ms warm | not captured | |

## 3. All three machines

| | Laptop (M2 CPU) | Kaggle (2 × T4 GPU) | Colab (TPU v5e-1) |
|---|---|---|---|
| JAX version | 0.12.1 | 0.11.1 | 0.11.2 |
| `bench_step` warm step | 108.964 ms | not captured | **0.738 ms** |
| `bench_step` first step | 597.6 ms | not captured | **27,344.9 ms** |
| `bench_step` final loss | 0.04573259 | not captured | 0.04561332 |
| Async demo, real time | 153.784 ms | 10.246 ms | 0.581 ms |
| Async demo, without block | 0.060 ms | 0.191 ms | 0.083 ms |
| Precision DEFAULT | 6.64e-07 | 5.13e-07 | **2.38e-03** |
| Precision HIGHEST | 6.64e-07 | 5.13e-07 | 1.37e-07 |
| Compile per new shape | 405–457 ms | 1,210–1,365 ms | 1,137–1,196 ms |
| Small-model step | 1.8–2.3 ms | ~1.9–2.7 ms | 0.8–1.2 ms |

### Takeaways for the slides

- **Backend swap works:** same `train_step`, device string changes, warm step 109 ms -> 0.74 ms.
- **First step lies the other way:** TPU's first step was ~45x slower than the laptop's. Time warm steps only.
- **Reproducible per backend, not across backends:** final loss differs in the 4th significant digit; the precision demo explains why.
- **Compiles cost more off the laptop:** ~2.7–3x per new shape on GPU/TPU. Keep shapes fixed.
- **Async timing demo works best live on the laptop** (2,500x gap); on TPU the work is too fast for a dramatic gap.
- **Toy models don't benefit from accelerators.** The live model runs ~2 ms/step everywhere; use the bigger bench config to show the speedup.
