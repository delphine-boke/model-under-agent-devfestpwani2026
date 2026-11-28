# The model under the agent: a JAX training step on TPU

Code for the talk at **DevFest Pwani 2026**.

Agents are good at calling tools. Some tools need a model you trained yourself.
This repo trains one: a small **tool router** that reads a request like
*"wake me up at 6:30"* and picks the tool to call (alarm, timer, weather, ...),
or answers **"none"** and hands the request back to the LLM.

It's written in plain **JAX + Optax**: a pure loss, a jitted training step and an
Optax update. The same step runs on a laptop CPU and on a TPU without code changes.

---

## 1. Install

You need **Python 3.11 or newer**. (On a Mac, the built-in `python3` may be 3.9,
too old for current JAX. Get 3.12 from python.org if `python3 --version` is below 3.11.)

```bash
git clone https://github.com/delphine-boke/model-under-agent-devfestpwani2026.git
cd model-under-agent-devfestpwani2026

python3 -m venv .venv
source .venv/bin/activate          # windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

This installs the CPU version of JAX, which is all you need to follow along.

## 2. Get the data

The model is trained on **CLINC150**, a public dataset of requests people typed to
assistants. We use its 15 "utility" intents plus out-of-scope.

```bash
curl -L -o data_full.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
python prep_data.py --src data_full.json
```

`prep_data.py` should print `train (2000, 2048)  test (600, 2048)  classes 16`
and write `data/router.npz`.

If the `curl` link fails, download `data_full.json` from the `data/` folder of
https://github.com/clinc/oos-eval and put it in this folder.

## 3. Follow along

Run these from the project folder, in the order of the talk:

```bash
python train.py              # train, evaluate, print timing (first step vs warm steps)
python train.py --repro      # same seed twice -> identical loss; new seed -> different
python router_tool.py        # the trained model as an agent tool
```

Or run everything at once:

```bash
./run_laptop.sh
```

### What breaks when the step leaves the laptop

Small standalone demos in `breaks/`. Each runs on CPU, GPU or TPU:

| Script | What goes wrong |
|---|---|
| `breaks/01_async_timing.py` | Timing without `block_until_ready` measures dispatch, not work |
| `breaks/02_recompile.py` | Every new input shape triggers a new compile |
| `breaks/03_print_in_jit.py` | `print` runs once at trace time; use `jax.debug.print` |
| `breaks/04_key_reuse.py` | Reusing a key gives the same "random" dropout mask every step |
| `breaks/05_precision.py` | TPU's default matmul precision differs from CPU |
| `breaks/06_host_sync.py` | `float(loss)` every step makes the device wait |

```bash
python breaks/02_recompile.py
```

## 4. Run it on a TPU

`bench_step.py` times the **same `train_step`** on whatever device JAX finds,
using a bigger model so the speedup shows.

```bash
python bench_step.py
```

To run it on a free or cheap TPU:

- **Colab:** open `colab_tpu.ipynb`, set *Runtime → Change runtime type → TPU*,
  upload a zip of this folder when the first cell asks, then run all cells.
- **Kaggle:** upload this folder as a private dataset, import `kaggle_tpu.ipynb`,
  set *Settings → Accelerator → TPU*, attach the dataset and run all cells.

In notebooks, run scripts with `%run`, not `!python`. Only one process can use
the TPU at a time, and the notebook already holds it.

**Recording:** the TPU run on Colab, [watch it here](https://drive.google.com/file/d/1TlJvwca48BYlYgGua164GaVi0_bLshtW/view?usp=sharing).

**Slides:** there are [here](https://docs.google.com/presentation/d/10U2yerBDIqO7s5HKwGhsDUXbl6rAA3AQVogTiCOtMFA/edit?usp=sharing).

## 5. Results

Measured numbers from a MacBook Pro M2, Kaggle (2 × T4 GPU) and Colab (TPU v5e-1)
are in [`RESULTS.md`](RESULTS.md). The headline: the same `train_step` went from
**109 ms** per warm step on the laptop to **0.74 ms** on one TPU chip.

## Project layout

```
featurize.py      text -> vector (shared by data prep and the tool)
prep_data.py      CLINC150 -> data/router.npz
train.py          the model, pure loss, jitted step, Optax, training loop
router_tool.py    the trained model as an agent tool
bench_step.py     times the same step on any backend
breaks/           what breaks off the laptop
kaggle_tpu.ipynb  Kaggle TPU notebook
colab_tpu.ipynb   Colab TPU notebook
RESULTS.md        laptop vs GPU vs TPU numbers
SUMMARY.md        the talk in two minutes
CHEATSHEET.md     step pattern, PyTorch to JAX, pitfalls
EXERCISES.md      things to try at home
```

## Data credit

CLINC150: Larson et al., *An Evaluation Dataset for Intent Classification and
Out-of-Scope Prediction*, EMNLP 2019. https://github.com/clinc/oos-eval

## 6. Take it home

- [SUMMARY.md](SUMMARY.md): the talk in two minutes.
- [CHEATSHEET.md](CHEATSHEET.md): the step pattern, PyTorch to JAX, pitfalls and fixes.
- [EXERCISES.md](EXERCISES.md): ten things to try, from five minutes to a weekend.

