# Fork changes and running on a cluster

This document describes how this fork (`Nettlewild/axplorer`, branch `flora-devel`) differs from the original repository (`AxiomMath/axplorer`, branch `main`), and explains how to run the experiments on a remote cluster.

For how Axplorer/PatternBoost works in general (environments, tokenizers, training loop), see the original [README.md](README.md).

The comparison starts from commit `3298b1a`, the last upstream commit included in the fork. The changes touch 20 files (+2225 / −141 lines):

```bash
git diff upstream/main...flora-devel --stat
```

---

## 0. Quick launching settings:

Synthetic principal informations to launch an experiment:

-> To launch, you can run the command:

`python train.py --env_name square --exp_name square_N33 --N 33 --encoding_tokens adjacency --pow2base 4 --make_object_canonical false --max_len 134 --batch_size 32 --learning_rate '5e-4' --augment_data_representation false --no_positional false --num_workers 16 --seed 0 --model_ratio 0 --flip_ratio 1 --edges_ratio 0.2 `

-> To run a batch with different seeds, you can write an adapted version of grid-no-squares-launcher.sh for jean-zay.

-> To resume a run, you can use the command written in checkpoint/square_N33/exp_id, which will be something like

`python train.py --env_name square --exp_name square_N33 --exp_id seed0_2026_11_02_10_25_50_764993_5834 --N 33 --encoding_tokens adjacency --pow2base 4 --make_object_canonical false --max_len 134 --batch_size 32 --learning_rate '5e-4' --augment_data_representation false --no_positional false --num_workers 16 --seed 0 --model_ratio 0 --flip_ratio 1 --edges_ratio 0.2 `

i.e. the same command as before but with exp_id added.

-> Every output will be saved in checkpoint/square_N33/exp_id folder.

## 1. Summary of the changes

| Area | Files | What changes |
|---|---|---|
| Checkpointing and resume | `train.py`, `src/utils.py` | A single atomic `checkpoint.pt` per epoch: an interrupted run resumes exactly where it stopped. |
| Metrics | `src/utils.py`, `src/evaluator.py`, `src/trainer.py`, `src/envs/environment.py` | `metrics.txt` becomes `metrics.csv`, with more columns (local search, insertions/deletions, FLOPs, etc.). |
| Known optimum (`square` env) | `src/envs/cycle.py`, `src/envs/cycle_optimums.txt` | Known values of ex(N, C4); the run records when the optimum is reached and after how many local searches. |
| Random flip mode | `train.py`, `src/evaluator.py`, `src/envs/cycle.py`, `src/envs/environment.py` | Baseline without the transformer: the population evolves through random edge flips + local search. |
| Device selection | `train.py` | Order is CUDA → MPS → CPU. The original picked MPS or CUDA with no fallback. |
| GPU memory | `src/trainer.py` | Gradients are released after every `optim.step()` (Maria Sofia's PR #1). |
| Cluster launchers | `*-no-squares-launcher.sh`, `submit-seeds-oar.sh`, `run-seeds-local.sh`, `install-deps.sh` | Scripts that run the "no squares" problem on three different machines, with a run registry and automatic restart after an OOM. |
| Analysis | `plot_metrics.py`, `plot_experiments.py`, `tools/plot_score_histograms.py`, `tools/check_checkpoint.py` | Metric plots and checkpoint verification. |

---

## 2. Code changes in detail

### 2.1 Full checkpoint and run resume (`train.py`)

Previously, a run was resumed from several separate files (`model.pt`, `optimizer.pt`, `train_data.pkl`, `epoch.txt`, `temperature.txt`), which could end up inconsistent with each other after a crash.

Now:
- `checkpoint.pt` is written in the run folder at the end of every epoch, and once right after the initial data is generated. It holds the model, optimizer, train/test sets, epoch, temperature, run counters, metrics and **the state of every random generator** (python, numpy, torch, cuda/mps).
- The write is atomic (`.tmp` file + `os.replace`), so a crash during a save never corrupts the checkpoint.
- **To resume a run, relaunch it with the same `--exp_id`** (and the same `--dump_path`). The seed and the random flip parameters are read from the checkpoint; different values on the command line are ignored with a warning.
- `train.py` now writes `params.pkl` after the seed is fixed (including a randomly drawn seed), instead of `initialize_exp` writing it.
- The seed is applied to `random`, `numpy` and `torch`. Before, only torch was seeded.
- The old files (`epoch.txt`, `temperature.txt`, `model.pt`, ...) are still written, plus a new `run_state.json` holding the counters. They are kept for compatibility with older runs and existing tools; resuming relies on `checkpoint.pt`.
- If `train.py` crashes with an exception, the error is logged together with the CUDA memory state.

`tools/check_checkpoint.py resume-test` checks that "interrupt + resume" produces a final checkpoint bit-for-bit identical to that of a run that was never interrupted.

### 2.2 Metrics (`metrics.csv`)

`metrics.txt` (free text) was replaced by `metrics.csv`, with one row per epoch and these columns:

```
epoch, mean, median, top_1_percentile, max,
num_local_searches, num_invalid, num_valid, num_malformed,
avg_insertions, avg_deletions, searches_per_second, flops
```

- `num_malformed`: model samples that cannot be detokenized.
- `avg_insertions` / `avg_deletions`: average number of edges added or removed per local search.
- `searches_per_second`: speed of the scoring + local search phase.
- `flops`: estimated training FLOPs for the epoch. FLOPs are measured with `FlopCounterMode` on the first step only, then scaled by the number of tokens.
- The launch command is saved separately in `command.txt`.
- When resuming a run whose `metrics.csv` has an older set of columns, the header is upgraded automatically. If the crash happened after the checkpoint but before that epoch's metrics row was written, the missing row is rebuilt.

Effects on the code: `do_score` now returns 5 values (`valid_data, n_invalid, insertions, deletions, processed_data`), `train()` returns `(best_loss, epoch_flops)`, and `sample_and_score` is renamed `sample_and_score_NN` and also returns `search_stats`.

### 2.3 Known optimum for the `square` env

- `src/envs/cycle_optimums.txt` holds ex(N, C4) for N = 1…40, i.e. the maximum number of edges of a graph with no 4-cycles.
- `SquareEnvironment` reads the optimum for the chosen N. When the `max` of the train set reaches it, the log records the epoch and the number of local searches done so far (`first_found_epoch`, `n_local_searches`, `optimum_counter`). A summary is printed at the end of the run.

### 2.4 Random flip mode (`square` env only)

This is a baseline without the transformer. At every epoch, for each graph in the population:
1. `round(N(N-1)/2 * edges_ratio)` vertex pairs are picked at random;
2. each pair is flipped (edge ↔ non-edge) with probability `flip_prob`;
3. local search is applied, just as for model samples.

The resulting valid graphs replace the whole population. The model is still built and saved in the checkpoint, but it is never trained or sampled.

New `train.py` arguments:

| Argument | Default | Notes |
|---|---|---|
| `--model_ratio` | `1.0` | |
| `--flip_ratio` | `0.0` | Only the pairs `(1, 0)` = transformer and `(0, 1)` = random flip are allowed. |
| `--edges_ratio` | `0.0` | Fraction of vertex pairs that are candidates for a flip. **Must be set > 0**, otherwise nothing is flipped. |
| `--flip_prob` | `0.5` | Flip probability for each candidate pair. |

Example:

```bash
python train.py --env_name square --N 30 --model_ratio 0 --flip_ratio 1 --edges_ratio 0.05 --flip_prob 0.5
```

Other environments do not implement `random_flip`, which therefore raises `NotImplementedError`.

### 2.5 Other changes

- `--command` (default `1`): enables writing the command to `command.txt` / `metrics.csv`.
- `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` at the top of `train.py`, to avoid the OpenMP "duplicate lib" crash on some machines.
- The local search time is logged (`Local search took ... ms`).
- `tools/ReadXP.ipynb`: minor updates.

### 2.6 ⚠️ Known limitations

- **Only the `square` env works with the new code.** `do_score` reads `d.last_insertions` / `d.last_deletions`, which exist only in `SquareDataPoint`, so any other environment fails with an `AttributeError`. To use the other environments, add these two attributes (initialized to 0) to the base `DataPoint` class.
- The code still has some comments in Italian and a few TODOs, such as checking whether `num_local_searches` is constant across epochs.

---

## 3. Running the code on a remote cluster

### 3.1 The launchers

There are three launchers for the "no squares" problem (env `square`). They are identical except for how they activate the Python environment and pick the GPU:

| Script | Machine | Python environment | GPU |
|---|---|---|---|
| `grid-no-squares-launcher.sh` | cluster with the **OAR** scheduler (`#OAR` lines: `production` queue, `musa` nodes, 1 GPU, 96h walltime) | micromamba, env `env_axplorer` in `~/micromamba` | the one OAR assigns |
| `clai-no-squares-launcher.sh` | the "clai" machine | conda, env `patternboost` | the default one |
| `sofia-no-squares-launcher.sh` | multi-GPU server with no scheduler | venv in `/home/angileri/flora/bin/patternboost` (**change this path**) | the one with the most free memory at launch |

On a new machine, copy the closest launcher and change only the lines that activate the environment (`run_training()` and the `import torch` check just before `CMD=(...)`).

What each launcher does:
1. Reads `N` as the first positional argument (default 33). Every `--...` argument after it is passed unchanged to `train.py`.
2. Computes `max_len` from the encoding (default `adjacency` with `pow2base=4`).
3. Builds a unique `exp_id` (`seed<s>_<timestamp>_<pid>_<random>`) and records the run in `logs/runs_registry.tsv` and in `<run_dir>/launcher_history.txt`, **with the exact command to resume it**.
4. Starts `train.py`. If the process dies from **out-of-memory** (exit code 137, or "out of memory" in the log), it restarts it with the same `exp_id` after 30 seconds, and the run resumes from `checkpoint.pt`. The launcher gives up after `MAX_OOM_RESTARTS` (default 5) consecutive OOMs with no epoch completed in between. On any other error it does not restart, but prints the resume command.

All of these variables can be overridden from the environment: `N`, `ENCODING_TOKENS`, `POW2BASE`, `MAKE_OBJECT_CANONICAL`, `NUM_WORKERS` (default 16), `AUGMENT_DATA_REPRESENTATION`, `NO_POSITIONAL`, `MAX_LEN`, `EXP_ID`, `TRAIN_EXTRA_ARGS`, `MAX_OOM_RESTARTS`.

> **Watch the defaults.** The size parameters (`--gensize`, `--pop_size`, `--max_epochs`, `--max_steps`, `--num_samples_from_model`, ...) are commented out in the launcher, so `train.py`'s defaults apply, and they are very large: `max_epochs=2000`, `max_steps=50000`, `num_samples_from_model=500000`, `pop_size=200000`, `gensize=100000`. For short tests, pass them explicitly, e.g. `--max_epochs 5 --max_steps 500`.

### 3.2 Setting up the environment on the cluster

```bash
git clone -b flora-devel https://github.com/Nettlewild/axplorer.git
cd axplorer
chmod +x *.sh
mkdir -p logs
```

Then pick one of these options, depending on which launcher you will use:

- **micromamba** (for `grid-`): install micromamba in `~/.local/bin/micromamba` and create the env:
  ```bash
  micromamba env create -f environment.yml   # creates env_axplorer
  ```
  Check that the installed `pytorch` supports the CUDA version on the nodes.
- **venv** (for `sofia-`, or an adapted launcher):
  ```bash
  VENV=~/patternboost-env ./install-deps.sh
  ```
  Then update the `source .../bin/activate` path in the launcher.
- **conda** (for `clai-`): create an env named `patternboost` with the same packages as `environment.yml`.

Quick test on a GPU node (a few minutes):

```bash
./grid-no-squares-launcher.sh 10 --max_epochs 2 --max_steps 200 --gensize 2000 --pop_size 1000 --num_samples_from_model 2000
```

### 3.3 Cluster with OAR

A single job:

```bash
oarsub -S "./grid-no-squares-launcher.sh 30"
oarsub -S "./grid-no-squares-launcher.sh 30 --max_epochs 52 --seed 7"
```

One job per seed, running in parallel with one GPU each:

```bash
./submit-seeds-oar.sh 30                         # seeds 0..9
NUM_SEEDS=5 FIRST_SEED=100 ./submit-seeds-oar.sh 30 --max_epochs 52
```

Resources, queue and walltime are set in the `#OAR` lines at the top of `grid-no-squares-launcher.sh`; change them there. Each job's stdout and stderr go to `logs/<jobid>.out` / `.err`, and each attempt is also logged to `logs/<exp_name>_<exp_id>_attempt<k>.log`.

Useful commands: `oarstat -u` (your jobs), `oardel <jobid>` (cancel a job), `tail -f logs/<jobid>.out`.

### 3.4 Machine with no scheduler (direct SSH access)

Always launch inside `tmux` or `screen`, so the run keeps going if the SSH connection drops:

```bash
tmux new -s pb
./sofia-no-squares-launcher.sh 30 --seed 0
# detach with Ctrl-b d, reattach with: tmux attach -t pb
```

For several seeds there is `run-seeds-local.sh`, which runs them one after another, or all at once with `PARALLEL=true`:

```bash
PARALLEL=true NUM_SEEDS=4 ./run-seeds-local.sh 30 --max_epochs 52
```

> ⚠️ `run-seeds-local.sh` calls `./no-squares-launcher.sh`, which is not in the repository. Before using it, create a link to that machine's launcher, e.g. `ln -s sofia-no-squares-launcher.sh no-squares-launcher.sh`, or change the name inside the script.

### 3.5 Resuming an interrupted run

For example after the walltime expired, the job was killed or the node went down:

1. Find the run in `logs/runs_registry.tsv`. The `resume_cmd` column holds the full command.
2. Relaunch it. On OAR:
   ```bash
   oarsub -S "./grid-no-squares-launcher.sh 30 --seed 7 --exp_id seed7_2026_11_12_10_00_00_12345_678"
   ```

`train.py` finds `checkpoint.pt` in `checkpoint/square_N30/<exp_id>/` and restarts from the last completed epoch, with the same random states.

### 3.6 Run outputs

Each run writes to `checkpoint/square_N<N>/<exp_id>/`:

```
checkpoint.pt            full state for resuming
metrics.csv              one row per epoch
command.txt              launch commands
params.pkl               effective arguments (including the seed)
train_data.pkl, test_data.pkl, model.pt, optimizer.pt,
epoch.txt, temperature.txt, run_state.json   (legacy files)
launcher_history.txt     every launch that touched this run
```

### 3.7 Analyzing the results

First copy the results to your machine, leaving out the heavy checkpoints:

```bash
rsync -av --include='*/' --include='metrics.csv' --include='params.pkl' --exclude='*' \
      user@cluster:axplorer/checkpoint/ ./checkpoint/
```

Then:

```bash
# one figure per metrics.csv column, one line per seed
python plot_metrics.py g checkpoint/square_N30            # "g" = machine label

# compare experiments: max reward, local searches to the optimum, valid samples, FLOPs
python plot_experiments.py checkpoint/square_N30/runA checkpoint/square_N30/runB --labels A B

# score histogram of the train/test sets (needs the .pkl files)
python tools/plot_score_histograms.py checkpoint/square_N30/<exp_id>

# consistency check of a run
python tools/check_checkpoint.py inspect checkpoint/square_N30/<exp_id>
```

---

## 4. Known launcher issues

- The comments in the launchers still mention `no-squares-launcher.sh` and resuming from `model.pt`/`epoch.txt`; resuming now uses `checkpoint.pt`. For the same reason, the message "no model.pt yet: the run restarts from scratch" is no longer accurate: the run resumes from the checkpoint written after the initial data.
- `MACHINE_NAME` is used in the registry but never set, so the `machine` column stays empty. You can pass it as `MACHINE_NAME=g ./grid-...`.
- `PYTHONPATH` is set to the folder *above* the repository. This is not needed when you launch from the repository root, as the launcher does.
