# Running the experiments

Everything here runs on one 8 GB GPU. Tested on Windows 11 with Python 3.12 and PyTorch 2.11, at
Zoology commit `1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb`.

## Setup

The experiment code runs inside a Zoology checkout. From PowerShell, in this repository's parent
folder:

```powershell
git clone -c core.autocrlf=false https://github.com/HazyResearch/zoology.git
cd zoology
git checkout 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb
git apply ..\mqar-length-distance-recall\patches\windows_and_local_results.patch
Copy-Item -Recurse ..\mqar-length-distance-recall\experiments\zoology_repro zoology\experiments\

pip install -r ..\mqar-length-distance-recall\requirements.txt
```

The patch makes two changes to Zoology's own files:

- It fixes a Windows crash, where `np.random.randint` overflowed the default 32-bit integer.
- It saves results to local files, so Weights & Biases is optional.

All commands below run from the Zoology folder. Results are written to `results/zoology_repro/`
there. Finished training runs are skipped, so every training command is safe to restart.

## Study 1: reproduction and the length test

```powershell
python -m zoology.launch zoology/experiments/zoology_repro/configs.py   # 24 runs, several hours
python -m zoology.experiments.zoology_repro.evaluate_length
python -m zoology.experiments.zoology_repro.evaluate_distance
python -m zoology.experiments.zoology_repro.plot

python -m zoology.launch zoology/experiments/zoology_repro/seeds.py     # 6 more runs
python -m zoology.experiments.zoology_repro.seeds
python -m zoology.experiments.zoology_repro.plot

python -m zoology.launch zoology/experiments/zoology_repro/gap.py       # BaseConv gap runs
python -m zoology.experiments.zoology_repro.gap
```

## Study 2: filter extension

BaseConv uses the models trained in study 1, so it needs no new training:

```powershell
python -m zoology.experiments.zoology_repro.filter_extension        # minutes
python -m zoology.experiments.zoology_repro.filter_extension_long   # lengths up to 4096
```

Hyena needs its own runs, about 20-25 minutes each on an 8 GB laptop GPU:

```powershell
# widths 64 and 128 at two learning rates; run twice: the second call adds 2 seeds of the best run
python -m zoology.launch zoology/experiments/zoology_repro/hyena_configs.py
python -m zoology.launch zoology/experiments/zoology_repro/hyena_configs.py

# the best run with frozen position inputs (3 seeds), then the ReLU and no-decay variants
python -m zoology.launch zoology/experiments/zoology_repro/hyena_frozen_configs.py
python -m zoology.launch zoology/experiments/zoology_repro/hyena_ablation_configs.py

python -m zoology.experiments.zoology_repro.hyena_extension         # about 15 minutes
```

`hyena_extension` evaluates every finished Hyena run, so it can be rerun as runs finish.

## Collecting results and figures

From this repository's root:

```powershell
python tools/collect_results.py ..\zoology\results\zoology_repro
python tools/make_figures.py
```

`collect_results.py` sorts the result files into `results/` and `figures/` and writes a table of
all Hyena runs. `make_figures.py` draws `figures/filter_extension.png` from those files. Then
`python -m pytest tests` checks the collected files and the numbers quoted in the docs.

## Sanity checks built into the scripts

The evaluation scripts stop with an error if any of these fail:

- Every filter setting must give identical answers at the training length, where no extended tap
  is used.
- BaseConv's rebuilt filter inputs must match the stored ones to within 1e-6.
- The length 4096 script must reproduce, at length 256, exactly the answers of the full-scoring
  script.
- Every query must match exactly one key, and its label must be that key's value.
- An extended Hyena filter must leave the trained taps unchanged.
