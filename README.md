# Recall at Unseen Distances in Efficient Language Models

An independent reproduction and extension of
[Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927)
(Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré, 2023), on the multi-query associative
recall (MQAR) task.

**Question.** A model trained on sequences of length 64 never sees a key more than 64 tokens
before its query. Does recall still work at longer distances, and if not, what limits it?

## Key findings

1. **Attention and Based generalize; BaseConv does not.** Trained at length 64 and tested up to
   length 256, Attention and Based keep about 99% recall at distances never seen in training.
   BaseConv drops to 0% for every key beyond its training length (3 seeds).
   → [Study 1](docs/reproduction.md)
2. **BaseConv's limit is its filter's length, not the model.** BaseConv's long filter is produced
   by a small network that Zoology evaluates only for the training length. Evaluating that same
   network further, with no retraining, recovers about 90% recall at up to 4 times the trained
   distance (92.2% and 89.9% in 2 of 3 seeds, against 0.0% for Zoology's filter).
   → [Study 2](docs/filter_extension.md)
3. **Hyena's filter does not extend, because of its decay window.** The same test recovers only
   about 3% for Hyena. Retraining with one change at a time ruled out trainable position inputs as
   the cause, and identified the decay window: without it, Hyena's own filter recovers 91.1% at up
   to twice the trained distance, with all 3 seeds between 91.0% and 91.1%. Removing the
   decay also raises Hyena's accuracy within the training range from 86% to 96-99%.
   → [Study 2](docs/filter_extension.md)

![Recall by distance with extended filters](figures/filter_extension.png)

*Recall by query-key distance for models trained at length 64 and tested at length 4096. Left:
BaseConv with its learned filter extended past the training range. Right: Hyena with its filter
extended, for the original model and two retrained variants. The gray line is Zoology's own
filter, which stops at the training length.*

## Studies

| | Question | Write-up |
|---|---|---|
| 1 | Do models trained at length 64 recall at unseen lengths and distances? Does Zoology's MQAR result reproduce on one 8 GB GPU? | [docs/reproduction.md](docs/reproduction.md) |
| 2 | Can a learned long-convolution filter be extended to distances it never saw? Why does it work for BaseConv and not for Hyena? | [docs/filter_extension.md](docs/filter_extension.md) |

Both studies report several seeds, give confidence intervals where they apply, and state what did
not work: BaseConv does not fully reproduce at length 128 and width 64, two BaseConv runs fail to
extend for reasons I could not find, and my first explanation for Hyena turned out to be wrong.

## Repository layout

```
experiments/zoology_repro/   experiment code; copied into a Zoology checkout to run
  configs.py, seeds.py, gap.py               study 1: training runs
  evaluate_length.py, evaluate_distance.py   study 1: evaluation
  plot.py                                    study 1: figure
  filter_extension.py, filter_extension_long.py   study 2: BaseConv
  hyena_configs.py, hyena_frozen_configs.py,
  hyena_ablation_configs.py, hyena_variants.py    study 2: Hyena training
  hyena_extension.py                              study 2: Hyena evaluation
patches/                     the two small changes to Zoology's own files
results/                     every result as CSV, one folder per study (see results/README.md)
figures/                     the figures used in the docs
tools/                       collect results from a Zoology run; draw the figures
tests/                       checks the headline numbers and the result files (no GPU needed)
docs/                        the write-ups and the step-by-step run guide
```

## Running it

The code runs inside a [Zoology](https://github.com/HazyResearch/zoology) checkout, on one 8 GB
GPU. In short:

```powershell
git clone -c core.autocrlf=false https://github.com/HazyResearch/zoology.git
cd zoology
git checkout 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb
git apply ..\mqar-length-distance-recall\patches\windows_and_local_results.patch
Copy-Item -Recurse ..\mqar-length-distance-recall\experiments\zoology_repro zoology\experiments\
pip install -r ..\mqar-length-distance-recall\requirements.txt

python -m zoology.launch zoology/experiments/zoology_repro/configs.py
python -m zoology.experiments.zoology_repro.filter_extension
```

[docs/reproducing.md](docs/reproducing.md) lists every command in order, how long each step takes,
and the sanity checks the scripts enforce.

To check the published results without a GPU, run `python -m pytest tests` from this folder. The
tests recompute every headline number in this README from the CSVs and check that the result files
are consistent: for example, that every filter setting agrees inside the training range, and that
the binned tables add up to the per-distance ones.

## Limits

This is a small synthetic study: MQAR only, 2-layer models of width 64 and 128, training at
lengths 64 and 128, at most 64 epochs, and 1 to 3 seeds per setting. Whether filter extension or
removing Hyena's decay helps on real language data is not tested. Each write-up ends with its own
list of limits.

## Credits and citation

This repository is under the Apache License 2.0 ([LICENSE](LICENSE)). The task, models and
training code are from Zoology, which is under the same license; the patch modifies those files and
stays under it. To cite this repository, use GitHub's "Cite this repository" button, which reads
[CITATION.cff](CITATION.cff). Please also cite Zoology:

```bibtex
@article{arora2023zoology,
  title={Zoology: Measuring and Improving Recall in Efficient Language Models},
  author={Arora, Simran and Eyuboglu, Sabri and Timalsina, Aman and Johnson, Isys and Poli, Michael and Zou, James and Rudra, Atri and R{\'e}, Christopher},
  journal={arXiv preprint arXiv:2312.04927},
  year={2023}
}
```

I designed and directed this study, and used an AI coding assistant (Claude Code) to write the
code and run the experiments. This is an independent project, not affiliated with the Zoology
authors.
