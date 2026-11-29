# Can a learned long filter reach distances it never saw?

This is the second study in this repository. The first ([reproduction.md](reproduction.md)) found
that BaseConv recalls nothing beyond its training length, while Attention and Based keep working.
Here I ask why, and whether it can be fixed without retraining.

**Summary.** BaseConv's failure is a filter-length limit, not a limit of the rest of the model.
Its learned filter can be extended past the training range, and recall comes back: about 90%
at up to 4 times the trained distance, in 2 of 3 seeds. The same test fails for Hyena. Controlled
retraining shows the cause is Hyena's decay window: without it, Hyena's own filter recovers 91%
recall at up to twice its trained distance (3 of 3 seeds), and it also learns the task better.

![Recall by distance with extended filters](../figures/filter_extension.png)

## Background

In MQAR, a sequence starts with key-value pairs and later asks for keys again. The model must
answer with the value that followed the key. A query's **distance** is its position minus the
position of its key. The value sits one token after the key, at lag `distance - 1`.

BaseConv and Hyena mix tokens with a **long convolution**. Its filter has one tap per lag, and the
taps are not stored directly: a small network maps each position to its tap. Zoology computes the
network's inputs for `l_max` positions only, where `l_max` is the training length. At longer test
lengths, every lag of `l_max` or more gets no tap. So a model trained at length 64 cannot see any
value more than 63 tokens back, and every query with a distance above 64 fails. The first study
measured exactly this: 0.00% in every distance bin above 64.

But the filter network is defined for any position. It can be asked for more taps.

## Method

Each trained model is tested with several **filter settings**. All settings give bit-for-bit the
same taps inside the training range (lags 0 to 63), and the scripts check that every setting gives
identical answers at the training length. Only the taps beyond the range differ:

| Setting | Taps beyond the training range | Role |
|---|---|---|
| `truncated` | none (zero) | Zoology's behaviour, the baseline |
| `extrapolated` | the model's own filter network, evaluated at the further positions | the test |
| `decay_held` | as `extrapolated`, but Hyena's decay stays at its last trained value | Hyena only |
| `hold` | every further tap copies the last trained tap | probe |
| `periodic` | tap `j` copies tap `j mod 64` | probe |

`extrapolated` is the question of this study: does the model's own filter, asked for taps it was
never trained to produce, still work? The two probes do not use the model's own filter. They ask a
different question: if the filter did reach far keys with taps like its trained ones, could the
rest of the model use them?

For the filter network's inputs at further positions, BaseConv's inputs are fixed formulas of the
position, so the same formulas are used; the scripts first check that the formulas reproduce the
stored inputs to within 1e-6. Hyena's inputs are trainable in Zoology and move during training, so
for them each input column is continued along its least-squares straight line; for runs where the
inputs were frozen, the exact formula is used.

Tests run at lengths 64 to 4096, with 4 key-value pairs and 3,000 test sequences per length. The
models are causal, so a query's answer depends only on the tokens before it: accuracy at a given
distance does not depend on the test length, and results are read by distance. Intervals are 95%
Wilson intervals over queries. They capture test-set noise only, not seed-to-seed variation, which
is why seeds are reported separately.

## BaseConv

Models from the first study, trained at length 64 with 4 key-value pairs. Accuracy beyond the
trained distance is measured at test length 256, so it covers distances 65 to 256 (up to 4 times
the trained distance).

| Run | Within reach (1-64) | Cut off | Own filter extended | Hold probe | Periodic probe |
|---|---|---|---|---|---|
| width 128, lr 1e-2, seed 123 | 93.5% | 0.0% | **92.2%** (91.2-93.0) | 91.1% | 89.5% |
| width 128, lr 1e-2, seed 124 | 90.3% | 0.0% | **89.9%** (88.9-90.9) | 88.8% | 87.5% |
| width 128, lr 1e-2, seed 125 | 40.4% | 0.0% | 28.8% (27.3-30.4) | 37.2% | 35.3% |
| width 128, lr 2.2e-3 | 73.4% | 0.0% | 73.3% | 70.4% | 68.3% |
| width 64, lr 1e-2 | 55.9% | 0.0% | 56.5% | 54.1% | 52.2% |
| width 64, lr 2.2e-3 | 45.2% | 0.0% | 12.6% | 13.3% | 19.6% |

For the two strong seeds, the extended filter recovers almost all of the within-reach accuracy.
How far it carries, with the own filter extended (test length 4096):

| Distance | 1-64 | 65-128 | 129-256 | 257-512 | 513-1024 | 1025-2048 | 2049-4096 |
|---|---|---|---|---|---|---|---|
| seed 123 | 93.1% | 93.3% | 90.9% | 79.6% | 50.7% | 13.1% | 1.0% |
| seed 124 | 91.0% | 91.3% | 90.4% | 80.4% | 54.6% | 14.6% | 1.7% |

Recall holds to about 4 times the trained distance, then fades: about half at 8 to 16 times and
almost none at 32 times. The two width 128 runs trained at length 128 (with 8 pairs) show the
same pattern: 50.3% beyond their trained distance against 51.0% within, for learning rate 1e-2.

Two runs do not extend well: seed 125 beyond distance 128, and width 64 at learning rate 2.2e-3.
Both are also weak within reach. I tested one explanation, sign changes in the extended filter,
and it did not fit the data. **Their failure is unexplained.**

## Hyena

Zoology's Hyena has the same kind of learned filter, so the same test applies. I trained it at
length 64 with the same data, widths and learning rates as BaseConv
([hyena_configs.py](../experiments/zoology_repro/hyena_configs.py)): two Hyena layers, no MLP,
no position table, and Zoology's default Hyena settings. The best run (width 128, learning rate
2.2e-3) reached 86.3% at length 64 and was repeated with seeds 124 and 125 (86.2%, 86.1%).

Hyena's filter differs from BaseConv's in three ways:
1. Its filter network uses **sine activations**; BaseConv's uses ReLU.
2. Each tap is multiplied by a **decay window**, `exp(-t * |delta|)`, with `t` running from 0 to 1
   over the training length and a fixed decay rate per channel.
3. Its **position inputs are trainable**. Zoology's Hyena asks for them to train at a learning
   rate of 1e-5, but Zoology's trainer builds one AdamW optimizer over all parameters, so this
   per-parameter setting is ignored and they train at the full learning rate. After training they
   are far from their formula, whose values lie between -1 and 1: the largest change per run is
   between 1.0 and 5.9.

### Result: the original Hyena's filter does not extend

| Original Hyena, 3 seeds | Within reach (1-64) | Cut off | Own filter extended | Decay held | Periodic probe |
|---|---|---|---|---|---|
| seed 123 | 84.6% | 0.5% | 2.6% | 7.7% | 68.3% |
| seed 124 | 83.8% | 0.4% | 2.8% | 11.4% | 67.9% |
| seed 125 | 83.7% | 0.3% | 1.8% | 7.4% | 63.7% |

(Test length 256, distances 65 to 256.) Extending the filter barely helps. But the periodic probe
recovers 64-68%, so the rest of the model can use far keys: the problem is in the filter.

### Finding the cause

I retrained the best Hyena setup three times, each time changing exactly one thing, on the same
data and seeds. For the ReLU and no-decay variants I checked, tensor by tensor, that every starting
weight equals the original's; the only differences are the removed sine frequencies and the
switched-off decay.

| Variant | What changed | Seeds | Within reach, length 64 | Own filter extended, distance 65-128 |
|---|---|---|---|---|
| Original | nothing | 3 | 86.1-86.3% | 3.2% |
| Position inputs frozen | `lr_pos_emb=0.0`, so the inputs keep their formula | 3 | 82.5-83.9% | 2.9% |
| ReLU filter network | sine activations replaced by ReLU | 1 | 92.2% | 4.2% (54.7% with decay held) |
| **Decay window removed** | `modulate=False` | 3 | **96.1-98.6%** | **91.1%** |

(Within-reach accuracy is the final validation accuracy; distance 65-128 is pooled over seeds.)

1. **Trainable position inputs are not the cause.** Freezing them changes nothing beyond the
   training range. This was my first hypothesis, and this test ruled it out.
2. **The decay window is the main cause.** Without it, Hyena's own extended filter reaches 91.1%
   at distances 65-128, and the three seeds agree closely (91.0%, 91.1%, 91.1%). With the decay,
   the taps at 4 times the training length are about 0. The decay also hurts inside the training
   range: the original Hyena drops to 65% at distances 33-64, while the no-decay model holds 97%.
3. **The activation may set how far the filter extends.** Without decay, the sine filter fades
   quickly: 61.9% at 129-256 and 11.2% at 257-512. The ReLU run, with decay held at test time,
   is lower near the trained range but flatter: 54.7%, 57.6% and 44.2% over the same bins. This
   fits BaseConv's ReLU filter extending furthest, but it is **one seed**, and the ReLU model still
   trained with the decay, so it is a lead, not a result.

Recall by distance, test length 4096, pooled over seeds:

| Distance | 1-16 | 17-32 | 33-64 | 65-128 | 129-256 | 257-512 | 513-1024 |
|---|---|---|---|---|---|---|---|
| Original, extended (3 seeds) | 88.9% | 86.9% | 65.3% | 3.2% | 0.0% | 0.0% | 0.0% |
| Frozen inputs, extended (3 seeds) | 86.6% | 82.1% | 61.8% | 2.9% | 0.1% | 0.0% | 0.0% |
| No decay, extended (3 seeds) | 97.1% | 96.9% | 96.7% | 91.1% | 61.9% | 11.2% | 0.2% |
| No decay, periodic probe (3 seeds) | 97.1% | 96.9% | 96.7% | 96.4% | 94.1% | 86.4% | 60.9% |
| ReLU, decay held (1 seed) | 92.5% | 91.3% | 87.5% | 54.7% | 57.6% | 44.2% | 14.2% |

The periodic probe on the no-decay model stays above 86% out to distance 512: once the filter
reaches far keys with useful taps, the rest of Hyena uses them almost perfectly.

## What this shows

- **For BaseConv, the distance limit is the filter's length, not the model.** The first study's
  0% beyond the training length can be recovered, without retraining, by extending the learned
  filter: about 90% at up to 4 times the trained distance in 2 of 3 seeds.
- **Whether a learned filter extends depends on how it is built.** Hyena's decay window stops its
  filter from extending, and removing it recovers most of the recall at up to twice the trained
  distance. One candidate cause, trainable position inputs, was tested and ruled out.
- **The rest of both models is not the bottleneck.** Probe filters that reach far keys with
  trained-like taps recover most of the recall in every strong run.

## Limits

- This is a small synthetic study: MQAR only, 2-layer models, widths 64 and 128, one training
  length for Hyena (64), and at most 64 epochs. Most models stay below the 99% that Attention reaches.
- Seeds are few: 3 for the main runs, 1 for the ReLU variant and for most BaseConv runs.
- Two BaseConv runs fail to extend for reasons I could not find.
- Removing Hyena's decay window helps here, but the decay exists to bias Hyena toward recent
  tokens, which may matter on real language data. Nothing here tests that.
- I have not compared filter extension with simply training at the longer length.
- Hyena's straight-line continuation of trained position inputs is one choice among many. The
  frozen-input runs avoid that choice and give the same result.
- I found no earlier work that tests this, but I have not done a full literature review. The Hyena
  paper trains a separate model for each length and does not evaluate filter extension.

## Code

| File | What it does |
|---|---|
| [filter_extension.py](../experiments/zoology_repro/filter_extension.py) | BaseConv filter settings, tests at lengths 64-256, summary tables |
| [filter_extension_long.py](../experiments/zoology_repro/filter_extension_long.py) | the same at lengths up to 4096, scoring query positions only |
| [hyena_configs.py](../experiments/zoology_repro/hyena_configs.py) | Hyena training: widths and learning rates, then 2 more seeds of the best |
| [hyena_frozen_configs.py](../experiments/zoology_repro/hyena_frozen_configs.py) | the best Hyena with frozen position inputs, 3 seeds |
| [hyena_variants.py](../experiments/zoology_repro/hyena_variants.py) | Hyena with a ReLU filter network |
| [hyena_ablation_configs.py](../experiments/zoology_repro/hyena_ablation_configs.py) | the ReLU and no-decay variants |
| [hyena_extension.py](../experiments/zoology_repro/hyena_extension.py) | Hyena filter settings, tests at lengths 64-4096, filter diagnostics |

Result files are described in [results/README.md](../results/README.md).
