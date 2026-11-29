# Result files

Every number in the docs comes from these files. They are produced by the scripts in
`experiments/zoology_repro/` and sorted here by `tools/collect_results.py`.

`run_id` names a training run: model, training length `L`, width `d`, learning rate `lr`, and
`-s124`/`-s125` for extra seeds. `distance` is the query position minus its key's position.
Accuracy columns are fractions from 0 to 1. The study 2 files store counts rather than only
accuracies: `num_correct` / `num_queries` is the accuracy, and `num_from_sequence` counts answers
that were one of the sequence's own values, right or wrong.

## reproduction/ (study 1)

| File | One row per |
|---|---|
| `reproduction.csv` | training run: final and best validation accuracy |
| `plotted_runs.csv` | model: the run chosen for the plot, by accuracy at length 64 |
| `length_generalization.csv` | run, test length and number of key-value pairs |
| `distance_accuracy.csv` | run, test length and distance bin |
| `gap_results.csv` | BaseConv run at length 128, width 64, with the answer check |

## seeds/ (study 1)

| File | One row per |
|---|---|
| `seed_length.csv`, `seed_distance.csv` | seed, then as above |
| `seed_length_summary.csv`, `seed_distance_summary.csv` | model and setting: mean, standard deviation, lowest and highest seed |

## baseconv_filter/ (study 2)

`setting` is the filter setting: `truncated` (Zoology's), `extrapolated` (own filter extended),
`hold` and `periodic` (probes). See [docs/filter_extension.md](../docs/filter_extension.md).

| File | One row per |
|---|---|
| `filter_extension_by_distance.csv` | run, setting, test length (64-256) and exact distance |
| `filter_extension_summary.csv` | run, setting, test length and region (`within` / `beyond` the trained distance), with a 95% Wilson interval |
| `filter_extension_bins.csv` | run, setting, test length and distance bin |
| `filter_extension_taps.csv` | run and lag: size of the extended filter's tap |
| `filter_extension_long_by_distance.csv` | run, setting, test length (256-4096) and exact distance |
| `filter_extension_long_bins.csv` | the same in doubling distance bins, with a 95% Wilson interval |

## hyena_filter/ (study 2)

Settings as above, plus `decay_held` (extended, with the decay held at its last trained value).

| File | One row per |
|---|---|
| `hyena_runs.csv` | Hyena training run: variant, width, learning rate, seed, validation accuracy |
| `hyena_extension_by_distance.csv` | run, setting, test length (64-4096) and exact distance |
| `hyena_extension_bins.csv` | the same in distance bins, with a 95% Wilson interval |
| `hyena_extension_filters.csv` | run, layer and position-input column: how far the trained inputs moved from their formula, how straight they are, tap sizes at several lags |

`variant` in `hyena_runs.csv` is `original`, `frozen_position_inputs`, `relu_filter` or `no_decay`.
