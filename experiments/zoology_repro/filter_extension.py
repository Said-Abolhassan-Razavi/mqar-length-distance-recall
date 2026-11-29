"""
Tests whether BaseConv's long filter can reach distances it never saw, without retraining.

BaseConv's long filter is produced by a small network (ImplicitLongConvolution) that maps each
position to one filter tap. Zoology stores the network's inputs for l_max positions only, so at
longer test lengths the filter stops at l_max taps and everything further back is invisible.
The network itself is defined for any position, so it can be asked for more taps.

Each saved BaseConv run is tested with four filter settings. The taps inside the training range
(lags 0 to l_max - 1) are bit-for-bit the same in all four; only the taps beyond it differ:
  - truncated:    Zoology's behaviour, no taps beyond l_max - 1
  - extrapolated: the model's own filter network evaluated at the further positions, using the
                  same formulas that built its stored inputs
  - hold:         every further tap copies the last trained tap (a probe, not the model's own filter)
  - periodic:     tap j copies tap j mod l_max (a probe, not the model's own filter)

The two probes ask whether the rest of the model could use far keys at all if the filter reached
them with taps like the ones it was trained with.

Writes to results/zoology_repro:
  filter_extension_by_distance.csv  one row per run, setting, test length and exact distance
  filter_extension_taps.csv         size of each filter tap, for the extrapolated filter
  filter_extension_summary.csv      accuracy within and beyond the filter's trained reach, with a
                                    95% Wilson interval, per run, setting and test length
  filter_extension_bins.csv         accuracy per distance bin, per run, setting and test length

A query at distance d needs the value token at lag d - 1, so it is beyond the trained reach when
d > l_max. Distances are always even here, because keys and queries sit at even positions.

Run from the repository root:
    python -m zoology.experiments.zoology_repro.filter_extension
"""
import json
import math

import torch

from zoology.config import ModelConfig
from zoology.model import LanguageModel
from zoology.mixers.convolution import ImplicitLongConvolution
from zoology.experiments.zoology_repro.configs import RESULTS_DIR, RUNS_DIR
from zoology.experiments.zoology_repro.evaluate_length import BATCH_SIZE, get_test_data, write_csv


SETTINGS = ["truncated", "extrapolated", "hold", "periodic"]
# run id -> (test lengths, key-value pairs). Runs trained at 128 are tested with their training
# number of pairs (8), and only the width 128 runs are used: the width 64 ones sit near 10%.
RUNS = {
    **{run_id: ([64, 128, 256], 4) for run_id in [
        "base_conv-L64-d128-lr1.0e-02",
        "base_conv-L64-d128-lr1.0e-02-s124",
        "base_conv-L64-d128-lr1.0e-02-s125",
        "base_conv-L64-d128-lr2.2e-03",
        "base_conv-L64-d64-lr1.0e-02",
        "base_conv-L64-d64-lr2.2e-03",
    ]},
    **{run_id: ([128, 256], 8) for run_id in [
        "base_conv-L128-d128-lr1.0e-02",
        "base_conv-L128-d128-lr2.2e-03",
    ]},
}
MAX_TEST_LENGTH = 256


def load_run(run_id: str, device: str):
    with open(RUNS_DIR / run_id / "config.json") as f:
        config = json.load(f)
    model = LanguageModel(ModelConfig.model_validate(config["model"]))
    model.load_state_dict(torch.load(RUNS_DIR / run_id / "model.pt", map_location=device))
    model.to(device).eval()
    convs = [m for m in model.modules() if isinstance(m, ImplicitLongConvolution)]
    assert len(convs) == 1, f"{run_id}: expected one long convolution, found {len(convs)}"
    return model, convs[0], config


def extended_inputs(conv: ImplicitLongConvolution, length: int) -> torch.Tensor:
    """The filter network's inputs for positions 0..length-1.

    Rows below l_max are the stored ones, unchanged. Further rows follow the formulas in
    zoology.mixers.convolution.PositionalEmbedding: t = n / (l_max - 1), w = 2 pi n / l_max,
    then [t, cos(f w), -sin(f w)] for each frequency f.
    """
    stored = conv.pos_emb.z  # (1, l_max, d_emb)
    l_max, d_emb = stored.shape[1], stored.shape[2]
    bands = (d_emb - 1) // 2
    n = torch.arange(length, dtype=torch.float32, device=stored.device)
    t = n / (l_max - 1)
    w = 2 * math.pi * n / l_max
    f = torch.linspace(1e-4, bands - 1, bands, device=stored.device)
    z = torch.exp(-1j * f[None, :] * w[:, None])
    rebuilt = torch.cat([t[:, None], z.real, z.imag], dim=-1)[None]
    # the formulas must reproduce the stored inputs before they are trusted beyond them
    error = (rebuilt[:, :l_max] - stored).abs().max().item()
    assert error < 1e-6, f"rebuilt filter inputs differ from the stored ones by {error}"
    return torch.cat([stored, rebuilt[:, l_max:]], dim=1)


def set_filter(conv: ImplicitLongConvolution, setting: str):
    """Replaces conv.filter for this one module. 'truncated' restores Zoology's own method."""
    conv.__dict__.pop("filter", None)
    if setting == "truncated":
        return
    l_max = conv.pos_emb.z.shape[1]
    if setting == "extrapolated":
        conv.filter = lambda l, *a, **k: conv.mlp(extended_inputs(conv, max(l, l_max))[:, :l]).transpose(1, 2)
        return
    def copied_filter(l, *a, **k):
        taps = conv.mlp(conv.pos_emb.z)  # (1, l_max, d)
        lags = torch.arange(l, device=taps.device)
        index = lags.clamp(max=l_max - 1) if setting == "hold" else lags % l_max
        return taps[:, index].transpose(1, 2)
    conv.filter = copied_filter


@torch.no_grad()
def predictions(model, data, device: str) -> torch.Tensor:
    return torch.cat([
        model(data.inputs[start:start + BATCH_SIZE].to(device)).argmax(dim=-1).cpu()
        for start in range(0, len(data), BATCH_SIZE)
    ])


def query_table(data, num_kv_pairs: int):
    """Example index, position, distance and the sequence's own values, for every query."""
    rows, positions = (data.labels != -100).nonzero(as_tuple=True)
    key_positions = torch.arange(0, 2 * num_kv_pairs, 2)
    matches = data.inputs[rows][:, key_positions] == data.inputs[rows, positions].unsqueeze(-1)
    assert (matches.sum(dim=-1) == 1).all(), "each query must match exactly one key"
    distances = positions - key_positions[matches.int().argmax(dim=-1)]
    values = data.inputs[rows][:, key_positions + 1]
    assert (values.gather(1, matches.int().argmax(dim=-1, keepdim=True)).squeeze(1)
            == data.labels[rows, positions]).all(), "the label must be the matching key's value"
    return rows, positions, distances, values


@torch.no_grad()
def filter_taps(conv: ImplicitLongConvolution) -> torch.Tensor:
    set_filter(conv, "extrapolated")
    taps = conv.filter(MAX_TEST_LENGTH)[0]  # (d, length)
    set_filter(conv, "truncated")
    return taps.norm(dim=0).cpu()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    distance_rows, tap_rows = [], []
    for run_id, (test_lengths, num_kv_pairs) in RUNS.items():
        model, conv, config = load_run(run_id, device)
        l_max = conv.pos_emb.z.shape[1]
        train_length = config["data"]["train_configs"][0]["input_seq_len"]
        assert l_max == train_length, f"{run_id}: filter length {l_max} != training length {train_length}"
        run = {"run_id": run_id, "train_length": train_length, "d_model": config["model"]["d_model"],
               "learning_rate": config["learning_rate"], "seed": config["seed"]}

        for lag, size in enumerate(filter_taps(conv).tolist()):
            tap_rows.append({**run, "lag": lag, "in_training_range": lag < l_max, "tap_norm": size})

        for length in test_lengths:
            data = get_test_data(length, num_kv_pairs)
            rows, positions, distances, values = query_table(data, num_kv_pairs)
            labels = data.labels[rows, positions]
            reference = None
            for setting in SETTINGS:
                set_filter(conv, setting)
                answers = predictions(model, data, device)[rows, positions]
                set_filter(conv, "truncated")
                if length <= l_max:
                    # no tap beyond the training range is used, so every setting must agree exactly
                    if reference is None:
                        reference = answers
                    assert torch.equal(answers, reference), f"{run_id} {setting} changed L={length}"
                correct = answers == labels
                from_sequence = (values == answers.unsqueeze(-1)).any(dim=-1)
                for distance in distances.unique().tolist():
                    at = distances == distance
                    distance_rows.append({
                        **run, "setting": setting, "test_length": length, "num_kv_pairs": num_kv_pairs,
                        "distance": distance, "num_queries": int(at.sum()),
                        "num_correct": int(correct[at].sum()),
                        "num_from_sequence": int(from_sequence[at].sum()),
                    })
                far = distances > l_max  # the value sits at lag distance - 1, the last tap is l_max - 1
                print(f"{run_id} {setting:12s} L={length}: accuracy {correct.float().mean():.4f}"
                      + (f", beyond reach {correct[far].float().mean():.4f} on {int(far.sum())} queries"
                         if far.any() else ""))

    write_csv(RESULTS_DIR / "filter_extension_by_distance.csv", distance_rows)
    write_csv(RESULTS_DIR / "filter_extension_taps.csv", tap_rows)
    summarize()


def wilson_interval(correct, total, z: float = 1.96):
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return centre - half, centre + half


def summarize():
    """Builds the summary tables from filter_extension_by_distance.csv, without rerunning models."""
    import pandas as pd

    df = pd.read_csv(RESULTS_DIR / "filter_extension_by_distance.csv")
    keys = ["run_id", "train_length", "d_model", "learning_rate", "seed", "setting", "test_length"]
    counts = ["num_queries", "num_correct", "num_from_sequence"]

    df["region"] = (df.distance > df.train_length).map({True: "beyond", False: "within"})
    summary = df.groupby(keys + ["region"], as_index=False)[counts].sum()
    summary["accuracy"] = summary.num_correct / summary.num_queries
    summary["ci_low"], summary["ci_high"] = wilson_interval(summary.num_correct, summary.num_queries)
    summary["answers_from_sequence"] = summary.num_from_sequence / summary.num_queries
    summary.to_csv(RESULTS_DIR / "filter_extension_summary.csv", index=False)

    edges = [1, 17, 33, 49, 65, 97, 129, 161, 193, 225, 257]  # each bin includes its low edge only
    df["distance_low"] = pd.cut(df.distance, edges, right=False).map(lambda b: b.left).astype(int)
    bins = df.groupby(keys + ["distance_low"], as_index=False)[counts].sum()
    bins["distance_high"] = bins.distance_low.map(dict(zip(edges[:-1], [e - 1 for e in edges[1:]])))
    bins["accuracy"] = bins.num_correct / bins.num_queries
    bins.to_csv(RESULTS_DIR / "filter_extension_bins.csv", index=False)


if __name__ == "__main__":
    main()
