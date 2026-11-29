"""
The filter extension test of filter_extension.py, for Hyena (trained by hyena_configs.py).

Zoology's Hyena refuses inputs longer than l_max. Here that check is lifted for evaluation only,
by raising the module's l_max attribute; no weights change. Both Hyena layers have their own long
filter, and every setting below is applied to both. Hyena's filter is
    taps(n) = network(inputs[n]) * exp(-t[n] * |delta|)
where inputs[n] is a 3-number position input, t[n] = n / (l_max - 1), and delta is a fixed decay
rate per channel. Unlike BaseConv's, Hyena's position inputs are trainable, and Zoology's trainer
updates them at the full learning rate, so after training they need not follow their formula.

Settings (taps for lags below l_max are identical in all of them):
  - truncated:      Zoology's behaviour, no taps beyond l_max - 1
  - extrapolated:   position inputs that still equal their formula (runs of hyena_frozen_configs.py)
                    continue by that formula; trained ones continue each column along its
                    least-squares straight line over the trained positions. t continues as
                    n / (l_max - 1).
  - decay_held:     as extrapolated, but the decay stays at its value for lag l_max - 1
  - hold, periodic: copies of the trained taps, as in filter_extension.py (probes)

Writes to results/zoology_repro:
  hyena_extension_by_distance.csv  one row per run, setting, test length and exact distance
  hyena_extension_bins.csv         accuracy per distance bin, with a 95% Wilson interval
  hyena_extension_filters.csv      per run and layer: how far the trained position inputs moved
                                   from their formula, how straight they are, and tap sizes

Run from the repository root, after training with hyena_configs.py:
    python -m zoology.experiments.zoology_repro.hyena_extension
"""
import json

import pandas as pd
import torch

from zoology.config import ModelConfig
from zoology.model import LanguageModel
from zoology.mixers.hyena import Hyena
from zoology.experiments.zoology_repro.configs import RESULTS_DIR, RUNS_DIR
from zoology.experiments.zoology_repro.evaluate_length import get_test_data, write_csv
from zoology.experiments.zoology_repro.filter_extension import query_table, wilson_interval
from zoology.experiments.zoology_repro.filter_extension_long import query_predictions


SETTINGS = ["truncated", "extrapolated", "decay_held", "hold", "periodic"]
TEST_LENGTHS = [64, 128, 256, 512, 1024, 2048, 4096]
NUM_KV_PAIRS = 4
BIN_EDGES = [1, 65, 129, 193, 257, 513, 1025, 2049, 4097]  # each bin includes its low edge only


def load_run(run_id: str, device: str):
    with open(RUNS_DIR / run_id / "config.json") as f:
        config = json.load(f)
    model = LanguageModel(ModelConfig.model_validate(config["model"]))
    model.load_state_dict(torch.load(RUNS_DIR / run_id / "model.pt", map_location=device))
    model.to(device).eval()
    mixers = [m for m in model.modules() if isinstance(m, Hyena)]
    assert len(mixers) == config["model"]["n_layers"], f"{run_id}: expected one Hyena per layer"
    for mixer in mixers:
        mixer.l_max = 10 ** 9  # evaluation only: lets longer inputs through Hyena's length check
    return model, mixers, config


def formula_inputs(l_max: int, length: int, d_emb: int) -> torch.Tensor:
    """Hyena's position inputs as zoology.mixers.hyena.PositionalEmbedding defines them."""
    import math
    bands = (d_emb - 1) // 2
    n = torch.arange(length, dtype=torch.float32)
    t = n / (l_max - 1)
    w = 2 * math.pi * n / l_max
    f = torch.linspace(1e-4, bands - 1, bands)
    z = torch.exp(-1j * f[None, :] * w[:, None])
    return torch.cat([t[:, None], z.real, z.imag], dim=-1)


def line_fit(stored: torch.Tensor):
    """Least-squares straight line per column over the trained positions: (slope, intercept)."""
    n = torch.arange(stored.shape[0], dtype=stored.dtype, device=stored.device)
    design = torch.stack([n, torch.ones_like(n)], dim=1)
    coef = torch.linalg.lstsq(design, stored).solution  # (2, columns)
    return coef[0], coef[1]


def follows_formula(fn) -> bool:
    """True when the stored position inputs still equal their formula (frozen during training)."""
    z = fn.pos_emb.z[0]
    formula = formula_inputs(z.shape[0], z.shape[0], z.shape[1]).to(z.device)
    return (z - formula).abs().max().item() < 1e-6


def extended_inputs(fn, length: int):
    """Position inputs and decay times for lags 0..length-1; stored rows are kept unchanged.

    Inputs that still equal their formula continue by that formula; trained ones continue along
    their least-squares straight line.
    """
    z, t = fn.pos_emb.z[0], fn.pos_emb.t[0]  # (l_max, d_emb), (l_max, 1)
    l_max = z.shape[0]
    if length <= l_max:
        return z[:length], t[:length]
    n = torch.arange(l_max, length, dtype=z.dtype, device=z.device)[:, None]
    if follows_formula(fn):
        z_far = formula_inputs(l_max, length, z.shape[1]).to(z.device)[l_max:]
    else:
        slope, intercept = line_fit(z)
        z_far = n * slope + intercept
    t_far = n / (l_max - 1)
    return torch.cat([z, z_far]), torch.cat([t, t_far])


def taps(fn, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The filter for given inputs, exactly as Filter.filter computes it: (1, lags, channels)."""
    h = fn.implicit_filter(z[None])
    if fn.modulate:
        h = fn.modulation(t[None], h)
    if fn.normalized:
        h = h / torch.norm(h, dim=-1, p=1, keepdim=True)
    return h


def set_filter(fn, setting: str):
    fn.__dict__.pop("filter", None)
    if setting == "truncated":
        return
    l_max = fn.pos_emb.z.shape[1]

    def extended(l, *args, **kwargs):
        z, t = extended_inputs(fn, max(l, l_max))
        if setting == "decay_held":
            t = t.clamp(max=t[l_max - 1].item())
        return taps(fn, z[:l], t[:l])

    def copied(l, *args, **kwargs):
        trained = Filter_filter(fn, l_max)
        lags = torch.arange(l, device=trained.device)
        index = lags.clamp(max=l_max - 1) if setting == "hold" else lags % l_max
        return trained[:, index]

    fn.filter = extended if setting in ("extrapolated", "decay_held") else copied


def Filter_filter(fn, length: int) -> torch.Tensor:
    """Zoology's own filter method, bypassing any replacement set on the instance."""
    return type(fn).filter(fn, length)


@torch.no_grad()
def filter_diagnostics(run: dict, mixers) -> list:
    rows = []
    for layer, mixer in enumerate(mixers):
        fn = mixer.filter_fn
        z = fn.pos_emb.z[0]
        l_max, d_emb = z.shape
        formula = formula_inputs(l_max, l_max, d_emb).to(z.device)
        slope, intercept = line_fit(z)
        n = torch.arange(l_max, dtype=z.dtype, device=z.device)[:, None]
        straightness = (z - (n * slope + intercept)).abs().max(dim=0).values
        trained_taps = Filter_filter(fn, l_max)[0]  # (l_max, channels)
        set_filter(fn, "extrapolated")
        far = fn.filter(4 * l_max)[0]
        set_filter(fn, "decay_held")
        far_held = fn.filter(4 * l_max)[0]
        set_filter(fn, "truncated")
        assert torch.allclose(far[:l_max], trained_taps), "extension changed the trained taps"
        for col in range(d_emb):
            rows.append({**run, "layer": layer, "input_column": col,
                         "inputs_frozen": follows_formula(fn),
                         "max_move_from_formula": (z[:, col] - formula[:, col]).abs().max().item(),
                         "column_range": (z[:, col].max() - z[:, col].min()).item(),
                         "max_distance_from_line": straightness[col].item(),
                         "tap_norm_lag0": trained_taps[0].norm().item(),
                         "tap_norm_last_trained": trained_taps[-1].norm().item(),
                         "tap_norm_lag_2x": far[2 * l_max - 1].norm().item(),
                         "tap_norm_lag_4x": far[4 * l_max - 1].norm().item(),
                         "decay_held_tap_norm_lag_4x": far_held[4 * l_max - 1].norm().item()})
    return rows


def finished_runs() -> list:
    return sorted(p.name for p in RUNS_DIR.glob("hyena-*") if (p / "summary.json").exists())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    distance_rows, filter_rows = [], []
    for run_id in finished_runs():
        model, mixers, config = load_run(run_id, device)
        train_length = config["data"]["train_configs"][0]["input_seq_len"]
        run = {"run_id": run_id, "train_length": train_length, "d_model": config["model"]["d_model"],
               "learning_rate": config["learning_rate"], "seed": config["seed"]}
        filter_rows += filter_diagnostics(run, mixers)
        for length in TEST_LENGTHS:
            data = get_test_data(length, NUM_KV_PAIRS)
            rows, positions, distances, values = query_table(data, NUM_KV_PAIRS)
            labels = data.labels[rows, positions]
            reference = None
            for setting in SETTINGS:
                for mixer in mixers:
                    set_filter(mixer.filter_fn, setting)
                answers = query_predictions(model, data, rows, positions, device)
                for mixer in mixers:
                    set_filter(mixer.filter_fn, "truncated")
                if length <= train_length:
                    if reference is None:
                        reference = answers
                    assert torch.equal(answers, reference), f"{run_id} {setting} changed L={length}"
                correct = answers == labels
                from_sequence = (values == answers.unsqueeze(-1)).any(dim=-1)
                for distance in distances.unique().tolist():
                    at = distances == distance
                    distance_rows.append({**run, "setting": setting, "test_length": length,
                                          "num_kv_pairs": NUM_KV_PAIRS, "distance": distance,
                                          "num_queries": int(at.sum()), "num_correct": int(correct[at].sum()),
                                          "num_from_sequence": int(from_sequence[at].sum())})
                far = distances > train_length
                print(f"{run_id} {setting:12s} L={length}: within {correct[~far].float().mean():.4f}"
                      + (f", beyond {correct[far].float().mean():.4f} ({int(far.sum())} queries)" if far.any() else ""),
                      flush=True)

    write_csv(RESULTS_DIR / "hyena_extension_by_distance.csv", distance_rows)
    write_csv(RESULTS_DIR / "hyena_extension_filters.csv", filter_rows)
    df = pd.DataFrame(distance_rows)
    df["distance_low"] = pd.cut(df.distance, BIN_EDGES, right=False).map(lambda b: b.left).astype(int)
    keys = ["run_id", "train_length", "d_model", "learning_rate", "seed", "setting", "test_length", "distance_low"]
    bins = df.groupby(keys, as_index=False)[["num_queries", "num_correct", "num_from_sequence"]].sum()
    bins["distance_high"] = bins.distance_low.map(dict(zip(BIN_EDGES[:-1], [e - 1 for e in BIN_EDGES[1:]])))
    bins["accuracy"] = bins.num_correct / bins.num_queries
    bins["ci_low"], bins["ci_high"] = wilson_interval(bins.num_correct, bins.num_queries)
    bins.to_csv(RESULTS_DIR / "hyena_extension_bins.csv", index=False)


if __name__ == "__main__":
    main()
