"""
Repeats the filter extension test at much longer lengths (up to 4096), to find where it stops working.

Same runs and the same four filter settings as filter_extension.py. Full output scores at length
4096 would not fit in GPU memory, so predictions are computed only at the query positions. Length
256 is included as a check: it must give exactly the answers that filter_extension.py recorded.

Read the results by distance, not by test length. The model is causal, so a query's answer depends
only on the tokens up to it, and all keys sit at the start of the sequence: distance is almost the
same as the query's position. Accuracy at a fixed distance is therefore expected to be the same at
every test length; that agreement is a consistency check, not a finding.

Writes to results/zoology_repro:
  filter_extension_long_by_distance.csv  one row per run, setting, test length and exact distance
  filter_extension_long_bins.csv         accuracy per distance bin (bins double in width), with a
                                         95% Wilson interval

Run from the repository root, after filter_extension.py:
    python -m zoology.experiments.zoology_repro.filter_extension_long
"""
import pandas as pd
import torch

from zoology.experiments.zoology_repro.configs import RESULTS_DIR
from zoology.experiments.zoology_repro.evaluate_length import get_test_data, write_csv
from zoology.experiments.zoology_repro.filter_extension import (
    RUNS, SETTINGS, load_run, query_table, set_filter, wilson_interval,
)


TEST_LENGTHS = [256, 512, 1024, 2048, 4096]
TOKENS_PER_BATCH = 65_536
BIN_EDGES = [1, 65, 129, 257, 513, 1025, 2049, 4097]  # each bin includes its low edge only


@torch.no_grad()
def query_predictions(model, data, rows, positions, device: str) -> torch.Tensor:
    """The model's answer at each query position, without scoring every position."""
    batch_size = max(1, TOKENS_PER_BATCH // data.inputs.shape[1])
    answers = torch.empty(len(rows), dtype=torch.long)
    for start in range(0, len(data), batch_size):
        hidden = model(data.inputs[start:start + batch_size].to(device), return_embeddings=True)
        here = (rows >= start) & (rows < start + batch_size)
        picked = hidden[(rows[here] - start).to(device), positions[here].to(device)]
        answers[here] = model.lm_head(picked).argmax(dim=-1).cpu()
    return answers


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    earlier = pd.read_csv(RESULTS_DIR / "filter_extension_by_distance.csv")
    rows_out = []
    for run_id, (_, num_kv_pairs) in RUNS.items():
        model, conv, config = load_run(run_id, device)
        train_length = config["data"]["train_configs"][0]["input_seq_len"]
        run = {"run_id": run_id, "train_length": train_length, "d_model": config["model"]["d_model"],
               "learning_rate": config["learning_rate"], "seed": config["seed"]}
        for length in TEST_LENGTHS:
            data = get_test_data(length, num_kv_pairs)
            rows, positions, distances, values = query_table(data, num_kv_pairs)
            labels = data.labels[rows, positions]
            for setting in SETTINGS:
                set_filter(conv, setting)
                answers = query_predictions(model, data, rows, positions, device)
                set_filter(conv, "truncated")
                correct = answers == labels
                from_sequence = (values == answers.unsqueeze(-1)).any(dim=-1)
                new = []
                for distance in distances.unique().tolist():
                    at = distances == distance
                    new.append({**run, "setting": setting, "test_length": length,
                                "num_kv_pairs": num_kv_pairs, "distance": distance,
                                "num_queries": int(at.sum()), "num_correct": int(correct[at].sum()),
                                "num_from_sequence": int(from_sequence[at].sum())})
                if length == 256:
                    # must match filter_extension.py, which scored every position
                    old = earlier[(earlier.run_id == run_id) & (earlier.setting == setting)
                                  & (earlier.test_length == 256)].set_index("distance")
                    check = pd.DataFrame(new).set_index("distance")
                    assert (old.num_correct == check.num_correct).all(), f"{run_id} {setting}: mismatch at 256"
                rows_out += new
                far = distances > train_length
                print(f"{run_id} {setting:12s} L={length}: within {correct[~far].float().mean():.4f}, "
                      f"beyond {correct[far].float().mean():.4f} ({int(far.sum())} queries)", flush=True)

    write_csv(RESULTS_DIR / "filter_extension_long_by_distance.csv", rows_out)
    df = pd.DataFrame(rows_out)
    df["distance_low"] = pd.cut(df.distance, BIN_EDGES, right=False).map(lambda b: b.left).astype(int)
    keys = ["run_id", "train_length", "d_model", "learning_rate", "seed", "setting", "test_length", "distance_low"]
    bins = df.groupby(keys, as_index=False)[["num_queries", "num_correct", "num_from_sequence"]].sum()
    bins["distance_high"] = bins.distance_low.map(dict(zip(BIN_EDGES[:-1], [e - 1 for e in BIN_EDGES[1:]])))
    bins["accuracy"] = bins.num_correct / bins.num_queries
    bins["ci_low"], bins["ci_high"] = wilson_interval(bins.num_correct, bins.num_queries)
    bins.to_csv(RESULTS_DIR / "filter_extension_long_bins.csv", index=False)


if __name__ == "__main__":
    main()
