"""
Copies the result files from a Zoology checkout into this repository's results/ and figures/.

The experiment scripts write everything flat into <zoology>/results/zoology_repro/. This script
sorts those files into one folder per study and builds hyena_runs.csv, a table of every Hyena
training run, from the runs' own summary files. Model weights are not copied.

Usage, from this repository's root:
    python tools/collect_results.py ../zoology/results/zoology_repro
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

LAYOUT = {
    "results/reproduction": [
        "reproduction.csv", "length_generalization.csv", "distance_accuracy.csv",
        "plotted_runs.csv", "gap_results.csv",
    ],
    "results/seeds": [
        "seed_length.csv", "seed_distance.csv", "seed_length_summary.csv", "seed_distance_summary.csv",
    ],
    "results/baseconv_filter": [
        "filter_extension_by_distance.csv", "filter_extension_bins.csv", "filter_extension_summary.csv",
        "filter_extension_taps.csv", "filter_extension_long_by_distance.csv", "filter_extension_long_bins.csv",
    ],
    "results/hyena_filter": [
        "hyena_extension_by_distance.csv", "hyena_extension_bins.csv", "hyena_extension_filters.csv",
    ],
    "figures": ["length_generalization.png"],
}

VARIANTS = {  # run id prefix -> variant name, most specific first
    "hyena-frozenpos-": "frozen_position_inputs",
    "hyena-nodecay-": "no_decay",
    "hyena-relu-": "relu_filter",
    "hyena-": "original",
}


def hyena_runs(source: Path) -> list:
    rows = []
    for run in sorted((source / "runs").glob("hyena-*")):
        if not (run / "summary.json").exists():
            continue
        summary = json.loads((run / "summary.json").read_text())
        config = json.loads((run / "config.json").read_text())
        rows.append({
            "run_id": run.name,
            "variant": next(v for prefix, v in VARIANTS.items() if run.name.startswith(prefix)),
            "train_length": config["data"]["train_configs"][0]["input_seq_len"],
            "d_model": config["model"]["d_model"],
            "learning_rate": config["learning_rate"],
            "seed": config["seed"],
            "final_valid_accuracy": summary["final_valid_accuracy"],
            "best_valid_accuracy": summary["best_valid_accuracy"],
            "epochs_run": summary["epochs_run"],
            "num_parameters": summary["num_parameters"],
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Zoology's results/zoology_repro folder")
    source = parser.parse_args().source.resolve()

    missing = []
    for folder, names in LAYOUT.items():
        (REPO / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (source / name).exists():
                if name.endswith(".csv"):  # Unix line endings, whatever platform wrote the file
                    data = (source / name).read_bytes().replace(b"\r\n", b"\n")
                    (REPO / folder / name).write_bytes(data)
                else:
                    shutil.copy2(source / name, REPO / folder / name)
                print(f"{folder}/{name}")
            else:
                missing.append(name)

    rows = hyena_runs(source)
    if rows:
        with open(REPO / "results/hyena_filter/hyena_runs.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"results/hyena_filter/hyena_runs.csv ({len(rows)} runs)")
    if missing:
        print("not found in source (not run yet?):", ", ".join(missing))


if __name__ == "__main__":
    main()
