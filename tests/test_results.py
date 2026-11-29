"""
Checks the result files: the numbers quoted in README.md and docs/, and invariants that every
result must satisfy. No GPU or Zoology checkout is needed.

Run from the repository root:
    python -m pytest tests
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAIN_LENGTH = 64

BASECONV_SEEDS = {123: "base_conv-L64-d128-lr1.0e-02", 124: "base_conv-L64-d128-lr1.0e-02-s124",
                  125: "base_conv-L64-d128-lr1.0e-02-s125"}


@lru_cache
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def accuracy(rows: pd.DataFrame) -> float:
    return rows.num_correct.sum() / rows.num_queries.sum()


# ---------------------------------------------------------------- numbers quoted in the docs


def test_attention_and_based_recall_beyond_training_distance():
    """README finding 1, docs/reproduction.md: at least 99.86% and 98.04% beyond distance 64."""
    df = load("seeds/seed_distance.csv")
    beyond = df[df.distance_low > TRAIN_LENGTH]
    assert set(beyond.seed) == {123, 124, 125}
    # the docs quote these minimums to two decimals
    assert round(beyond[beyond.model == "attention"].accuracy.min() * 100, 2) == 99.86
    assert round(beyond[beyond.model == "based"].accuracy.min() * 100, 2) == 98.04
    assert beyond[beyond.model == "base_conv"].accuracy.max() == 0


def test_baseconv_extended_filter_headline():
    """README finding 2: 92.2% and 89.9% beyond the trained distance, against 0.0% for Zoology's."""
    s = load("baseconv_filter/filter_extension_summary.csv")
    s = s[(s.test_length == 256) & (s.region == "beyond")].set_index(["run_id", "setting"]).accuracy
    assert round(s[BASECONV_SEEDS[123], "extrapolated"] * 100, 1) == 92.2
    assert round(s[BASECONV_SEEDS[124], "extrapolated"] * 100, 1) == 89.9
    for run_id in BASECONV_SEEDS.values():
        assert round(s[run_id, "truncated"] * 100, 1) == 0.0


def hyena_bin(prefix: str, setting: str, low: int, high: int, test_length: int = 4096) -> pd.DataFrame:
    df = load("hyena_filter/hyena_extension_by_distance.csv")
    return df[df.run_id.str.match(prefix) & (df.setting == setting) & (df.test_length == test_length)
              & (df.distance >= low) & (df.distance <= high)]


def test_hyena_original_filter_does_not_extend():
    """README finding 3: about 3% (3.2% at distances 65-128, pooled over 3 seeds)."""
    rows = hyena_bin(r"hyena-L64-d128-lr2\.2e-03", "extrapolated", 65, 128)
    assert rows.run_id.nunique() == 3
    assert round(accuracy(rows) * 100, 1) == 3.2


def test_hyena_without_decay_extends():
    """README finding 3: 91.1% pooled, and every seed between 91.0% and 91.1%."""
    rows = hyena_bin(r"hyena-nodecay-", "extrapolated", 65, 128)
    assert rows.run_id.nunique() == 3
    assert round(accuracy(rows) * 100, 1) == 91.1
    for _, seed_rows in rows.groupby("run_id"):
        assert round(accuracy(seed_rows) * 100, 1) in (91.0, 91.1)


def test_frozen_position_inputs_do_not_help():
    """docs/filter_extension.md: 2.9% at distances 65-128 with frozen inputs."""
    rows = hyena_bin(r"hyena-frozenpos-", "extrapolated", 65, 128)
    assert rows.run_id.nunique() == 3
    assert round(accuracy(rows) * 100, 1) == 2.9


def test_hyena_training_accuracy():
    """README finding 3 and docs: within-range accuracy of each Hyena variant."""
    runs = load("hyena_filter/hyena_runs.csv")
    best = runs[(runs.d_model == 128) & (runs.learning_rate.round(5) == 0.00215)]
    acc = best.groupby("variant").final_valid_accuracy
    assert acc.count().to_dict() == {"original": 3, "frozen_position_inputs": 3, "no_decay": 3, "relu_filter": 1}
    assert (acc.min().round(3).to_dict(), acc.max().round(3).to_dict()) == (
        {"frozen_position_inputs": 0.825, "no_decay": 0.961, "original": 0.861, "relu_filter": 0.922},
        {"frozen_position_inputs": 0.839, "no_decay": 0.986, "original": 0.863, "relu_filter": 0.922},
    )


# ---------------------------------------------------------------- invariants


BY_DISTANCE = [
    "baseconv_filter/filter_extension_by_distance.csv",
    "baseconv_filter/filter_extension_long_by_distance.csv",
    "hyena_filter/hyena_extension_by_distance.csv",
]


@pytest.mark.parametrize("name", BY_DISTANCE)
def test_counts_are_consistent(name):
    """A correct answer is always one of the sequence's values, so correct <= from_sequence <= all."""
    df = load(name)
    assert (df.num_correct <= df.num_from_sequence).all()
    assert (df.num_from_sequence <= df.num_queries).all()
    assert (df.distance % 2 == 0).all(), "keys and queries sit at even positions"


@pytest.mark.parametrize("name", [BY_DISTANCE[0], BY_DISTANCE[2]])
def test_settings_agree_inside_training_range(name):
    """At the training length no extended tap is used, so every filter setting must agree."""
    df = load(name)
    at_train = df[df.test_length == df.train_length]
    spread = at_train.groupby(["run_id", "distance"]).num_correct.agg(["min", "max"])
    assert len(spread) > 0
    assert (spread["min"] == spread["max"]).all()


def test_long_evaluation_matches_full_evaluation():
    """The query-only evaluation up to 4096 must reproduce the full evaluation at length 256."""
    keys = ["run_id", "setting", "distance"]
    full = load(BY_DISTANCE[0])
    long = load(BY_DISTANCE[1])
    full = full[full.test_length == 256].set_index(keys).num_correct.sort_index()
    long = long[long.test_length == 256].set_index(keys).num_correct.sort_index()
    pd.testing.assert_series_equal(full, long)


@pytest.mark.parametrize("bins, by_distance", [
    ("baseconv_filter/filter_extension_long_bins.csv", BY_DISTANCE[1]),
    ("hyena_filter/hyena_extension_bins.csv", BY_DISTANCE[2]),
])
def test_bins_add_up(bins, by_distance):
    """Binned tables must contain exactly the per-distance counts."""
    b = load(bins).groupby(["run_id", "setting", "test_length"])[["num_queries", "num_correct"]].sum()
    d = load(by_distance).groupby(["run_id", "setting", "test_length"])[["num_queries", "num_correct"]].sum()
    pd.testing.assert_frame_equal(b.sort_index(), d.sort_index())


def test_frozen_runs_kept_their_position_inputs():
    """Frozen-input runs must still have their formula inputs; all other runs moved them.

    The tolerance is float32 rounding, the same 1e-6 that hyena_extension.py uses.
    """
    f = load("hyena_filter/hyena_extension_filters.csv")
    frozen = f.run_id.str.startswith("hyena-frozenpos-")
    assert f[frozen].inputs_frozen.all() and (f[frozen].max_move_from_formula < 1e-6).all()
    assert (f[~frozen].groupby("run_id").max_move_from_formula.max() > 0.9).all()
    assert not f[~frozen].inputs_frozen.any()
