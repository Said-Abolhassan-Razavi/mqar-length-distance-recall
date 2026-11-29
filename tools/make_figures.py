"""
Draws figures/filter_extension.png from the CSVs in results/.

Left: BaseConv trained at length 64, with Zoology's filter (cut off at 64 taps) and with its own
learned filter extended past 64, one line per seed. Right: Hyena trained at length 64, with its
own filter extended, for the original model and two retrained variants, each pooled over 3 seeds.
Accuracy is per distance bin, from the length 4096 test set; the model is causal, so a query's
answer does not depend on the test length, only on its distance.

Usage, from this repository's root:
    python tools/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TEST_LENGTH = 4096
TRAIN_LENGTH = 64

# reference palette (light): categorical slots 1-3 in fixed order, gray for the baseline
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


BIN_EDGES = [1, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097]  # each bin includes its low edge only


def pooled(rows: pd.DataFrame, beyond_only: bool = False) -> pd.DataFrame:
    """Accuracy per distance bin from per-distance rows, summing queries over the given runs."""
    rows = rows.assign(distance_low=pd.cut(rows.distance, BIN_EDGES, right=False).map(lambda b: b.left).astype(int))
    g = rows.groupby("distance_low", as_index=False)[["num_correct", "num_queries"]].sum()
    g["distance_high"] = g.distance_low.map(dict(zip(BIN_EDGES[:-1], [e - 1 for e in BIN_EDGES[1:]])))
    g["accuracy"] = g.num_correct / g.num_queries
    g["centre"] = np.sqrt(g.distance_low * g.distance_high)  # geometric centre, for a log axis
    g = g.sort_values("distance_low")
    return g[g.distance_low > TRAIN_LENGTH] if beyond_only else g


def style(ax, title: str):
    ax.set_xscale("log", base=2)
    ticks = [2 ** k for k in range(2, 13)]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(2.5, 4600)
    ax.set_ylim(-2, 106)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0, pad=6)
    ax.axvspan(2.5, TRAIN_LENGTH + 0.5, color="#f3f3f3", zorder=0)
    ax.text(3, 104, "distances seen in training", color=INK_2, fontsize=8, va="center", ha="left")
    ax.set_title(title, color=INK, fontsize=11.5, loc="left", pad=10, fontweight="semibold")
    ax.set_xlabel("Query–key distance (log scale)", color=INK_2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left",
              bbox_to_anchor=(0, -0.17), ncol=2, columnspacing=1.5, handlelength=2.4)


def line(ax, data, color, label, dashed=False, end_label=None):
    ax.plot(data.centre, data.accuracy * 100, color=color, linewidth=2, linestyle="--" if dashed else "-",
            marker="o", markersize=5.5, markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)
    if end_label:
        x, y, text = end_label
        ax.annotate(text, (x, y), color=INK, fontsize=8.5, ha="left", va="center")


def main():
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=200, sharey=True)

    # BaseConv: the three seeds of the plotted width 128, learning rate 1e-2 run
    bc = pd.read_csv(REPO / "results/baseconv_filter/filter_extension_long_by_distance.csv")
    bc = bc[(bc.test_length == TEST_LENGTH) & (bc.train_length == TRAIN_LENGTH)]
    seeds = {123: "base_conv-L64-d128-lr1.0e-02", 124: "base_conv-L64-d128-lr1.0e-02-s124",
             125: "base_conv-L64-d128-lr1.0e-02-s125"}
    shades = {123: BLUE, 124: "#1757ac", 125: "#84b9f3"}  # one hue for one model, stepped per seed
    for seed, run_id in seeds.items():
        line(left, pooled(bc[(bc.run_id == run_id) & (bc.setting == "extrapolated")]), shades[seed],
             f"Own filter extended, seed {seed}")
    # inside the trained range every setting is identical, so the cut-off filter is drawn beyond it only
    line(left, pooled(bc[bc.run_id.isin(seeds.values()) & (bc.setting == "truncated")], beyond_only=True),
         GRAY, "Zoology's filter, cut off at 64 (all seeds)")
    style(left, "BaseConv: its own filter extends")
    left.set_ylabel("Recall accuracy", color=INK_2, fontsize=9.5)

    # Hyena: the best width 128 run and its two retrained variants, 3 seeds each
    hy = pd.read_csv(REPO / "results/hyena_filter/hyena_extension_by_distance.csv")
    hy = hy[(hy.test_length == TEST_LENGTH) & hy.run_id.str.contains("d128-lr2.2e-03")]
    original = hy.run_id.str.match(r"hyena-L64-")
    frozen = hy.run_id.str.startswith("hyena-frozenpos-")
    nodecay = hy.run_id.str.startswith("hyena-nodecay-")
    assert hy[original].run_id.nunique() == hy[frozen].run_id.nunique() == hy[nodecay].run_id.nunique() == 3
    line(right, pooled(hy[original & (hy.setting == "extrapolated")]), BLUE, "Original Hyena, filter extended")
    line(right, pooled(hy[frozen & (hy.setting == "extrapolated")]), AQUA,
         "Position inputs frozen, filter extended", dashed=True)
    line(right, pooled(hy[nodecay & (hy.setting == "extrapolated")]), ORANGE, "Decay window removed, filter extended")
    line(right, pooled(hy[(original | frozen | nodecay) & (hy.setting == "truncated")], beyond_only=True),
         GRAY, "Zoology's filter, cut off at 64 (all runs)")
    style(right, "Hyena: extends only without its decay window")

    fig.text(0.01, 0.01, "All models trained at length 64 on MQAR and tested at length 4096 without retraining. "
             "Hyena lines pool 3 seeds each.", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=3)
    out = REPO / "figures/filter_extension.png"
    fig.savefig(out, facecolor="white")
    print(out.relative_to(REPO))


if __name__ == "__main__":
    main()
