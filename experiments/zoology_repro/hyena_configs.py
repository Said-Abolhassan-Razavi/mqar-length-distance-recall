"""
Hyena runs at length 64, for the filter extension test (see hyena_extension.py).

The model is Figure 2's Hyena: two Hyena layers, no MLP, no position table, and Zoology's default
Hyena settings (filter network width 64, three sine layers, decay window, position inputs of size
3). The data, widths and learning rates are the same as the BaseConv runs at length 64 in
configs.py, so the two can be compared directly.

Stage 1 trains widths 64 and 128 at both learning rates. Stage 2 repeats the best stage 1 run
(chosen by its final validation accuracy at length 64, ties to the smaller width) with seeds 124
and 125, which change both the starting weights and the training data.

Run from the repository root. Finished runs are skipped, so it is safe to restart:
    python -m zoology.launch zoology/experiments/zoology_repro/hyena_configs.py
Run the same command again after stage 1 finishes to train stage 2.
"""
import json

from zoology.config import ModelConfig, TrainConfig, LoggerConfig
from zoology.experiments.zoology_repro.configs import (
    LEARNING_RATES, RUNS_DIR, VOCAB_SIZE, WIDTHS, build_configs, is_finished,
)
from zoology.experiments.zoology_repro.seeds import with_seed


TRAIN_LENGTH = 64
NEW_SEEDS = [124, 125]


def hyena_model(d_model: int, input_seq_len: int) -> ModelConfig:
    return ModelConfig(
        block_type="TransformerBlock",
        d_model=d_model,
        n_layers=2,
        sequence_mixer=dict(name="zoology.mixers.hyena.Hyena", kwargs={"l_max": input_seq_len}),
        state_mixer=dict(name="torch.nn.Identity", kwargs={}),
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        name="hyena",
    )


def stage1_configs() -> list:
    # the same data and training settings as the length 64 runs in configs.py
    template = next(c for c in build_configs() if c.data.train_configs[0].input_seq_len == TRAIN_LENGTH)
    return [
        template.model_copy(update={
            "model": hyena_model(d_model, TRAIN_LENGTH),
            "learning_rate": lr,
            "run_id": f"hyena-L{TRAIN_LENGTH}-d{d_model}-lr{lr:.1e}",
            "logger": LoggerConfig(local_dir=str(RUNS_DIR)),
        })
        for d_model in WIDTHS for lr in LEARNING_RATES
    ]


def best_stage1_config():
    """The best finished stage 1 run, or None until all of stage 1 has finished."""
    runs = stage1_configs()
    if not all(is_finished(c) for c in runs):
        return None
    def score(c):
        with open(RUNS_DIR / c.run_id / "summary.json") as f:
            return (json.load(f)["final_valid_accuracy"], -c.model.d_model)
    return max(runs, key=score)


def build_hyena_configs() -> list:
    best = best_stage1_config()
    return stage1_configs() + ([with_seed(best, seed) for seed in NEW_SEEDS] if best else [])


configs = [c for c in build_hyena_configs() if not is_finished(c)]
