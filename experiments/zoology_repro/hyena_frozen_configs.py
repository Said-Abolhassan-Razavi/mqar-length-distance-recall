"""
The best Hyena run of hyena_configs.py again, with its filter's position inputs frozen.

hyena_extension.py found that Hyena's own filter cannot be continued past its training range,
and that the trained position inputs had moved far from their formula. Zoology's Hyena asks for
these inputs to train at a learning rate of 1e-5, but Zoology's trainer ignores per-parameter
learning rates, so they trained at the full rate. This file tests whether that movement is the
cause: setting lr_pos_emb=0.0 makes Zoology store the inputs as a fixed buffer, so they keep their
formula exactly. Nothing else changes: same data, width, learning rate, seeds and training settings.

Run from the repository root, after hyena_configs.py has finished both stages:
    python -m zoology.launch zoology/experiments/zoology_repro/hyena_frozen_configs.py
Then evaluate with hyena_extension.py, which picks up these runs too.
"""
from zoology.experiments.zoology_repro.configs import is_finished
from zoology.experiments.zoology_repro.hyena_configs import NEW_SEEDS, best_stage1_config
from zoology.experiments.zoology_repro.seeds import with_seed


def frozen_configs() -> list:
    best = best_stage1_config()
    assert best is not None, "hyena_configs.py stage 1 has not finished"
    mixer = best.model.sequence_mixer.model_copy(update={
        "kwargs": {**best.model.sequence_mixer.kwargs, "lr_pos_emb": 0.0},
    })
    frozen = best.model_copy(update={
        "model": best.model.model_copy(update={"sequence_mixer": mixer}),
        "run_id": best.run_id.replace("hyena-", "hyena-frozenpos-", 1),
    })
    return [frozen] + [with_seed(frozen, seed) for seed in NEW_SEEDS]


configs = [c for c in frozen_configs() if not is_finished(c)]
