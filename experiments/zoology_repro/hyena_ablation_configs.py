"""
Two candidate causes of Hyena's filter not extending (see hyena_extension.py), each tested by
changing one thing in the best Hyena run of hyena_configs.py:
  - relu:    the filter network's sine activations replaced by ReLU (hyena_variants.ReluHyena),
             the activation of BaseConv's filter network, whose filter does extend
  - nodecay: the filter's exponential decay window turned off (Filter's modulate=False)
Everything else matches the best run: data, width, learning rate and training settings.

SEEDS lists the seeds per variant: each started with seed 123 only, as a screen, and a variant
whose filter extended was repeated with 124 and 125. Run from the repository root, after
hyena_configs.py has finished:
    python -m zoology.launch zoology/experiments/zoology_repro/hyena_ablation_configs.py
Then evaluate with hyena_extension.py, which picks up these runs too.
"""
from zoology.experiments.zoology_repro.configs import is_finished
from zoology.experiments.zoology_repro.hyena_configs import best_stage1_config
from zoology.experiments.zoology_repro.seeds import with_seed


SEEDS = {"relu": [123], "nodecay": [123, 124, 125]}
VARIANTS = {
    "relu": {"name": "zoology.experiments.zoology_repro.hyena_variants.ReluHyena", "kwargs": {}},
    "nodecay": {"kwargs": {"modulate": False}},
}


def ablation_configs() -> list:
    best = best_stage1_config()
    assert best is not None, "hyena_configs.py stage 1 has not finished"
    assert best.seed == 123, "the screen expects the best run to use seed 123"
    configs = []
    for variant, change in VARIANTS.items():
        old = best.model.sequence_mixer
        mixer = old.model_copy(update={
            "name": change.get("name", old.name),
            "kwargs": {**old.kwargs, **change["kwargs"]},
        })
        config = best.model_copy(update={
            "model": best.model.model_copy(update={"sequence_mixer": mixer}),
            "run_id": best.run_id.replace("hyena-", f"hyena-{variant}-", 1),
        })
        configs += [config if seed == 123 else with_seed(config, seed) for seed in SEEDS[variant]]
    return configs


configs = [c for c in ablation_configs() if not is_finished(c)]
