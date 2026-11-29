"""
Hyena with one change to its long filter network, for hyena_ablation_configs.py.

ReluHyena is Zoology's Hyena with the filter network's sine activations replaced by ReLU, the
activation BaseConv's filter network uses. Everything else, including how every weight is
initialised, is unchanged: the sine layers hold no random weights (their frequency starts at 1),
so swapping them after construction leaves the random number stream as it was.
"""
from torch import nn

from zoology.mixers.hyena import Hyena, Sin


class ReluHyena(Hyena):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers = self.filter_fn.implicit_filter
        sines = [i for i, layer in enumerate(layers) if isinstance(layer, Sin)]
        assert sines, "expected sine activations in Hyena's filter network"
        for i in sines:
            layers[i] = nn.ReLU()
