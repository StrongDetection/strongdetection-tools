"""Everything specific to the TEGLIE lens finders (Grespan et al. 2024): the input
contract of the models and how they were trained. General KiDS code lives outside.

    from strongdetection_tools import teglie
    x = teglie.normalize(tensor, nan=0)
"""
from .augmentation import (
    TRANSFORMS,
    VARIANTS,
    add_gaussian_noise,
    apply_transform,
    expand_variants,
    random_shift_flip,
)
from .channels import TEGLIE_CHANNELS, to_teglie_order, validate_channels
from .normalization import normalize

__all__ = [
    "TEGLIE_CHANNELS",
    "TRANSFORMS",
    "VARIANTS",
    "add_gaussian_noise",
    "apply_transform",
    "expand_variants",
    "normalize",
    "random_shift_flip",
    "to_teglie_order",
    "validate_channels",
]
