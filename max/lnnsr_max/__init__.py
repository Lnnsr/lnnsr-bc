# SPDX-License-Identifier: MIT
"""LNNSR-max: lossless recompression of BC1 and BC7 textures with a sequential context-mixing model.

    from lnnsr_max import Model, read_dds, encode, decode
    model = Model.train("bc7", [read_dds(p) for p in sorted(train_paths)])
    data = encode(read_dds("wall.dds"), model)        # bytes
    tex = decode(data, model)                          # Texture, bit-exact
"""
__version__ = "1.0.0"

from .bc import Texture, read_dds, write_dds  # noqa: E402,F401
from .codec import Error, Model, decode, encode, estimate  # noqa: E402,F401
