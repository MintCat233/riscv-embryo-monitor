"""Mild, track-consistent augmentation of cached RGB crops before normalization."""
from __future__ import annotations

import torch


POLICY = {
    "name": "sequence_mild",
    "version": 1,
    "geometry": "uniform D4: rotate 0/90/180/270 degrees, optionally horizontal flip",
    "brightness": [0.9, 1.1],
    "contrast": [0.9, 1.1],
    "order": "geometry, brightness, contrast about per-image RGB mean, clamp [0,1]",
    "sharing": "one draw per track per minibatch, shared across overlapping windows",
    "evaluation": "disabled",
}


def sequence_mild(images, groups, generator):
    """Return new NCHW float pixels; neither input nor cached pixels is mutated.

    groups maps each distinct image to its track. CPU RNG is part of last.pt.
    Factors are shared across frames; image means used for contrast are local.
    """
    if generator is None:
        raise ValueError("Sequence augmentation requires the checkpointed CPU generator")
    if len(groups) != len(images):
        raise ValueError("Each image must have a track group")
    names = list(dict.fromkeys(groups))
    lookup = {name: index for index, name in enumerate(names)}
    group_ids = torch.tensor([lookup[name] for name in groups], dtype=torch.long)
    geometry = torch.randint(8, (len(names),), generator=generator)[group_ids]
    factors = (0.9 + 0.2 * torch.rand(len(names), 2, generator=generator))[group_ids]
    output = torch.empty_like(images)
    for code in range(8):
        indices = (geometry == code).nonzero().flatten().to(images.device)
        if indices.numel():
            transformed = torch.rot90(images.index_select(0, indices), code % 4, (-2, -1))
            if code >= 4:
                transformed = transformed.flip(-1)
            output.index_copy_(0, indices, transformed)
    factors = factors.to(device=images.device, dtype=images.dtype)
    output = output * factors[:, 0, None, None, None]
    means = output.mean(dim=(1, 2, 3), keepdim=True)
    return ((output - means) * factors[:, 1, None, None, None] + means).clamp_(0, 1)
