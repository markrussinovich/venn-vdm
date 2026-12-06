"""Center a question and its options on the option centroid."""

import torch
from torch.nn import functional as F


def prewarm(question, options, mask):
    """Subtract the masked option centroid from ``question`` and ``options`` and unit-normalize both.

    Returns ``(question, options, centroid)``; masked-out options are zeroed.
    """
    if question.ndim != 2 or options.ndim != 3 or question.shape[-1] != options.shape[-1] or options.shape[1] == 0:
        raise ValueError("question must be (batch, d) and options (batch, k, d) with k >= 1")
    if not (torch.isfinite(question).all() and torch.isfinite(options).all()):
        raise ValueError("question and options must be finite")
    weights = mask.to(options.dtype).unsqueeze(-1)
    count = weights.sum(1).clamp_min(1)
    centroid = (options * weights).sum(1) / count
    centered = F.normalize(options - centroid[:, None], dim=-1)
    centered = centered.masked_fill(~mask[:, :, None], 0)
    q = F.normalize(question - centroid, dim=-1)
    return q, centered, centroid
