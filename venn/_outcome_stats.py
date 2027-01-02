"""Range-safe reductions for nonempty, finite float64 outcome arrays."""

import math

import numpy as np


def mean(values):
    # Keep small contributions between cancelling rewards. fsum can still overflow
    # on a same-sign prefix, so retry with enough binary headroom for every term.
    count = len(values)
    try:
        return math.fsum(values) / count
    except OverflowError:
        shift = (count - 1).bit_length()
        return math.fsum(np.ldexp(values, -shift)) / math.ldexp(count, -shift)


def spread(values):
    if values.size == 1:
        return 0.
    # Center by an observed value first: a computed large-offset mean can round
    # to an endpoint and erase a representable difference between nearby values.
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = values - values.min()
    if np.isfinite(shifted).all():
        scale = float(shifted.max())
        return 0. if scale == 0 else scale * float((shifted / scale).std())
    # Opposite-sign extremes can overflow the subtraction above, so scale their
    # magnitudes before centering.
    scale = float(np.abs(values).max())
    return 0. if scale == 0 else scale * min(1., float((values / scale).std()))
