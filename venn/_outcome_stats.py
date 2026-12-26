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
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = float(values.std())
    if math.isfinite(result) and (result > 0 or np.all(values == values.flat[0])):
        return result
    # Squared deviations can overflow or round to zero even when the standard deviation fits.
    scale = float(np.abs(values).max())
    if scale == 0:
        return 0.
    return scale * min(1., float((values / scale).std()))
