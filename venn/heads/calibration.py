"""Temperature scaling for post-hoc probability calibration."""

import torch
from torch.nn import functional as F


def fit_temperature(logits, targets):
    """Fit a softmax temperature to ``logits`` and integer ``targets`` by minimizing cross-entropy with L-BFGS.

    Returns the temperature as a float clamped to ``[e^-5, e^5]``.
    """
    values = torch.as_tensor(logits, dtype=torch.float64)
    labels = torch.as_tensor(targets)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("logits must be a nonempty 2-D array")
    if labels.ndim != 1 or labels.shape[0] != values.shape[0] or labels.dtype.is_floating_point or labels.dtype == torch.bool:
        raise ValueError("targets must be a 1-D integer array matching logits rows")
    labels = labels.to(torch.long)
    if bool((labels < 0).any() or (labels >= values.shape[1]).any()):
        raise ValueError("targets must be valid class indices")
    if bool(torch.isnan(values).any() or torch.isposinf(values).any()):
        raise ValueError("logits must be finite or -inf masks")
    target_logits = values[torch.arange(values.shape[0], device=values.device), labels]
    if not bool(torch.isfinite(target_logits).all()):
        raise ValueError("target logits must be finite")
    # Remove row offsets before temperature scaling and its gradient, not just inside cross_entropy.
    values = values - values.amax(dim=1, keepdim=True)
    finite = torch.isfinite(values)
    safe_values = torch.where(finite, values, torch.zeros_like(values))
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        t = log_t.clamp(-5, 5).exp()
        # Divide only finite entries so autograd never evaluates 0 * (-inf) = NaN in the unselected branch.
        scaled = torch.where(finite, safe_values / t, values)
        loss = F.cross_entropy(scaled, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().clamp(-5, 5).exp())


def scaled_softmax(logits, temperature):
    """Softmax over the last axis without overflowing a common offset during scaling."""
    if not logits.is_floating_point():
        logits = logits.float()
    if temperature == 1:
        return F.softmax(logits, dim=-1)
    dtype = logits.dtype
    if temperature < torch.finfo(dtype).tiny or temperature > torch.finfo(dtype).max:
        logits = logits.double()
    # Halving is exact for normal values and keeps opposite extremes' difference in range.
    if temperature > 1:
        logits = logits * .5
        temperature = temperature * .5
    centered = logits - logits.amax(dim=-1, keepdim=True)
    return F.softmax(centered / temperature, dim=-1).to(dtype)


def probabilities(logits, temperature):
    """Return softmax probabilities of ``logits / temperature`` as a NumPy array."""
    return scaled_softmax(torch.as_tensor(logits), temperature).numpy()

