"""Swap the training world's window in place (section 354).

The trainer's rollout runs as CUDA graphs that captured the model's
tensors by storage, so a new window cannot replace the model: its
static tensors are copied INTO the live ones. Everything that is not a
tensor (shapes, flags, index tuples, Python constants a graph or the
eager code may have baked in) must be equal between the two models; a
difference is an error, never silently kept from the old window.
"""
import numpy as np
import torch

_MISSING = object()


class WindowSwapError(ValueError):
    pass


def adopt(live, fresh, label="model"):
    """Copy every tensor (and ndarray) of ``fresh`` into ``live`` in place;
    refuse any other difference. Returns the number of tensors changed."""
    live_vars, fresh_vars = vars(live), vars(fresh)
    if live_vars.keys() != fresh_vars.keys():
        extra = sorted(set(live_vars) ^ set(fresh_vars))
        raise WindowSwapError(f"{label}: attributes differ between windows: {extra}")
    changed = 0
    for name, new in fresh_vars.items():
        changed += _adopt_value(live_vars[name], new, f"{label}.{name}")
    return changed


def _adopt_value(old, new, label):
    if isinstance(new, torch.Tensor):
        if not isinstance(old, torch.Tensor) or old.shape != new.shape or old.dtype != new.dtype \
                or old.device != new.device:
            raise WindowSwapError(f"{label}: tensor layout differs between windows")
        if torch.equal(old, new):
            return 0
        with torch.no_grad():
            old.copy_(new)
        return 1
    if isinstance(new, np.ndarray):
        if not isinstance(old, np.ndarray) or old.shape != new.shape or old.dtype != new.dtype:
            raise WindowSwapError(f"{label}: array layout differs between windows")
        if np.array_equal(old, new, equal_nan=new.dtype.kind == "f"):
            return 0
        if not old.flags.writeable:
            raise WindowSwapError(f"{label}: a read-only array differs between windows")
        np.copyto(old, new)
        return 1
    if isinstance(new, dict):
        if not isinstance(old, dict) or old.keys() != new.keys():
            raise WindowSwapError(f"{label}: dict keys differ between windows")
        return sum(_adopt_value(old[k], new[k], f"{label}[{k!r}]") for k in new)
    if isinstance(new, (list, tuple)):
        if type(old) is not type(new) or len(old) != len(new):
            raise WindowSwapError(f"{label}: sequence differs between windows")
        return sum(_adopt_value(o, n, f"{label}[{i}]") for i, (o, n) in enumerate(zip(old, new)))
    if isinstance(new, (torch.device, torch.dtype, str, bytes, bool, int, float, complex,
                        type(None))):
        if type(old) is not type(new) or not _same_scalar(old, new):
            raise WindowSwapError(f"{label}: {old!r} != {new!r} between windows")
        return 0
    if callable(new) and not hasattr(new, "__dict__"):
        return 0
    try:
        if old == new:
            return 0
    except Exception:
        pass
    if hasattr(new, "__dict__") and type(old) is type(new):
        return adopt(old, new, label)
    raise WindowSwapError(f"{label}: {type(new).__name__} differs between windows")


def _same_scalar(a, b):
    if isinstance(a, float) and a != a and b != b:
        return True
    return a == b


__all__ = ["WindowSwapError", "adopt"]
