"""Per-FG biomass-loss breakdown shared by train.py, inference.py and the viz.

The environment accumulates the biomass each cause removed over a rollout:
``loss_starvation`` (catabolism below the maintenance level),
``loss_predation`` (eaten by a decision maker), ``loss_impact`` (impact
mortality) and ``loss_natural`` (the residual natural mortality M1,
``natural_mortality``). M1 was missing from the breakdown until section
132, so a group whose dominant loss was M1 showed up as "100 % predation"
in the live plot.
"""

import numpy as np

LOSS_CAUSES = (
    ("starvation", "loss_starvation"),
    ("predation", "loss_predation"),
    ("impact", "loss_impact"),
    ("natural", "loss_natural"),
    # Section 245: an open pool's export to the outside (the import is the
    # separate ``gain_exchange`` book; ``exchange_import``).
    ("exchange", "loss_exchange"),
)


# Section 370: the books of the rest of a group's budget, so that per tick
# and group  dB = growth + import + layer_in - sum(LOSS_CAUSES)
# - layer_out  closes (``closure``). Each entry is (name, env attribute);
# the GPU runner keeps them as rows of ``flow_book`` in this order.
#   growth           new tonnes laid down in the box (every growth path)
#   growth_juvenile  of which into J (staged groups)
#   recruit          of which ``gain_exchange``: imported recruits into J
#   adult_import     of which ``gain_exchange``: section 305's adult import
#   emigration       of which ``loss_exchange``: a staged group's emigration
#   juvenile_import  of which ``gain_exchange``: section 409's juvenile leg
#   juvenile_export  of which ``loss_exchange``: the same leg's export
#   swept            of which ``loss_starvation``: the extinction sweep
#   layer_in/out     algae moved between the two phytoplankton layers
# An NDM's loss above K (logistic above K, the clip at K) is booked as
# ``loss_natural``: measured on frozen fix130 (60 x 60, 3 years, fished and
# unfished) it was 0.2 t/yr, in the subsurface phytoplankton only, ~1e-7 of
# that group's losses (section 370).
FLOW_BOOKS = (
    ("growth", "gain_growth"),
    ("growth_juvenile", "gain_growth_juvenile"),
    ("recruit", "gain_recruit"),
    ("adult_import", "gain_adult_import"),
    ("emigration", "loss_emigration"),
    ("swept", "loss_swept"),
    ("layer_in", "gain_layer"),
    ("layer_out", "loss_layer"),
    ("juvenile_import", "gain_juvenile_exchange"),
    ("juvenile_export", "loss_juvenile_exchange"),
)


def reset_flow_books(env):
    """Zero every FLOW_BOOKS book (as the env starts them)."""
    for _name, attr in FLOW_BOOKS:
        setattr(env, attr, {fid: 0.0 for fid in env.fgs})


def book(env, attr, fid, amount):
    """Add ``amount`` tonnes to ``env.<attr>[fid]``; a hand-built env
    without the book is left alone."""
    books = getattr(env, attr, None)
    if books is not None:
        books[fid] = float(books.get(fid, 0.0)) + float(amount)


def split_change(before, after):
    """(gain, loss) tonnes of a per-cell change, each >= 0, in float64."""
    delta = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    return float(np.maximum(delta, 0.0).sum()), float(np.maximum(-delta, 0.0).sum())


def split_term(term, low, high):
    """(gain, loss) tonnes of a per-cell change ``term`` clipped to
    [low, high] (e.g. -B and K - B), in float64. The direct form of
    ``split_change``: no difference of two nearly equal float32 fields,
    so both engines book the same tonnes to ~1e-6 of the flow."""
    change = np.clip(np.asarray(term, dtype=np.float64),
                     np.asarray(low, dtype=np.float64),
                     np.asarray(high, dtype=np.float64))
    return float(np.maximum(change, 0.0).sum()), float(np.maximum(-change, 0.0).sum())


def closure(env, fid):
    """(inflow, outflow) tonnes of ``fid`` over the books' span:
    growth + every import + layer_in, and every loss cause + layer_out. inflow - outflow is the group's change in B."""
    get = lambda attr: float((getattr(env, attr, None) or {}).get(fid, 0.0))
    inflow = get("gain_growth") + get("gain_exchange") + get("gain_layer")
    outflow = (sum(get(attr) for _name, attr in LOSS_CAUSES)
               + get("loss_layer"))
    return inflow, outflow


def exchange_import(env, fid):
    """Tonnes an open pool imported from the outside (section 245)."""
    return float((getattr(env, "gain_exchange", None) or {}).get(fid, 0.0))


def loss_shares(env, fid):
    """{'starvation', 'predation', 'impact', 'natural', 'exchange', 'total'}
    for ``fid``.

    The shares sum to 1.0 when anything was lost, otherwise all are
    0.0; ``total`` is the biomass removed (tonnes).
    """
    amounts = {name: float((getattr(env, attr, None) or {}).get(fid, 0.0))
               for name, attr in LOSS_CAUSES}
    total = sum(amounts.values())
    out = {name: (value / total if total > 0.0 else 0.0)
           for name, value in amounts.items()}
    out["total"] = total
    return out
