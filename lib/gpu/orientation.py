"""Random orientation of the training worlds (section 311).

A policy that prefers a fixed compass direction learns a map memory, not
behaviour: section 310.9-310.10 found fix110's west drift, the benthivores'
deep placement and the seals' prey finding coded as absolute directions.
Here each training world gets an element g of the square's symmetry group
D4, a permutation of the move directions N0, E1, S2, W3, and the policy acts
in its own frame. The engine and the world's maps are untouched:

- input: policy slot d of every neighbour channel reads the world neighbour
  g(d) (a gather over the feature axis, built from the tensor engine's
  ``obs_indices`` at an inner cell: each channel's four neighbour slots by
  their cell offset -W, +1, +W, -1; every other feature maps to itself);
- output: policy move d executes world move g(d), i.e. world logit w takes
  policy logit g^-1(w); masking and the softmax then act in the world frame.

This is the policy living in the world seen rotated or mirrored by g^-1,
with depth, K, the recruit and krill shapes, the open-pool entry edges, the
currents and the closed edges all transformed at once. Over the eight frames a
fixed compass preference pays nothing on average; following the observations
pays in every frame. The frame is a training-world draw: probes, the viewer and
inference run at identity.

Element index: 0 identity, 1-3 rotations d -> (d + k) % 4 (k = 1, 2, 3),
4-7 reflections d -> (k - d) % 4 (k = 0, 1, 2, 3; 4 is the east-west mirror,
6 the north-south one).
"""
import numpy as np
import torch

ELEMENTS = tuple([("r", k) for k in range(4)] + [("f", k) for k in range(4)])
NAMES = ("id", "r90", "r180", "r270", "mirror_ew", "f1", "mirror_ns", "f3")
GROUPS = {
    "none": (0,),
    "flips": (0, 4, 6, 2),          # identity, E-W mirror, N-S mirror, 180 deg
    "dihedral": tuple(range(8)),
}


def direction_map(index):
    """g as a list: g[d] = the world direction policy direction d stands for."""
    kind, k = ELEMENTS[index]
    if kind == "r":
        return [(d + k) % 4 for d in range(4)]
    return [(k - d) % 4 for d in range(4)]


def inverse(index):
    g = direction_map(index)
    inv = [0] * 4
    for d, w in enumerate(g):
        inv[w] = d
    return inv


def compose(a, b):
    """Index of g_a o g_b (apply b first)."""
    ga, gb = direction_map(a), direction_map(b)
    target = [ga[gb[d]] for d in range(4)]
    for i in range(len(ELEMENTS)):
        if direction_map(i) == target:
            return i
    raise AssertionError("D4 is closed under composition")


def neighbour_slots(model):
    """Per DM: {bank channel: [slot of N, E, S, W]} of its compact layout."""
    W, C = model.W, model.C
    if model.H < 3 or W < 3:
        raise ValueError("orientations need a grid of at least 3 x 3 cells")
    inner = (model.H // 2) * W + W // 2
    offset = {-W: 0, 1: 1, W: 2, -1: 3}
    out = []
    for d in range(model.D):
        idx = model.obs_indices[d, inner].cpu().numpy()
        slots = {}
        for f in range(model.in_dims[d]):
            o = int(idx[f]) % C - inner
            if o in offset:
                slots.setdefault(int(idx[f]) // C, [None] * 4)[offset[o]] = f
        for ch, four in slots.items():
            if None in four:
                raise ValueError(f"{model.dm_ids[d]}: channel {ch} lacks a neighbour slot {four}")
        out.append(slots)
    return out


def feature_tables(model):
    """[8, D, F] long: policy-frame feature f reads world feature table[g, d, f]."""
    slots = neighbour_slots(model)
    table = np.tile(np.arange(model.F, dtype=np.int64), (len(ELEMENTS), model.D, 1))
    for g in range(len(ELEMENTS)):
        gmap = direction_map(g)
        for d, chans in enumerate(slots):
            for four in chans.values():
                for p in range(4):
                    table[g, d, four[p]] = four[gmap[p]]
    return torch.as_tensor(table, device=model.device)


def move_tables(device):
    """[8, 4] long: world move w takes policy logit table[g, w] (= g^-1(w))."""
    return torch.as_tensor([inverse(g) for g in range(len(ELEMENTS))], dtype=torch.long,
                           device=device)


def schedule(seed, epoch, worlds, group="dihedral"):
    """The training worlds' elements for one world epoch: every element of
    the group met equally often, in a shuffled order per block (so a run with
    one world per update cycles through the frames)."""
    members = GROUPS[group]
    n = len(members)
    out = []
    for w in range(worlds):
        slot = int(epoch) * worlds + w
        block, pos = divmod(slot, n)
        order = np.random.default_rng([int(seed) & 0xFFFFFFFF, 311, block]).permutation(n)
        out.append(members[int(order[pos])])
    return out





def transform_policies(policies, obs_mean, obs_var, model, index):
    """Policies that carry frame ``index`` in their weights (the runtime
    gather's equivalent for an identity runner; the orientation probe):
    first-layer column t[f] takes column f, the move rows w take row
    g^-1(w), and the obs statistics follow the columns. Returns deep copies
    ``(policies, mean, var)``; ``obs_mean``/``obs_var`` are [D, F] arrays."""
    import copy
    tables = feature_tables(model).cpu().numpy()[index]
    inv = inverse(index)
    out = {}
    mean = None if obs_mean is None else np.array(obs_mean, dtype=np.float64, copy=True)
    var = None if obs_var is None else np.array(obs_var, dtype=np.float64, copy=True)
    for d, fid in enumerate(model.dm_ids):
        q = copy.deepcopy(policies[fid])
        lin = [x for x in q.net if isinstance(x, torch.nn.Linear)]
        n = lin[0].in_features
        t = tables[d][:n]
        with torch.no_grad():
            w1 = lin[0].weight.clone()
            new = torch.empty_like(w1)
            new[:, torch.as_tensor(t, dtype=torch.long)] = w1
            lin[0].weight.copy_(new)
            wl, bl = lin[-1].weight[:4].clone(), lin[-1].bias[:4].clone()
            for w in range(4):
                lin[-1].weight[w] = wl[inv[w]]
                lin[-1].bias[w] = bl[inv[w]]
        if mean is not None:
            m0, v0 = mean[d].copy(), var[d].copy()
            mean[d, t] = m0[:n]
            var[d, t] = v0[:n]
        out[fid] = q
    for fid, p in policies.items():
        out.setdefault(fid, p)
    return out, mean, var


__all__ = ["ELEMENTS", "GROUPS", "NAMES", "compose", "direction_map", "feature_tables",
           "inverse", "move_tables", "neighbour_slots", "schedule", "transform_policies"]
