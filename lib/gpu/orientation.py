"""The square's symmetry group D4 on the policies' frame (sections 311, 312).

Each element g of D4 is a permutation of the move directions N0, E1, S2, W3.
A policy in frame g reads its world rotated or mirrored by g^-1:

- input: policy slot d of every neighbour channel reads the world neighbour
  g(d) (a gather over the feature axis); every other feature maps to itself;
- output: policy move d executes world move g(d), i.e. world logit w takes
  policy logit g^-1(w); masking and the softmax then act in the world frame.

Section 312: frame averaging (``train_gpu.py --frame-average none|8|4``). Each
tick a decision maker's action distribution is the mean of its policy's
masked softmax in the eight (or the four rotation) frames. The result is
exactly D4- (C4-) equivariant whatever the weights, so a fixed compass
preference cannot exist, while a response to what the policy observes keeps
its direction in every frame. The flag is part of the policy: it travels in
the checkpoint (``frame_average``) and every engine that runs the policy
averages. Exactness needs symmetric observation statistics (each neighbour
channel's four slots share one mean and variance, ``pool_stats``); the first
layer is linear, so the permutation folds into its weights (``fold_tables``):
the observations are read once, only the small hidden layers run per frame.

Section 311's random orientation of the training worlds (``--orientations``)
is gone: it took away the payoff of a compass preference but not the
preference (fix111). The D4 utilities stay for the averaging, the
orientation probe (tools/probes/orientation_probe.py) and the tests.

Element index: 0 identity, 1-3 rotations d -> (d + k) % 4 (k = 1, 2, 3),
4-7 reflections d -> (k - d) % 4 (k = 0, 1, 2, 3; 4 is the east-west mirror,
6 the north-south one).
"""
import numpy as np
import torch

ELEMENTS = tuple([("r", k) for k in range(4)] + [("f", k) for k in range(4)])
NAMES = ("id", "r90", "r180", "r270", "mirror_ew", "f1", "mirror_ns", "f3")
# Section 312: the frames a policy is averaged over, by the flag's value.
FRAME_SETS = {1: (0,), 4: (0, 1, 2, 3), 8: tuple(range(8))}
FRAME_CHOICES = ("none", "8", "4")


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
        raise ValueError("the D4 frames need a grid of at least 3 x 3 cells")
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


def frame_count(value):
    """The number of frames of a ``--frame-average`` value or a checkpoint's
    ``frame_average`` key: "none"/None/1 -> 1, "8"/8 -> 8, "4"/4 -> 4."""
    if value is None or value == "none":
        return 1
    n = int(value)
    if n not in FRAME_SETS:
        raise ValueError(f"frame_average must be one of none, 8, 4 (got {value!r})")
    return n


def policy_frames(policies, ids=None):
    """The common ``frame_average`` of a set of policy networks (1 when none
    carries one); raises when the decision makers disagree."""
    ids = list(policies) if ids is None else list(ids)
    values = {frame_count(getattr(policies[f], "frame_average", 1))
              for f in ids if policies.get(f) is not None}
    if len(values) > 1:
        raise ValueError(f"the policies disagree on frame_average: {sorted(values)}")
    return values.pop() if values else 1


def direction_slots(env):
    """Per DM: the [N, E, S, W] slot quadruples of its compact layout, read
    off the reference environment's layout contract (``state.py``):
    [own block] [4 neighbour blocks] [light] [set-point room] [bed depth:
    own, N, E, S, W] [water temperature]. The tensor engine's ``neighbour_slots`` finds the same
    slots by cell offset (tests/test_frame_average.py)."""
    out = []
    n_imp = int(getattr(env, "n_obs_imp", 0))
    daylight = bool(getattr(env, "_has_daylight", False))
    set_point = getattr(env, "dm_set_point_obs", np.zeros(env.N_dm, dtype=bool))
    depth = getattr(env, "dm_depth_obs", np.zeros(env.N_dm, dtype=bool))
    temp = getattr(env, "dm_temp_obs", np.zeros(env.N_dm, dtype=bool))
    for d in range(env.N_dm):
        k = int(env.obs_others_idx[d].shape[0]) + int(env.obs_juvenile_idx[d].shape[0])
        centre, nbr = 2 + k + n_imp, 1 + k + n_imp
        quads = [[centre + direction * nbr + c for direction in range(4)] for c in range(nbr)]
        tail = centre + 4 * nbr + (1 if daylight else 0) + (1 if set_point[d] else 0)
        if depth[d]:
            quads.append([tail + 1, tail + 2, tail + 3, tail + 4])
            tail += 5
        if temp[d]:
            # Section 403: one grid-uniform slot, read alike in every frame.
            tail += 1
        if tail != int(env.per_dm_in_dim[d]):
            raise AssertionError(f"{env.dm_ids[d]}: slot layout {tail} != in_dim {int(env.per_dm_in_dim[d])}")
        out.append(quads)
    return out


def tables_from_quads(quads, width):
    """[8, D, width] int64: policy-frame feature f reads world feature table[g, d, f]."""
    table = np.tile(np.arange(width, dtype=np.int64), (len(ELEMENTS), len(quads), 1))
    for g in range(len(ELEMENTS)):
        gmap = direction_map(g)
        for d, dm_quads in enumerate(quads):
            for four in dm_quads:
                for p in range(4):
                    table[g, d, four[p]] = four[gmap[p]]
    return table


def fold_tables(tables):
    """The inverse permutations of ``tables`` [n, D, F]: folded first-layer
    row f' of frame g is the original row fold[g, d, f'] (W1 P_g)."""
    return np.argsort(tables, axis=-1)


def pool_matrix(quads, width):
    """[D, width, width] float64: ``x @ P[d]`` replaces each slot of a
    quadruple by the quadruple's mean and leaves every other feature alone."""
    P = np.tile(np.eye(width), (len(quads), 1, 1))
    for d, dm_quads in enumerate(quads):
        for four in dm_quads:
            P[d][np.ix_(four, four)] = 0.25
    return P


def pool_stats(mean, var, quads):
    """Symmetric observation statistics (numpy [D, F]): each quadruple gets
    the pooled mean m = mean(m_i) and variance mean(v_i + m_i^2) - m^2 of its
    four slots. Exactly the statistics of the four slots' samples taken
    together; the frame-averaged policy is exact only with them."""
    mean = np.array(mean, dtype=np.float64, copy=True)
    var = np.array(var, dtype=np.float64, copy=True)
    for d, dm_quads in enumerate(quads):
        for four in dm_quads:
            if max(four) >= mean.shape[1]:
                continue
            m = mean[d, four].mean()
            v = (var[d, four] + mean[d, four] ** 2).mean() - m * m
            mean[d, four] = m
            var[d, four] = max(v, 0.0)
    return mean, var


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


__all__ = ["ELEMENTS", "FRAME_CHOICES", "FRAME_SETS", "NAMES", "compose", "direction_map",
           "direction_slots", "feature_tables", "fold_tables", "frame_count", "inverse",
           "move_tables", "neighbour_slots", "policy_frames", "pool_matrix", "pool_stats",
           "tables_from_quads", "transform_policies"]
