import numpy as np
import torch

from lib.environments.ecosystem_env import decisions


def _frame_setup(env):
    """Section 312: the frame-average tables of the env's policies, or None.

    The flag rides on the networks (``frame_average``, from the checkpoint or
    the trainer); every decision maker must agree. Returns the frame count,
    the inverse feature permutations [n, D, F], the world move gather [n, 4],
    and the slot quadruples for the pooled statistics."""
    from lib.gpu import orientation
    n = orientation.policy_frames(env.policies, [f for f in env.dm_ids if env.policies.get(f) is not None])
    if n <= 1:
        return None
    frames = list(orientation.FRAME_SETS[n])
    quads = orientation.direction_slots(env)
    tables = orientation.tables_from_quads(quads, int(env.max_in_dim))[frames]
    return dict(n=n, fold=torch.as_tensor(orientation.fold_tables(tables), dtype=torch.long),
                moves=torch.as_tensor([orientation.inverse(g) for g in frames], dtype=torch.long),
                quads=quads)


def rebuild_batched_weights(env):
    env._batched_ready = False
    env._Ws = None
    env._bs = None
    env._frames = None
    if env.N_dm == 0:
        return
    # Batching requires every DM to have an actual network: a missing or
    # explicitly None entry means the env is driven by manual actions.
    if not all(env.policies.get(fid) is not None for fid in env.dm_ids):
        return

    first = env.policies[env.dm_ids[0]]
    activation = getattr(first, "activation", "sig")
    if any(getattr(env.policies[fid], "activation", "sig") != activation for fid in env.dm_ids):
        return
    layers0 = [module for module in first.net if isinstance(module, torch.nn.Linear)]
    n_layers = len(layers0)
    if n_layers < 2:
        return

    ref_shapes = [(lin.in_features, lin.out_features) for lin in layers0]
    out_dim = ref_shapes[-1][1]
    max_in_dim = int(env.max_in_dim)

    for i, fid in enumerate(env.dm_ids):
        layers = [
            module for module in env.policies[fid].net
            if isinstance(module, torch.nn.Linear)
        ]
        if len(layers) != n_layers:
            return
        if layers[0].in_features != int(env.per_dm_in_dim[i]):
            return
        if layers[0].out_features != ref_shapes[0][1]:
            return
        for k in range(1, n_layers):
            if (
                layers[k].in_features != ref_shapes[k][0]
                or layers[k].out_features != ref_shapes[k][1]
            ):
                return

    weights = []
    biases = []
    for k, (in_k, out_k) in enumerate(ref_shapes):
        if k == 0:
            weight = torch.zeros(env.N_dm, max_in_dim, out_k)
        else:
            weight = torch.empty(env.N_dm, in_k, out_k)
        bias = torch.empty(env.N_dm, out_k)
        weights.append(weight)
        biases.append(bias)

    for i, fid in enumerate(env.dm_ids):
        layers = [
            module for module in env.policies[fid].net
            if isinstance(module, torch.nn.Linear)
        ]
        in_dim_i = int(env.per_dm_in_dim[i])
        weights[0][i, :in_dim_i, :] = layers[0].weight.detach().t()
        biases[0][i] = layers[0].bias.detach()
        for k in range(1, n_layers):
            weights[k][i] = layers[k].weight.detach().t()
            biases[k][i] = layers[k].bias.detach()

    env._Ws = weights
    env._bs = biases
    if n_layers == 3:
        env._W1, env._b1 = weights[0], biases[0]
        env._W2, env._b2 = weights[1], biases[1]
        env._W3, env._b3 = weights[2], biases[2]
    env._in_dim = max_in_dim
    env._out_dim = out_dim
    env._batched_ready = True
    env._activation = activation
    frames = _frame_setup(env)
    if frames is not None:
        # The folded first layer [N_dm, F, n * H]: row f' of frame g is the
        # original row fold[g, d, f'] (``lib.gpu.policy.fold_first_layer``).
        W1 = weights[0]
        N, F, H = W1.shape
        parts = [torch.gather(W1, 1, frames["fold"][g][:, :, None].expand(N, F, H))
                 for g in range(frames["n"])]
        frames["W1"] = torch.stack(parts, dim=2).reshape(N, F, frames["n"] * H)
        frames["b1"] = biases[0].repeat(1, frames["n"])
        env._frames = frames


def batched_policy_forward(env, obs_batch, return_logits=False):
    weights = env._Ws
    biases = env._bs
    h = obs_batch
    for k in range(len(weights) - 1):
        h = torch.bmm(h, weights[k]) + biases[k].unsqueeze(1)
        activation = getattr(env, "_activation", "sig")
        if activation == "relu":
            h = torch.relu(h)
        elif activation == "tanh":
            h = torch.tanh(h)
        else:
            h = torch.sigmoid(h)
    logits = torch.bmm(h, weights[-1]) + biases[-1].unsqueeze(1)
    if return_logits:
        return logits
    return torch.softmax(logits, dim=-1)


def _activate(env, h):
    activation = getattr(env, "_activation", "sig")
    if activation == "relu":
        return torch.relu(h)
    if activation == "tanh":
        return torch.tanh(h)
    return torch.sigmoid(h)


def frame_logits(env, obs_batch):
    """Section 312: the logits of every frame, [N_dm, n, cells, A], moves back
    in the world frame. ``obs_batch`` [N_dm, cells, F] is normalised with the
    pooled statistics, so the permutation folds into the first layer."""
    fr = env._frames
    n = fr["n"]
    N, cells, _F = obs_batch.shape
    weights, biases = env._Ws, env._bs
    H = weights[0].shape[-1]
    h = torch.bmm(obs_batch, fr["W1"]) + fr["b1"].unsqueeze(1)
    if len(weights) > 1:
        h = _activate(env, h)
    h = h.reshape(N, cells, n, H).transpose(1, 2).reshape(N, n * cells, H)
    for k in range(1, len(weights)):
        h = torch.bmm(h, weights[k]) + biases[k].unsqueeze(1)
        if k < len(weights) - 1:
            h = _activate(env, h)
    logits = h.reshape(N, n, cells, h.shape[-1])
    moves = torch.gather(logits[..., :4], 3, fr["moves"][None, :, None, :].expand(N, n, cells, 4))
    return torch.cat((moves, logits[..., 4:]), dim=3)


class PolicyController:
    def __init__(self, env):
        self.env = env

    def forward(self, observation):
        env = self.env
        obs_np = observation.features
        obs_t = torch.from_numpy(obs_np)
        num_actions = observation.action_mask.shape[1]

        if getattr(env, "_frames", None) is not None:
            # Section 312: the mean of the frames' masked softmax.
            if not (env._batched_ready and obs_np.shape[-1] == env._in_dim):
                raise RuntimeError("frame averaging needs the batched policy path")
            with torch.no_grad():
                frames = frame_logits(env, obs_t).detach().cpu().numpy()
            probs = np.mean([decisions.masked_softmax(env, frames[:, g], observation.action_mask)
                             for g in range(frames.shape[1])], axis=0).astype(env.dtype, copy=False)
            return decisions.actions_from_probabilities(
                env, probs, observation.subthreshold_mask)
        if env._batched_ready and obs_np.shape[-1] == env._in_dim:
            with torch.no_grad():
                logits_t = batched_policy_forward(
                    env, obs_t, return_logits=True)
            logits = logits_t.detach().cpu().numpy()
        else:
            from lib.gpu.orientation import policy_frames
            if policy_frames(env.policies, [f for f in env.dm_ids if env.policies.get(f) is not None]) > 1:
                # Section 312: an averaged policy run unaveraged is another policy.
                raise RuntimeError("frame-averaged policies need the batched policy path "
                                   "(env.rebuild_batched_weights)")
            logits = np.empty(
                (env.N_dm, env.H * env.W, num_actions), dtype=env.dtype)
            for i, fid in enumerate(env.dm_ids):
                if env.policies.get(fid) is not None:
                    in_dim_i = int(env.per_dm_in_dim[i])
                    logits_i = env.policies[fid].get_action_logits_torch(
                        obs_t[i, :, :in_dim_i]).detach().cpu().numpy()
                else:
                    logits_i = np.zeros(
                        (env.H * env.W, num_actions), dtype=env.dtype)
                logits[i] = logits_i

        probs = decisions.masked_softmax(env, logits, observation.action_mask)
        return decisions.actions_from_probabilities(
            env, probs, observation.subthreshold_mask)
