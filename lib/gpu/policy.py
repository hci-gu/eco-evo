"""Packed policy inference with the existing per-species checkpoint layout."""

import torch
import torch.nn.functional as F

from lib.runners.policy import PolicyNetwork


class PolicyBank:
    def __init__(self, model, hidden_dim=30, hidden_layers=2, activation="sig",
                 uniform_bias_init=False, seed=0):
        if hidden_dim < 1 or hidden_layers < 1:
            raise ValueError("Policy dimensions must be positive")
        self.model = model
        self.activation = "sig" if activation == "sigmoid" else activation
        if self.activation not in ("sig", "relu", "tanh"):
            raise ValueError("Activation must be sig, relu, or tanh")
        # Initialize on CPU using the same Torch initialization as the reference,
        # then upload once. Forking avoids changing the caller's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.policies = {
                fid: PolicyNetwork(model.in_dims[i], model.A, hidden_dim=hidden_dim,
                                   hidden_layers=hidden_layers, activation=self.activation,
                                   uniform_bias_init=uniform_bias_init).to(model.device)
                for i, fid in enumerate(model.dm_ids)
            }
        for policy in self.policies.values():
            policy.requires_grad_(False)
        self.shapes = []
        for fid in model.dm_ids:
            self.shapes.append(tuple(tuple(p.shape) for p in self.policies[fid].parameters()))

    def flat_weights(self):
        return [torch.cat([p.detach().reshape(-1) for p in self.policies[f].parameters()])
                for f in self.model.dm_ids]

    def install(self, flat_weights):
        for fid, flat in zip(self.model.dm_ids, flat_weights):
            offset = 0
            for parameter in self.policies[fid].parameters():
                count = parameter.numel()
                parameter.copy_(flat[offset:offset + count].view_as(parameter))
                offset += count

    def pack(self, candidates):
        """candidates[d]: [candidate, original parameter count]."""
        weights, biases = [], []
        offsets = [0] * self.model.D
        for layer in range(len(self.shapes[0]) // 2):
            ws, bs = [], []
            for d, flat in enumerate(candidates):
                out_dim, in_dim = self.shapes[d][2 * layer]
                count = out_dim * in_dim
                offset = offsets[d]
                w = flat[:, offset:offset + count].reshape(-1, out_dim, in_dim).transpose(1, 2)
                if layer == 0:
                    w = F.pad(w, (0, 0, 0, self.model.F - in_dim))
                ws.append(w)
                bs.append(flat[:, offset + count:offset + count + out_dim])
                offsets[d] += count + out_dim
            weights.append(torch.stack(ws, 1))
            biases.append(torch.stack(bs, 1))
        return tuple(weights), tuple(biases)

    def activate(self, h):
        if self.activation == "sig":
            return torch.sigmoid(h)
        if self.activation == "relu":
            return torch.relu(h)
        return torch.tanh(h)

    @staticmethod
    def fold_first_layer(first, fold, out=None):
        """Section 312: the first-layer weights [candidate, D, F, H] of every
        frame, stacked on the output axis -> [candidate, D, F, n * H].
        ``fold`` [n, D, F] (``orientation.fold_tables``): frame g's row f'
        is the original row fold[g, d, f'], so ``obs @ folded`` gives each
        frame's first layer on the world-frame observations."""
        cand, D, F, H = first.shape
        n = fold.shape[0]
        parts = [torch.gather(first, 2, fold[g][None, :, :, None].expand(cand, D, F, H))
                 for g in range(n)]
        stacked = torch.stack(parts, dim=3).reshape(cand, D, F, n * H)
        if out is None:
            return stacked
        out.copy_(stacked)
        return out

    def forward_frames(self, observations, folded, weights, biases, n):
        """Section 312: logits of ``n`` frames, [candidate, D, n, worlds*cells, A]
        (moves still in each frame's policy order). ``folded`` from
        ``fold_first_layer``; the observations are normalised with symmetric
        statistics, so the frame permutation commutes with the normalisation."""
        cand, D, N, _F = observations.shape
        H = weights[0].shape[-1]
        h = torch.matmul(observations, folded) + biases[0].repeat(1, 1, n)[:, :, None]
        if len(weights) > 1:
            h = self.activate(h)
        h = h.reshape(cand, D, N, n, H).transpose(2, 3).reshape(cand, D, n * N, H)
        for k in range(1, len(weights)):
            h = torch.matmul(h, weights[k]) + biases[k][:, :, None]
            if k < len(weights) - 1:
                h = self.activate(h)
        return h.reshape(cand, D, n, N, h.shape[-1])

    def forward(self, observations, weights, biases):
        """[candidate, D, worlds*cells, F] with weights shared across worlds."""
        h = observations
        for k in range(len(weights)):
            h = torch.matmul(h, weights[k]) + biases[k][:, :, None]
            if k < len(weights) - 1:
                if self.activation == "sig":
                    h = torch.sigmoid(h)
                elif self.activation == "relu":
                    h = torch.relu(h)
                else:
                    h = torch.tanh(h)
        return h
