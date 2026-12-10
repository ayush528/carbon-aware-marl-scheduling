"""Extra neural variants for exploratory MARL comparisons (numpy).

Includes:
- Dueling Q-network
- Residual MLP Q-network
- Attention/DeepSets encoder over per-agent feature vectors (for centralized critic/mixer)
These are intentionally small and dependency-free (numpy) to run in this repo.
"""

from __future__ import annotations

import numpy as np


def _relu(x):
    return np.maximum(0.0, x)


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


class DuelingQNet:
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        s = np.sqrt(2.0 / obs_dim)
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.params = {
            "W1": rng.normal(0.0, s, (hidden, obs_dim)),
            "b1": np.zeros(hidden),
            "Wv": rng.normal(0.0, 0.01, (1, hidden)),
            "bv": np.zeros(1),
            "Wa": rng.normal(0.0, 0.01, (n_actions, hidden)),
            "ba": np.zeros(n_actions),
        }

    def forward(self, obs):
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        z = _relu(x @ self.params["W1"].T + self.params["b1"])
        v = z @ self.params["Wv"].T + self.params["bv"]  # (B,1)
        a = z @ self.params["Wa"].T + self.params["ba"]  # (B,A)
        q = v + (a - a.mean(axis=1, keepdims=True))
        return q, x, z, v, a

    def q_values(self, obs):
        return self.forward(obs)[0]

    def act(self, obs, rng, epsilon):
        if rng.random() < epsilon:
            return int(rng.integers(0, self.n_actions))
        return int(np.argmax(self.q_values(obs)[0]))

    def grads_for_action(self, obs, action, dq):
        q, x, z, v, a = self.forward(obs)
        x, z = x[0], z[0]
        A = self.n_actions
        grads = {k: np.zeros_like(vv) for k, vv in self.params.items()}
        dqv = dq
        dqa = np.zeros(A)
        dqa[action] = dq
        # q = v + (a - mean(a)); d/da_k = dq*(delta_ka - 1/A)
        da = dqa - dqa.mean()
        grads["Wa"] += da[:, None] * z[None, :]
        grads["ba"] += da
        grads["Wv"] += np.array([[dqv]]) * z[None, :]
        grads["bv"] += np.array([dqv])
        dz = self.params["Wa"].T @ da + self.params["Wv"].T.ravel() * dqv
        dz = dz * (z > 0)
        grads["W1"] += dz[:, None] * x[None, :]
        grads["b1"] += dz
        return grads

    def copy_from(self, other):
        for k in self.params:
            self.params[k] = other.params[k].copy()


class ResidualQNet:
    """Two-layer MLP with a residual skip on hidden width."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / obs_dim), (hidden, obs_dim)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "Wo": rng.normal(0.0, 0.01, (n_actions, hidden)),
            "bo": np.zeros(n_actions),
        }
        # projection for skip if needed
        if obs_dim != hidden:
            self.params["Ws"] = rng.normal(0.0, np.sqrt(2.0 / obs_dim), (hidden, obs_dim))
        else:
            self.params["Ws"] = np.eye(hidden)

    def forward(self, obs):
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        h1 = _relu(x @ self.params["W1"].T + self.params["b1"])
        skip = x @ self.params["Ws"].T
        h2 = _relu(h1 @ self.params["W2"].T + self.params["b2"] + skip)
        q = h2 @ self.params["Wo"].T + self.params["bo"]
        return q, x, h1, skip, h2

    def q_values(self, obs):
        return self.forward(obs)[0]

    def act(self, obs, rng, epsilon):
        if rng.random() < epsilon:
            return int(rng.integers(0, self.n_actions))
        return int(np.argmax(self.q_values(obs)[0]))

    def grads_for_action(self, obs, action, dq):
        q, x, h1, skip, h2 = self.forward(obs)
        x, h1, skip, h2 = x[0], h1[0], skip[0], h2[0]
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        da = np.zeros(self.n_actions)
        da[action] = dq
        grads["Wo"] += da[:, None] * h2[None, :]
        grads["bo"] += da
        dh2 = (self.params["Wo"].T @ da) * (h2 > 0)
        grads["W2"] += dh2[:, None] * h1[None, :]
        grads["b2"] += dh2
        # skip path
        grads["Ws"] += dh2[:, None] * x[None, :]
        dh1 = (self.params["W2"].T @ dh2) * (h1 > 0)
        grads["W1"] += dh1[:, None] * x[None, :]
        grads["b1"] += dh1
        # skip also gets gradient through Ws (already added) and no further.
        # also gradient from skip through W1 path is not present; skip goes direct.
        return grads

    def copy_from(self, other):
        for k in self.params:
            self.params[k] = other.params[k].copy()


class AttentionSetEncoder:
    """Tiny self-attention over agent feature vectors -> pooled context.

    Input: (n_agents, feat_dim). Output: (n_agents, out_dim) context-aware embeddings
    and pooled (out_dim,).
    """

    def __init__(self, feat_dim: int, out_dim: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        s = np.sqrt(2.0 / feat_dim)
        self.feat_dim, self.out_dim = feat_dim, out_dim
        self.params = {
            "Wq": rng.normal(0.0, s, (out_dim, feat_dim)),
            "Wk": rng.normal(0.0, s, (out_dim, feat_dim)),
            "Wv": rng.normal(0.0, s, (out_dim, feat_dim)),
            "Wo": rng.normal(0.0, 0.01, (out_dim, out_dim)),
            "bo": np.zeros(out_dim),
        }

    def forward(self, x):
        # x: (N, F)
        x = np.asarray(x, dtype=np.float64)
        q = x @ self.params["Wq"].T
        k = x @ self.params["Wk"].T
        v = x @ self.params["Wv"].T
        scale = np.sqrt(self.out_dim)
        scores = (q @ k.T) / scale
        w = _softmax(scores, axis=-1)
        ctx = w @ v
        out = _relu(ctx @ self.params["Wo"].T + self.params["bo"])
        pooled = out.mean(axis=0)
        return out, pooled, (x, q, k, v, w, ctx, scores)


def deepsets_pool(agent_feats: np.ndarray) -> np.ndarray:
    """Permutation-invariant DeepSets-style pooling (mean+max)."""
    x = np.asarray(agent_feats, dtype=np.float64)
    return np.concatenate([x.mean(axis=0), x.max(axis=0)], axis=0)
