"""Small GRU actor-critic with manual gradients (numpy).

This is the missing recurrent baseline: unlike the feedforward MLP it can carry
state across slots, and unlike the Transformer it is cheap and sequential.
The interface mirrors ``ActorCritic`` but ``act``/``forward`` take and return a
hidden state so rollouts can be recurrent.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class GRUActorCritic:
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 32, seed: int = 0) -> None:
        if min(obs_dim, n_actions, hidden) < 1:
            raise ValueError("obs_dim, n_actions and hidden must all be >= 1")
        rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        scale_i = np.sqrt(2.0 / (obs_dim + hidden))
        scale_h = np.sqrt(2.0 / (hidden + hidden))
        self.params = {
            "Wz": rng.normal(0.0, scale_i, (hidden, obs_dim)),
            "Uz": rng.normal(0.0, scale_h, (hidden, hidden)),
            "bz": np.zeros(hidden),
            "Wr": rng.normal(0.0, scale_i, (hidden, obs_dim)),
            "Ur": rng.normal(0.0, scale_h, (hidden, hidden)),
            "br": np.zeros(hidden),
            "Wh": rng.normal(0.0, scale_i, (hidden, obs_dim)),
            "Uh": rng.normal(0.0, scale_h, (hidden, hidden)),
            "bh": np.zeros(hidden),
            "Wp": rng.normal(0.0, 0.01, (n_actions, hidden)),
            "bp": np.zeros(n_actions),
            "Wv": rng.normal(0.0, 0.01, (1, hidden)),
            "bv": np.zeros(1),
        }

    def initial_hidden(self, batch: int = 1) -> np.ndarray:
        return np.zeros((batch, self.hidden), dtype=np.float64)

    def step(self, obs: np.ndarray, h: np.ndarray):
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        h = np.atleast_2d(np.asarray(h, dtype=np.float64))
        p = self.params
        z = _sigmoid(x @ p["Wz"].T + h @ p["Uz"].T + p["bz"])
        r = _sigmoid(x @ p["Wr"].T + h @ p["Ur"].T + p["br"])
        n = np.tanh(x @ p["Wh"].T + (r * h) @ p["Uh"].T + p["bh"])
        h_new = (1.0 - z) * n + z * h
        logits = h_new @ p["Wp"].T + p["bp"]
        probs = _softmax(logits)
        value = (h_new @ p["Wv"].T + p["bv"]).ravel()
        cache = (x, h, z, r, n, h_new, logits, probs, value)
        return logits, probs, value, h_new, cache

    def forward(self, obs: np.ndarray, h: np.ndarray | None = None):
        if h is None:
            h = self.initial_hidden(len(np.atleast_2d(obs)))
        logits, probs, value, h_new, _ = self.step(obs, h)
        return logits, probs, value, h_new

    def act(self, obs: np.ndarray, h: np.ndarray, rng: np.random.Generator):
        _logits, probs, value, h_new, _ = self.step(obs, h)
        action = int(rng.choice(self.n_actions, p=probs[0]))
        return action, float(np.log(probs[0, action] + 1e-12)), float(value[0]), h_new

    def sequence_loss_and_grads(
        self,
        obs_seq: np.ndarray,  # (T, obs_dim)
        h0: np.ndarray,  # (1, hidden)
        actions: np.ndarray,  # (T,)
        old_logp: np.ndarray,  # (T,)
        advantages: np.ndarray,  # (T,)
        returns: np.ndarray,  # (T,)
        *,
        clip: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
    ):
        """PPO loss over one full sequence (BPTT through the episode)."""
        T = obs_seq.shape[0]
        caches = []
        h = h0.copy()
        for t in range(T):
            _, _, _, h, cache = self.step(obs_seq[t], h)
            caches.append(cache)
        x, h_prev, z, r, n, h_new, logits, probs, values = map(
            lambda arr: np.stack(arr, axis=0), zip(*caches, strict=False)
        )
        # squeeze batch dim (1)
        x, h_prev, z, r, n, h_new, logits, probs = [
            a[:, 0, :] for a in (x, h_prev, z, r, n, h_new, logits, probs)
        ]
        values = values[:, 0]

        logp_all = np.log(probs + 1e-12)
        logp = logp_all[np.arange(T), actions]
        ratio = np.exp(logp - old_logp)
        clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
        surrogate = np.minimum(ratio * advantages, clipped * advantages)
        policy_loss = -surrogate.mean()
        value_loss = ((values - returns) ** 2).mean()
        per_sample_entropy = -(probs * logp_all).sum(axis=1)
        entropy = per_sample_entropy.mean()
        total = policy_loss + vf_coef * value_loss - ent_coef * entropy

        active = (ratio * advantages) <= (clipped * advantages)
        d_surrogate = np.where(active, ratio * advantages, 0.0) / T
        onehot = np.zeros_like(probs)
        onehot[np.arange(T), actions] = 1.0
        d_logits = -d_surrogate[:, None] * (onehot - probs)
        d_logits -= (ent_coef / T) * (-probs * (logp_all + per_sample_entropy[:, None]))
        d_value = 2.0 * vf_coef * (values - returns) / T

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["Wp"] += d_logits.T @ h_new
        grads["bp"] += d_logits.sum(axis=0)
        grads["Wv"] += d_value[:, None].T @ h_new
        grads["bv"] += np.array([d_value.sum()])

        dh_next = np.zeros((1, self.hidden))
        for t in reversed(range(T)):
            dh = (
                d_logits[t : t + 1] @ self.params["Wp"]
                + d_value[t : t + 1] * self.params["Wv"]
                + dh_next
            )
            # h_t = (1-z)*n + z*h_prev
            dn = dh * (1.0 - z[t : t + 1])
            dz = dh * (h_prev[t : t + 1] - n[t : t + 1])
            dh_prev = dh * z[t : t + 1]

            dn_pre = dn * (1.0 - n[t : t + 1] ** 2)
            grads["Wh"] += dn_pre.T @ x[t : t + 1]
            grads["Uh"] += dn_pre.T @ (r[t : t + 1] * h_prev[t : t + 1])
            grads["bh"] += dn_pre[0]
            dh_prev += (dn_pre @ self.params["Uh"]) * r[t : t + 1]
            dr = (dn_pre @ self.params["Uh"]) * h_prev[t : t + 1]

            dr_pre = dr * r[t : t + 1] * (1.0 - r[t : t + 1])
            grads["Wr"] += dr_pre.T @ x[t : t + 1]
            grads["Ur"] += dr_pre.T @ h_prev[t : t + 1]
            grads["br"] += dr_pre[0]
            dh_prev += dr_pre @ self.params["Ur"]

            dz_pre = dz * z[t : t + 1] * (1.0 - z[t : t + 1])
            grads["Wz"] += dz_pre.T @ x[t : t + 1]
            grads["Uz"] += dz_pre.T @ h_prev[t : t + 1]
            grads["bz"] += dz_pre[0]
            dh_prev += dz_pre @ self.params["Uz"]
            dh_next = dh_prev

        diagnostics = {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy),
            "clip_fraction": float(np.mean(np.abs(ratio - 1.0) > clip)),
        }
        return float(total), grads, diagnostics
