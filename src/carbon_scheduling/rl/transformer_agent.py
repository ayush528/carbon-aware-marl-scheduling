"""A small causal Transformer actor-critic for the scheduling env (PyTorch).

Why this exists: the MLP in ``numpy_net.py`` sees only the current observation.
The scheduling problem is temporal (diurnal carbon, a backlog with a deadline,
and the consequence of waiting shows up later). A causal transformer can attend
over recent history, so it can learn patterns like "carbon is falling for the
next few slots, wait" or "backlog is aging, dispatch now" that a single-step
MLP must approximate from hand-crafted features.

This is intentionally small (d_model=64, 2 layers, 4 heads) so it trains on CPU
in minutes on the same 336-step weekly episodes used by the MLP PPO baseline.
It keeps the same action/value interface shape as the numpy agent so it can be
evaluated with the same metrics.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TransformerActorCritic(nn.Module):
    """Causal transformer: (obs_t, prev_action_t) -> policy logits, value."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        context: int = 48,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if context < 1:
            raise ValueError("context must be >= 1")
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.d_model = d_model
        self.context = context

        self.obs_embed = nn.Linear(obs_dim, d_model)
        # action id in [0, n_actions); -1 means "no previous action" (start).
        self.act_embed = nn.Embedding(n_actions + 1, d_model)
        self.pos_embed = nn.Embedding(context, d_model)
        self.embed_ln = nn.LayerNorm(d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head_ln = nn.LayerNorm(d_model)
        self.policy_head = nn.Linear(d_model, n_actions)
        self.value_head = nn.Linear(d_model, 1)

        # small init for stable PPO starts (near-uniform policy, near-zero value)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.normal_(self.policy_head.weight, std=0.01)
        nn.init.zeros_(self.value_head.bias)
        nn.init.normal_(self.value_head.weight, std=0.01)

        self._no_act = n_actions  # embedding index for "none"

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _prepare_actions(self, actions: torch.Tensor) -> torch.Tensor:
        # shift to embedding indices: -1 -> n_actions, others unchanged
        a = actions.clone().long()
        a[a < 0] = self._no_act
        return a

    def forward(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, value) for the LAST position.

        Args:
            obs_seq: (B, T, obs_dim) float
            act_seq: (B, T) long, previous action at each step (-1 for none)
        """
        if obs_seq.ndim != 3:
            raise ValueError(f"obs_seq must be (B,T,D), got {tuple(obs_seq.shape)}")
        bsz, seq_len, _ = obs_seq.shape
        if seq_len > self.context:
            obs_seq = obs_seq[:, -self.context :, :]
            act_seq = act_seq[:, -self.context :]
            seq_len = self.context

        pos = torch.arange(seq_len, device=obs_seq.device).unsqueeze(0)
        x = (
            self.obs_embed(obs_seq)
            + self.act_embed(self._prepare_actions(act_seq))
            + self.pos_embed(pos)
        )
        x = self.embed_ln(x)

        # causal mask: token t may attend to <= t
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=obs_seq.device)
        h = self.encoder(x, mask=mask, is_causal=True)
        h = self.head_ln(h[:, -1, :])
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    def act(
        self,
        obs: np.ndarray,
        history_obs: list[np.ndarray],
        history_actions: list[int],
        rng: np.random.Generator,
    ) -> tuple[int, float, float]:
        """Sample an action given current obs and the episode history."""
        obs_seq, act_seq = self._build_sequence(obs, history_obs, history_actions)
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(obs_seq, act_seq)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        action = int(rng.choice(self.n_actions, p=probs))
        logp = float(np.log(probs[action] + 1e-12))
        return action, logp, float(value[0].cpu())

    def _build_sequence(
        self,
        obs: np.ndarray,
        history_obs: list[np.ndarray],
        history_actions: list[int],
        *,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.device
        # history_obs/actions are states/actions BEFORE current obs; current
        # action token is "no previous action yet" for the decision point.
        obs_list = [*history_obs, np.asarray(obs, dtype=np.float32)]
        act_list = [*history_actions, -1]
        # keep only the context window
        obs_list = obs_list[-self.context :]
        act_list = act_list[-self.context :]
        obs_t = torch.as_tensor(np.asarray(obs_list, dtype=np.float32), device=dev).unsqueeze(0)
        act_t = torch.as_tensor(act_list, dtype=torch.long, device=dev).unsqueeze(0)
        return obs_t, act_t

    def ppo_loss(
        self,
        obs_seq: torch.Tensor,  # (B, T, obs_dim)
        act_seq: torch.Tensor,  # (B, T) prev actions
        actions: torch.Tensor,  # (B,) action taken at last step
        old_logp: torch.Tensor,  # (B,)
        advantages: torch.Tensor,  # (B,)
        returns: torch.Tensor,  # (B,)
        *,
        clip: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits, value = self.forward(obs_seq, act_seq)
        logp_all = torch.log_softmax(logits, dim=-1)
        probs = logp_all.exp()
        logp = logp_all.gather(1, actions.view(-1, 1)).squeeze(1)

        ratio = torch.exp(logp - old_logp)
        clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
        surrogate = torch.min(ratio * advantages, clipped * advantages)
        policy_loss = -surrogate.mean()
        value_loss = ((value - returns) ** 2).mean()
        entropy = -(probs * logp_all).sum(dim=-1).mean()
        total = policy_loss + vf_coef * value_loss - ent_coef * entropy

        diag = {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
            "clip_fraction": float((torch.abs(ratio - 1.0) > clip).float().mean().item()),
            "approx_kl": float(((ratio - 1.0) - torch.log(ratio)).mean().item()),
        }
        return total, diag
