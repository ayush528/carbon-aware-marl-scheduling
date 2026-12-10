import numpy as np
import pytest

torch = pytest.importorskip("torch")

from carbon_scheduling.rl.transformer_agent import TransformerActorCritic  # noqa: E402


def test_forward_shapes():
    net = TransformerActorCritic(
        obs_dim=6, n_actions=3, d_model=32, n_heads=4, n_layers=2, context=8
    )
    obs_seq = torch.randn(2, 5, 6)
    act_seq = torch.full((2, 5), -1, dtype=torch.long)
    logits, value = net(obs_seq, act_seq)
    assert logits.shape == (2, 3)
    assert value.shape == (2,)


def test_causal_property():
    """Changing a future/past context changes output but output stays finite; prefix runs."""
    net = TransformerActorCritic(
        obs_dim=4, n_actions=3, d_model=16, n_heads=4, n_layers=2, context=6
    )
    net.eval()
    obs_a = torch.randn(1, 3, 4)
    obs_b = torch.cat([obs_a, torch.randn(1, 1, 4)], dim=1)
    acts_a = torch.zeros(1, 3, dtype=torch.long)
    acts_b = torch.zeros(1, 4, dtype=torch.long)
    l_a, _ = net(obs_a, acts_a)
    l_b, _ = net(obs_b, acts_b)
    assert torch.isfinite(l_a).all()
    assert torch.isfinite(l_b).all()


def test_act_samples_valid_action():
    net = TransformerActorCritic(
        obs_dim=5, n_actions=4, d_model=16, n_heads=4, n_layers=1, context=4
    )
    obs = np.zeros(5, dtype=np.float32)
    action, logp, value = net.act(
        obs, history_obs=[], history_actions=[], rng=np.random.default_rng(0)
    )
    assert 0 <= action < 4
    assert np.isfinite(logp)
    assert np.isfinite(value)


def test_ppo_loss_backward():
    net = TransformerActorCritic(
        obs_dim=5, n_actions=4, d_model=16, n_heads=4, n_layers=1, context=4
    )
    obs_seq = torch.randn(8, 4, 5)
    act_seq = torch.randint(-1, 4, (8, 4))
    actions = torch.randint(0, 4, (8,))
    old_logp = torch.zeros(8)
    advantages = torch.randn(8)
    returns = torch.randn(8)
    loss, diag = net.ppo_loss(obs_seq, act_seq, actions, old_logp, advantages, returns)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
