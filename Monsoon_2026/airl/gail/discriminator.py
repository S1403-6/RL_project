"""
discriminator.py (GAIL)
=======================
GAIL discriminator D(s, a) (Ho & Ermon 2016) with the same DAC absorbing-state handling as the
AIRL discriminator (Kostrikov et al. 2019), so both methods are trained by the identical pipeline
(adversarial_trainer.py) and differ only in the discriminator / reward.

Inputs: normalized 32-D observation + absorbing indicator (33-D) and the raw policy action.
    logit = D_psi(s, a)                       (log D - log(1 - D))
    PPO reward r_GAIL = -log(1 - D(s, a)) = softplus(logit)
Absorbing self-loop: D(s_a, 0); terminal transitions are bootstrapped with its value.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(inp, hidden=256, out=1):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class GAILDiscriminator(nn.Module):
    kind = "gail"
    uses_log_pi = False

    def __init__(self, obs_dim=32, act_dim=2, gamma=0.99, hidden=256):
        super().__init__()
        self.gamma = gamma
        self.net = mlp(obs_dim + 1 + act_dim, hidden)

    def logits(self, s, a, s2, log_pi=None):
        return self.net(torch.cat([s, a], -1)).squeeze(-1)

    def gp_score(self, s, a, s2):
        return self.logits(s, a, s2)

    def reward(self, s, a, s2, log_pi=None):
        """PPO reward = -log(1 - D(s, a))."""
        return F.softplus(self.logits(s, a, s2))

    def absorbing_reward(self, absorbing):
        return F.softplus(self.logits(absorbing, torch.zeros(len(absorbing), 2, device=absorbing.device), absorbing))
