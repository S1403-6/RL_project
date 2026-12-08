"""
airl_discriminator.py
=====================
AIRL discriminator (Fu, Luo & Levine 2018) with DAC-style absorbing states (Kostrikov et al. 2019).

Inputs are the normalized 32-D observation plus one "absorbing" indicator (33-D):
    real state      s   = [obs, 0]
    absorbing state s_a = [0, ..., 0, 1]       every terminal transition goes to s_a

    f(s, a, s') = g(s) + gamma * h(s') - h(s)     g: state-only reward, h: shaping potential
    h(s_a) = 0                                    (equivalent to the (1 - done) mask on h(s'))

    D(s, a, s') = exp(f) / (exp(f) + pi(a|s))  ->  logit = f(s, a, s') - log pi(a|s)

    log pi(a|s) is evaluated by the current policy on the *raw* (unclipped) Gaussian action that
    was actually sampled. For the absorbing self-loop (s_a -> s_a) the action is irrelevant and
    log pi := 0, so its logit is g(s_a).

Generator (PPO) reward = log D - log(1 - D) = f(s, a, s') - log pi(a|s)   (the real AIRL reward).
The absorbing self-loop reward g(s_a) is learned like any other reward; terminal transitions
are bootstrapped with its value g(s_a) / (1 - gamma) (see adversarial_trainer.py).
"""
import torch
import torch.nn as nn


def mlp(inp, hidden=256, out=1):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class AIRLDiscriminator(nn.Module):
    kind = "airl"
    uses_log_pi = True

    def __init__(self, obs_dim=32, act_dim=2, gamma=0.99, hidden=256):
        super().__init__()
        self.gamma = gamma
        self.g = mlp(obs_dim + 1, hidden)          # state-only reward g(s)
        self.h = mlp(obs_dim + 1, hidden)          # shaping potential h(s)

    def potential(self, x):
        return self.h(x).squeeze(-1) * (1.0 - x[:, -1])          # h(s_a) = 0

    def state_reward(self, x):
        """Disentangled reward g(s) -- the learned reward AIRL recovers."""
        return self.g(x).squeeze(-1)

    def f(self, s, a, s2):
        return self.state_reward(s) + self.gamma * self.potential(s2) - self.potential(s)

    def logits(self, s, a, s2, log_pi):
        return self.f(s, a, s2) - log_pi

    def gp_score(self, s, a, s2):
        return self.f(s, a, s2)

    def reward(self, s, a, s2, log_pi):
        """PPO reward = f - log pi (= log D - log(1 - D))."""
        return self.f(s, a, s2) - log_pi

    def absorbing_reward(self, absorbing):
        return self.state_reward(absorbing)
