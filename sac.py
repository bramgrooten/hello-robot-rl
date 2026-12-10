"""Soft Actor-Critic from pixels (Haarnoja et al. 2018), sized for a laptop.

A small conv encoder with a spatial-softmax head, a tanh-Gaussian actor and twin
critics. The encoder is trained by the critic only; the actor sees detached
features, the standard arrangement for pixel SAC (Yarats et al. 2021).
"""

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


def weight_init(m: nn.Module) -> None:
    """Orthogonal init for linear layers, delta-orthogonal for convs (Xiao et al.
    2018): an orthogonal matrix at each kernel's centre tap, zeros elsewhere.

    With PyTorch's default init our encoder died within hours: every conv output
    was exactly zero, and the policy learned to ignore the camera.
    """
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
        mid = m.weight.size(2) // 2
        nn.init.orthogonal_(m.weight.data[:, :, mid, mid], nn.init.calculate_gain("relu"))


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ augmentation (Kostrikov et al. 2021): pad by replication, crop back at a
    random offset, independently per image."""
    n, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    top = torch.randint(0, 2 * pad + 1, (n, 1, 1, 1), device=x.device)
    left = torch.randint(0, 2 * pad + 1, (n, 1, 1, 1), device=x.device)
    rows = top + torch.arange(h, device=x.device).view(1, 1, h, 1)
    cols = left + torch.arange(w, device=x.device).view(1, 1, 1, w)
    batch = torch.arange(n, device=x.device).view(n, 1, 1, 1)
    chan = torch.arange(c, device=x.device).view(1, c, 1, 1)
    return x[batch, chan, rows, cols]


class SpatialSoftmax(nn.Module):
    """Each feature map -> the (x, y) of its softmax-weighted centre (Levine et al.
    2016). The reward is a question about *where* the dot is, so coordinates are
    exactly what the actor should get. C channels give 2C numbers in [-1, 1]."""

    def __init__(self, h: int, w: int):
        super().__init__()
        xs, ys = torch.meshgrid(torch.linspace(-1, 1, w), torch.linspace(-1, 1, h), indexing="xy")
        self.register_buffer("pos_x", xs.reshape(1, -1))
        self.register_buffer("pos_y", ys.reshape(1, -1))
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        p = F.softmax(x.reshape(n * c, h * w) / self.log_temperature.exp(), dim=-1)
        coords = torch.cat([(p * self.pos_x).sum(-1, keepdim=True),
                            (p * self.pos_y).sum(-1, keepdim=True)], dim=-1)
        return coords.reshape(n, 2 * c)


class Encoder(nn.Module):
    """4 conv layers of 32 channels, then a spatial softmax: 64 features."""

    def __init__(self, image_shape: tuple, channels: int = 32):
        super().__init__()
        h, w, c = image_shape  # channels last: k stacked RGB frames are 3k channels
        self.conv = nn.Sequential(
            nn.Conv2d(c, channels, 3, stride=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            _, _, fh, fw = self.conv(torch.zeros(1, c, h, w)).shape
        assert min(fh, fw) >= 2, "images must be at least 48x48 for a spatial softmax"
        self.head = SpatialSoftmax(fh, fw)
        self.out_dim = 2 * channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


def mlp(i: int, hidden: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, o))


class Actor(nn.Module):
    def __init__(self, feat: int, state: int, action: int, hidden: int):
        super().__init__()
        self.net = mlp(feat + state, hidden, 2 * action)

    def forward(self, f, s, deterministic=False):
        mean, log_std = self.net(torch.cat([f, s], -1)).chunk(2, -1)
        log_std = log_std.clamp(-10, 2)
        if deterministic:
            return torch.tanh(mean), None
        eps = torch.randn_like(mean)
        u = mean + log_std.exp() * eps
        # Gaussian log-prob, corrected for the tanh squashing.
        log_prob = (-0.5 * eps.pow(2) - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        log_prob -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1, keepdim=True)
        return torch.tanh(u), log_prob


class Critic(nn.Module):
    def __init__(self, feat: int, state: int, action: int, hidden: int):
        super().__init__()
        self.q1 = mlp(feat + state + action, hidden, 1)
        self.q2 = mlp(feat + state + action, hidden, 1)

    def forward(self, f, s, a):
        x = torch.cat([f, s, a], -1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """Images stay uint8 until sampled, so 100k transitions fit in a few GB."""

    def __init__(self, capacity: int, image_shape: tuple, state_dim: int, action_dim: int):
        self.capacity, self.i, self.full = capacity, 0, False
        self.img = np.empty((capacity, *image_shape), np.uint8)
        self.next_img = np.empty_like(self.img)
        self.state = np.empty((capacity, state_dim), np.float32)
        self.next_state = np.empty_like(self.state)
        self.action = np.empty((capacity, action_dim), np.float32)
        self.reward = np.empty((capacity, 1), np.float32)
        self.done = np.empty((capacity, 1), np.float32)

    def __len__(self) -> int:
        return self.capacity if self.full else self.i

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self.i
        self.img[i], self.state[i] = obs["image"], obs["state"]
        self.next_img[i], self.next_state[i] = next_obs["image"], next_obs["state"]
        self.action[i], self.reward[i], self.done[i] = action, reward, done
        self.i = (i + 1) % self.capacity
        self.full = self.full or self.i == 0

    def sample(self, n: int, device: str):
        idx = np.random.randint(0, len(self), size=n)

        def image(a):  # NHWC uint8 -> NCHW float in [0, 1]
            return torch.as_tensor(a[idx], device=device).permute(0, 3, 1, 2).float() / 255

        def vec(a):
            return torch.as_tensor(a[idx], device=device)

        return (image(self.img), vec(self.state), vec(self.action), vec(self.reward),
                image(self.next_img), vec(self.next_state), vec(self.done))


class SAC:
    def __init__(self, image_shape, state_dim, action_dim, device, lr=3e-4, batch_size=128,
                 hidden=512, discount=0.99, tau=0.005, init_alpha=0.1):
        self.device, self.batch_size = device, batch_size
        self.discount, self.tau = discount, tau
        self.shift = max(1, round(image_shape[0] * 4 / 84))  # DrQ's 4 px at 84x84
        self.encoder = Encoder(image_shape)
        f = self.encoder.out_dim
        self.actor = Actor(f, state_dim, action_dim, hidden)
        self.critic = Critic(f, state_dim, action_dim, hidden)
        self.critic_target = Critic(f, state_dim, action_dim, hidden)
        for m in (self.encoder, self.actor, self.critic):
            m.apply(weight_init)  # on CPU: MPS has no QR decomposition for orthogonal_
        self.critic_target.load_state_dict(self.critic.state_dict())
        for m in (self.encoder, self.actor, self.critic, self.critic_target):
            m.to(device)
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=device,
                                      requires_grad=True)
        self.target_entropy = -action_dim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam([*self.critic.parameters(),
                                            *self.encoder.parameters()], lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs: dict, deterministic=False) -> np.ndarray:
        img = torch.as_tensor(obs["image"], device=self.device).permute(2, 0, 1)[None].float() / 255
        state = torch.as_tensor(obs["state"], device=self.device)[None]
        action, _ = self.actor(self.encoder(img), state, deterministic)
        return action[0].cpu().numpy()

    def update(self, buffer: ReplayBuffer) -> dict:
        img, s, a, r, next_img, next_s, done = buffer.sample(self.batch_size, self.device)
        img, next_img = random_shift(img, self.shift), random_shift(next_img, self.shift)
        alpha = self.log_alpha.exp()
        self.updates += 1

        with torch.no_grad():
            next_f = self.encoder(next_img)
            next_a, next_logp = self.actor(next_f, next_s)
            target_q = torch.min(*self.critic_target(next_f, next_s, next_a)) - alpha * next_logp
            target_q = r + (1 - done) * self.discount * target_q
        f = self.encoder(img)
        q1, q2 = self.critic(f, s, a)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        out = {"critic_loss": critic_loss.item(), "q": q1.mean().item(), "alpha": alpha.item()}

        # Actor, temperature and target network every second update.
        if self.updates % 2 == 0:
            f = f.detach()  # the actor must not drag the encoder around
            new_a, logp = self.actor(f, s)
            actor_loss = (alpha.detach() * logp - torch.min(*self.critic(f, s, new_a))).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            alpha_loss = (-self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                for p, t in zip(self.critic.parameters(), self.critic_target.parameters(),
                                strict=True):
                    t.lerp_(p, self.tau)
            out["actor_loss"] = actor_loss.item()
        return out

    def state_dict(self) -> dict:
        return {"encoder": self.encoder.state_dict(), "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu()}

    def load_state_dict(self, state: dict) -> None:
        for name in ("encoder", "actor", "critic", "critic_target"):
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
