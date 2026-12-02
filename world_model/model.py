"""Ensemble MLP that predicts the 20 ms state change of the arm and the box.

next_state = state + delta, delta = model(normalized state, action) * delta_std + delta_mean, then the box
rotation (6 numbers) is re-orthonormalized. All ensemble members are evaluated in one batched matrix
product (weights of shape [members, in, out]), on CPU or CUDA.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from world_model.state import ACTION_DIM, BR, STATE_DIM


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available (see tools/check_gpu.py)")
    return torch.device(name)


class EnsembleLinear(nn.Module):
    def __init__(self, members: int, n_in: int, n_out: int):
        super().__init__()
        bound = 1.0 / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(members, n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, n_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [members, batch, n_in]
        return torch.baddbmm(self.bias, x, self.weight)


def orthonormalize_rot6(r6: torch.Tensor) -> torch.Tensor:
    a, b = r6[..., :3], r6[..., 3:]
    x = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b - (x * b).sum(-1, keepdim=True) * x
    y = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([x, y], dim=-1)


class WorldModel(nn.Module):
    """Learned dynamics: (state [.., 33], action [.., 8]) -> next state, per ensemble member."""

    def __init__(self, members: int = 5, hidden: int = 512, layers: int = 4):
        super().__init__()
        self.config = {"members": members, "hidden": hidden, "layers": layers}
        dims = [STATE_DIM + ACTION_DIM] + [hidden] * layers + [STATE_DIM]
        self.layers = nn.ModuleList(EnsembleLinear(members, a, b) for a, b in zip(dims[:-1], dims[1:]))
        for name in ("s_mean", "d_mean"):
            self.register_buffer(name, torch.zeros(STATE_DIM))
        for name in ("s_std", "d_std"):
            self.register_buffer(name, torch.ones(STATE_DIM))

    @property
    def members(self) -> int:
        return self.config["members"]

    def set_normalization(self, s_mean, s_std, d_mean, d_std) -> None:
        for name, value in (("s_mean", s_mean), ("s_std", s_std), ("d_mean", d_mean), ("d_std", d_std)):
            getattr(self, name).copy_(torch.as_tensor(value, dtype=torch.float32))
        self.s_std.clamp_(min=1e-6)
        self.d_std.clamp_(min=1e-6)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Normalized state change. state, action: [members, batch, dim]."""
        x = torch.cat([(state - self.s_mean) / self.s_std, action], dim=-1)
        for layer in self.layers[:-1]:
            x = torch.nn.functional.silu(layer(x))
        return self.layers[-1](x)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Next state for every member: [members, batch, 33]."""
        nxt = state + self(state, action) * self.d_std + self.d_mean
        return torch.cat([nxt[..., :BR.start], orthonormalize_rot6(nxt[..., BR]), nxt[..., BR.stop:]], dim=-1)

    @torch.no_grad()
    def rollout(self, state0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Open-loop imagination. state0: [batch, 33], actions: [batch, H, 8] ->
        states [members, batch, H + 1, 33] (each member follows its own predictions)."""
        s = state0.unsqueeze(0).expand(self.members, -1, -1)
        out = [s]
        for k in range(actions.shape[1]):
            s = self.step(s, actions[:, k].unsqueeze(0).expand(self.members, -1, -1))
            out.append(s)
        return torch.stack(out, dim=2)

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "WorldModel":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.extra = ckpt.get("extra", {})
        return model.to(device).eval()
