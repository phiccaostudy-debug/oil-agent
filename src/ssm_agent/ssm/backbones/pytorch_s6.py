"""Pure-PyTorch Selective SSM (S6-style diagonal recurrence with S4D-Real/HiPPO init)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (compatible across PyTorch 2.x)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class PurePyTorchSelectiveSSM(nn.Module):
    """
    Khối Selective SSM đệ quy O(1) thuần PyTorch cho tầng sự kiện:
      Delta_t = softplus(W_delta u_t + kappa * (novelty_prior - offset))
      A_bar_t = exp(Delta_t * A), với A = -exp(A_log) < 0 (S4D-Real init)
      B_bar_t * u_t = ((exp(Delta_t * A) - 1) / A) * (u_t outer B_t)
      h_t = A_bar_t * h_{t-1} + B_bar_t * u_t
    """

    def __init__(
        self,
        d_model: int = 256,
        d_state: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self._d_model = d_model
        self._d_state = d_state
        self._num_layers = num_layers

        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.w_delta = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.w_b = nn.ModuleList([nn.Linear(d_model, d_state, bias=False) for _ in range(num_layers)])
        self.w_c = nn.ModuleList([nn.Linear(d_model, d_state, bias=False) for _ in range(num_layers)])
        self.d_skip = nn.ParameterList([nn.Parameter(torch.ones(d_model) * 0.5) for _ in range(num_layers)])

        # S4D-Real multi-scale initialization: A_{d, n} = -(n + 1)
        n_idx = torch.arange(1, d_state + 1, dtype=torch.float32)
        base_a_log = torch.log(n_idx).unsqueeze(0).expand(d_model, d_state).clone()
        # Scale slightly gentler for deep layers so long-range trajectories persist
        self.a_logs = nn.ParameterList(
            [nn.Parameter(base_a_log - 0.5 * math.log(layer_idx + 1)) for layer_idx in range(num_layers)]
        )

        # Initialize delta bias negative so repetitive inputs default to gentle/low gate
        for l_idx in range(num_layers):
            nn.init.constant_(self.w_delta[l_idx].bias, -1.6)
            nn.init.normal_(self.w_delta[l_idx].weight, std=0.02)
            nn.init.orthogonal_(self.w_b[l_idx].weight)
            nn.init.orthogonal_(self.w_c[l_idx].weight)

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def d_state(self) -> int:
        return self._d_state

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def init_state(self) -> torch.Tensor:
        device = self.a_logs[0].device
        return torch.zeros((self._num_layers, self._d_model, self._d_state), dtype=torch.float32, device=device)

    def step(
        self,
        x_t: torch.Tensor,
        prev_layer_states: torch.Tensor,
        novelty_prior: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_in = x_t
        next_states: list[torch.Tensor] = []
        last_a_bar = torch.zeros((self._d_model, self._d_state), dtype=x_t.dtype, device=x_t.device)
        last_write_term = torch.zeros((self._d_model, self._d_state), dtype=x_t.dtype, device=x_t.device)

        # Scale novelty prior so repetitive logs shrink gate while errors/novelty open gate sharply
        novelty_shift = 2.1 * (novelty_prior - 0.35)

        for l_idx in range(self._num_layers):
            u_t = self.norms[l_idx](h_in)
            delta_raw = self.w_delta[l_idx](u_t) + novelty_shift
            delta_t = F.softplus(delta_raw).clamp(min=1e-4, max=5.0)

            b_t = self.w_b[l_idx](u_t)
            c_t = self.w_c[l_idx](u_t)

            a_mat = -torch.exp(self.a_logs[l_idx]).clamp(min=1e-4, max=100.0)
            delta_a = delta_t.unsqueeze(-1) * a_mat
            a_bar = torch.exp(delta_a)
            # Exact ZOH factor: (exp(delta * A) - 1) / A, always positive and well-conditioned
            zoh = torch.expm1(delta_a) / a_mat

            write_term = zoh * (u_t.unsqueeze(-1) * b_t.unsqueeze(0))
            h_next = a_bar * prev_layer_states[l_idx] + write_term
            y_layer = (h_next * c_t.unsqueeze(0)).sum(dim=-1) + self.d_skip[l_idx] * u_t

            h_in = h_in + y_layer
            next_states.append(h_next)
            last_a_bar = a_bar
            last_write_term = write_term

        return h_in, torch.stack(next_states, dim=0), last_a_bar, last_write_term
