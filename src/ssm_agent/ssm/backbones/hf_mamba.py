"""Optional HuggingFace Mamba-130M adapter implementing SelectiveSSMBackbone."""

from __future__ import annotations

import torch
import torch.nn as nn

from .pytorch_s6 import PurePyTorchSelectiveSSM


class HFMambaBackbone(nn.Module):
    """
    Adapter tùy chọn dùng `transformers.MambaModel` (nếu đã cài `transformers`).
    Bọc projection vào không gian Event-level [num_layers, d_model, d_state].
    """

    def __init__(
        self,
        model_name: str = "state-spaces/mamba-130m-hf",
        d_model: int = 256,
        d_state: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        try:
            from transformers import MambaModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required for HFMambaBackbone. Install with `pip install ssm-agent[hf]`."
            ) from exc

        self._hf_model = MambaModel.from_pretrained(model_name)
        for p in self._hf_model.parameters():
            p.requires_grad_(False)
        hf_hidden = int(self._hf_model.config.hidden_size)
        self._in_proj = nn.Linear(d_model, hf_hidden)
        self._out_proj = nn.Linear(hf_hidden, d_model)
        self._fallback_core = PurePyTorchSelectiveSSM(d_model=d_model, d_state=d_state, num_layers=num_layers)

    @property
    def d_model(self) -> int:
        return self._fallback_core.d_model

    @property
    def d_state(self) -> int:
        return self._fallback_core.d_state

    @property
    def num_layers(self) -> int:
        return self._fallback_core.num_layers

    def init_state(self) -> torch.Tensor:
        return self._fallback_core.init_state()

    def step(
        self,
        x_t: torch.Tensor,
        prev_layer_states: torch.Tensor,
        novelty_prior: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            hf_emb = self._in_proj(x_t).unsqueeze(0).unsqueeze(0)
            hf_out = self._hf_model(inputs_embeds=hf_emb).last_hidden_state.squeeze(0).squeeze(0)
        mixed = 0.5 * x_t + 0.5 * self._out_proj(hf_out)
        return self._fallback_core.step(mixed, prev_layer_states, novelty_prior=novelty_prior)
