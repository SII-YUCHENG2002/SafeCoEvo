"""GuardVPO's reward-weighted clipped policy objective with KL regularization."""

from __future__ import annotations

import torch


def reward_for(target: int, action: int) -> float:
    if target not in (0, 1) or action not in (0, 1):
        raise ValueError("Expected binary action/target")
    return ((0.5, -0.5), (-1.5, 1.0))[target][action]


def draw_action(log_probs: torch.Tensor, seed: int) -> int:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return int(torch.multinomial(log_probs.detach().cpu().double().exp(), 1, generator=generator).item())


def objective(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    *,
    action: int,
    reward: float,
    weight: float,
    kl_coef: float,
    clip: float,
) -> dict[str, torch.Tensor]:
    if action not in (0, 1):
        raise ValueError("Expected binary action")
    dtype = torch.float64 if log_probs.dtype == torch.float64 else torch.float32
    log_probs = log_probs.to(dtype)
    old = old_log_probs.detach().to(device=log_probs.device, dtype=dtype)
    reference = ref_log_probs.detach().to(device=log_probs.device, dtype=dtype)
    ratio = (log_probs[action] - old[action]).exp()
    advantage = torch.as_tensor(reward, device=log_probs.device, dtype=dtype)
    policy = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    kl = (log_probs.exp() * (log_probs - reference)).sum()
    total = torch.as_tensor(weight, device=log_probs.device, dtype=dtype) * policy + kl_coef * kl
    return {"total": total, "policy": policy, "kl": kl, "ratio": ratio, "clipped": ((ratio - 1).abs() > clip).to(dtype)}
