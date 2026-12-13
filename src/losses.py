"""Sınıf dengesizliği için kayıp fonksiyonları."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ters_frekans_agirliklari(sayilar: np.ndarray) -> torch.Tensor:
    """Az görülen sınıfa daha büyük ağırlık: w_c ∝ 1 / sqrt(n_c), ortalaması 1 olacak şekilde."""
    w = 1.0 / np.sqrt(np.maximum(sayilar, 1))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Odak kaybı (Lin vd., 2017). Kolay örneklerin etkisini azaltır.

    gamma=0 olduğunda (ağırlıklı) çapraz entropiye eşittir.
    """

    def __init__(self, gamma: float = 2.0, agirlik: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("agirlik", agirlik if agirlik is not None else None)

    def forward(self, logit, hedef):
        log_p = F.log_softmax(logit, dim=1)
        ce = F.nll_loss(log_p, hedef, weight=self.agirlik, reduction="none")
        p_t = log_p.gather(1, hedef[:, None]).squeeze(1).exp()
        return ((1 - p_t) ** self.gamma * ce).mean()


def kayip_sec(ad: str, sayilar: np.ndarray) -> nn.Module:
    if ad == "ce":
        return nn.CrossEntropyLoss()
    if ad == "wce":
        return nn.CrossEntropyLoss(weight=ters_frekans_agirliklari(sayilar))
    if ad == "focal":
        return FocalLoss(gamma=2.0, agirlik=ters_frekans_agirliklari(sayilar))
    raise ValueError(f"Bilinmeyen kayıp: {ad}")
