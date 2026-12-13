"""Temel model: 6 kanallı (öncesi + sonrası) girdi alan ResNet sınıflandırıcı."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


def resnet_6kanal(derinlik: int = 18, n_sinif: int = 4, onegitimli: bool = True) -> nn.Module:
    agirlik = None
    if onegitimli:
        agirlik = {18: "IMAGENET1K_V1", 34: "IMAGENET1K_V1", 50: "IMAGENET1K_V2"}[derinlik]
    model = getattr(torchvision.models, f"resnet{derinlik}")(weights=agirlik)

    # İlk katmanı 3 kanaldan 6 kanala genişlet. Ön eğitimli ağırlıklar iki kopya
    # hâlinde yerleştirilip yarıya bölünür; böylece başlangıçta öncesi ve sonrası
    # görüntüler eşit katkı yapar.
    eski = model.conv1
    yeni = nn.Conv2d(6, eski.out_channels, kernel_size=eski.kernel_size,
                     stride=eski.stride, padding=eski.padding, bias=False)
    with torch.no_grad():
        yeni.weight.copy_(torch.cat([eski.weight, eski.weight], dim=1) / 2)
    model.conv1 = yeni

    model.fc = nn.Linear(model.fc.in_features, n_sinif)
    return model
