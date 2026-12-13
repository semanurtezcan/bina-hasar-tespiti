"""Bina parçalarını PyTorch'a veren Dataset sınıfı.

Öncesi ve sonrası parçalar kanal boyunca birleştirilir → 6 kanallı girdi.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# ImageNet ortalama/std (ön eğitimli ResNet ile uyum için), 6 kanala tekrarlanır
_ORT = np.array([0.485, 0.456, 0.406] * 2, np.float32)
_STD = np.array([0.229, 0.224, 0.225] * 2, np.float32)


def csv_oku(klasor: str | Path, afetler: list[str] | None = None) -> list[dict]:
    with open(Path(klasor) / "parcalar.csv", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if afetler:
        satirlar = [s for s in satirlar if s["afet"] in afetler]
    for s in satirlar:
        s["sinif"] = int(s["sinif"])
    return satirlar


class BinaParcaVeriSeti(Dataset):
    def __init__(self, klasor: str | Path, satirlar: list[dict], artirma: bool = False):
        self.klasor = Path(klasor) / "parcalar"
        self.satirlar = satirlar
        self.artirma = artirma

    def __len__(self):
        return len(self.satirlar)

    def __getitem__(self, i):
        s = self.satirlar[i]
        veri = np.load(self.klasor / s["dosya"])
        x = np.concatenate([veri["pre"], veri["post"]], axis=2)  # H, W, 6

        if self.artirma:  # öncesi ve sonrasına AYNI dönüşüm uygulanır
            if random.random() < 0.5:
                x = x[:, ::-1]
            if random.random() < 0.5:
                x = x[::-1]
            x = np.rot90(x, random.randint(0, 3))

        x = (x.astype(np.float32) / 255.0 - _ORT) / _STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        return x, s["sinif"]


def sinif_sayilari(satirlar: list[dict], n_sinif: int = 4) -> np.ndarray:
    return np.bincount([s["sinif"] for s in satirlar], minlength=n_sinif)
