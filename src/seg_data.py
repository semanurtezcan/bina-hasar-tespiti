"""2. aşama için veri seti: xBD görüntülerinden 512×512 karolar.

Her örnek şunları döndürür:
    pre   (3, K, K) float  – afet öncesi görüntü (normalize)
    post  (3, K, K) float  – afet sonrası görüntü (normalize)
    bina  (K, K)    long   – 0 = arka plan, 1 = bina
    hasar (K, K)    long   – 0 = arka plan, 1..4 = hasarsız..yıkılmış, 255 = etiketsiz

Maskeler önceden scripts/maske_uret.py ile üretildiyse (<kok>/masks/) oradan okunur,
yoksa etiket dosyasından anında üretilir.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.xbd import Ornek, binalari_oku, goruntu_oku, maskeleri_uret

ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def normalize(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - ORT) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def maskeleri_getir(o: Ornek, boyut) -> tuple[np.ndarray, np.ndarray]:
    mdir = o.post_etiket.parent.parent / "masks"
    b, h = mdir / f"{o.ad}_bina.png", mdir / f"{o.ad}_hasar.png"
    if b.exists() and h.exists():
        return cv2.imread(str(b), cv2.IMREAD_GRAYSCALE), cv2.imread(str(h), cv2.IMREAD_GRAYSCALE)
    return maskeleri_uret(binalari_oku(o.post_etiket), boyut)


class XbdKaroVeriSeti(Dataset):
    """egitim=True: her çağrıda rastgele karo + artırma.
    egitim=False: her görüntü sabit (karo_sayisi × karo_sayisi) parçaya bölünür."""

    def __init__(self, ornekler: list[Ornek], karo: int = 512, egitim: bool = True,
                 tekrar: int = 1):
        self.ornekler = ornekler
        self.karo = karo
        self.egitim = egitim
        self.tekrar = tekrar  # eğitimde her görüntüden epok başına kaç karo
        self.bolme = 1024 // karo

    def __len__(self):
        if self.egitim:
            return len(self.ornekler) * self.tekrar
        return len(self.ornekler) * self.bolme ** 2

    def __getitem__(self, i):
        if self.egitim:
            o = self.ornekler[i % len(self.ornekler)]
        else:
            o = self.ornekler[i // self.bolme ** 2]
        pre, post = goruntu_oku(o.pre_goruntu), goruntu_oku(o.post_goruntu)
        bina, hasar = maskeleri_getir(o, pre.shape[:2])

        H, W = pre.shape[:2]
        K = self.karo
        if self.egitim:
            y, x = random.randint(0, H - K), random.randint(0, W - K)
        else:
            j = i % self.bolme ** 2
            y, x = (j // self.bolme) * K, (j % self.bolme) * K
        sl = (slice(y, y + K), slice(x, x + K))
        pre, post, bina, hasar = pre[sl], post[sl], bina[sl], hasar[sl]

        if self.egitim:  # aynı geometrik dönüşüm hepsine
            if random.random() < 0.5:
                pre, post, bina, hasar = (a[:, ::-1] for a in (pre, post, bina, hasar))
            if random.random() < 0.5:
                pre, post, bina, hasar = (a[::-1] for a in (pre, post, bina, hasar))
            k = random.randint(0, 3)
            pre, post, bina, hasar = (np.rot90(a, k) for a in (pre, post, bina, hasar))
            # sadece afet sonrası görüntüde hafif parlaklık/kontrast değişimi
            if random.random() < 0.5:
                a, b = random.uniform(0.85, 1.15), random.uniform(-15, 15)
                post = np.clip(post.astype(np.float32) * a + b, 0, 255).astype(np.uint8)

        return (normalize(pre), normalize(post),
                torch.from_numpy(np.ascontiguousarray(bina)).long(),
                torch.from_numpy(np.ascontiguousarray(hasar)).long())


def hasar_sinif_alanlari(ornekler: list[Ornek]) -> np.ndarray:
    """Sınıf ağırlıkları için her hasar sınıfının toplam bina alanı (piksel)."""
    alan = np.zeros(4)
    for o in ornekler:
        for b in binalari_oku(o.post_etiket):
            if b.sinif < 4:
                alan[b.sinif] += b.cokgen.area
    return alan
