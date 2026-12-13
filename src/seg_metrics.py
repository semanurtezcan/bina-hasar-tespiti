"""Piksel düzeyinde xView2 tarzı ölçütler.

- Konumlandırma F1: bina / arka plan, tüm piksellerde.
- Hasar F1: GERÇEK bina piksellerinde, 4 sınıfın her biri için ayrı F1; bunların harmonik ortalaması.
- xView2 skoru = 0.3 × konumlandırma F1 + 0.7 × hasar harmonik F1.
"""
from __future__ import annotations

import numpy as np
import torch

from src.metrics import harmonik_ortalama, sinif_f1
from src.xbd import SINIF_ADLARI


class XView2Olcer:
    def __init__(self):
        self.konum = np.zeros((2, 2), np.int64)
        self.hasar = np.zeros((4, 4), np.int64)

    def guncelle(self, bina_tahmin, hasar_tahmin, bina_gercek, hasar_gercek):
        """Tüm girdiler (B,H,W) tensör. hasar_tahmin 0..4, hasar_gercek 0..4 / 255."""
        bt, bg = bina_tahmin.flatten().long().cpu(), bina_gercek.flatten().long().cpu()
        self.konum += torch.bincount(bg * 2 + bt, minlength=4).reshape(2, 2).numpy()

        ht, hg = hasar_tahmin.flatten().long().cpu(), hasar_gercek.flatten().long().cpu()
        m = (hg >= 1) & (hg <= 4)
        # bina olarak bulunamayan gerçek bina pikselleri hasarsız (0) sayılır; xView2 ile uyumlu
        ht = torch.where(ht[m] >= 1, ht[m] - 1, torch.zeros_like(ht[m]))
        hg = hg[m] - 1
        self.hasar += torch.bincount(hg * 4 + ht, minlength=16).reshape(4, 4).numpy()

    def sonuc(self) -> dict:
        tp = self.konum[1, 1]; fp = self.konum[0, 1]; fn = self.konum[1, 0]
        konum_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        f1 = sinif_f1(self.hasar)
        hasar_h = harmonik_ortalama(f1)
        return {
            "konum_f1": float(konum_f1),
            "hasar_f1_harmonik": hasar_h,
            "xview2_skoru": float(0.3 * konum_f1 + 0.7 * hasar_h),
            "sinif_f1": {ad: round(float(v), 4) for ad, v in zip(SINIF_ADLARI, f1)},
            "hasar_karisiklik": self.hasar.tolist(),
        }


def ikili_olcutler(tahmin: np.ndarray, gercek: np.ndarray) -> dict:
    """İkili hasar haritası (KATE-CD) için kesinlik, duyarlılık, F1, IoU."""
    t, g = tahmin.astype(bool), gercek.astype(bool)
    tp = int((t & g).sum()); fp = int((t & ~g).sum()); fn = int((~t & g).sum())
    kes = tp / max(tp + fp, 1); duy = tp / max(tp + fn, 1)
    return {"kesinlik": kes, "duyarlilik": duy,
            "f1": 2 * kes * duy / max(kes + duy, 1e-9), "iou": tp / max(tp + fp + fn, 1),
            "tp": tp, "fp": fp, "fn": fn}
