"""Değerlendirme ölçütleri: sınıf bazlı F1, harmonik ortalama, karışıklık matrisi."""
from __future__ import annotations

import numpy as np

from src.xbd import SINIF_ADLARI


def karisiklik_matrisi(gercek, tahmin, n: int = 4) -> np.ndarray:
    m = np.zeros((n, n), np.int64)
    np.add.at(m, (np.asarray(gercek), np.asarray(tahmin)), 1)
    return m


def sinif_f1(m: np.ndarray) -> np.ndarray:
    tp = np.diag(m).astype(float)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    payda = 2 * tp + fp + fn
    return np.divide(2 * tp, payda, out=np.zeros_like(tp), where=payda > 0)


def harmonik_ortalama(f1: np.ndarray, eps: float = 1e-6) -> float:
    """xView2 hasar skoru: sınıf F1 değerlerinin harmonik ortalaması.

    Bir sınıf bile 0 ise sonuç 0'a çok yakın olur, yani zayıf sınıflar cezalandırılır.
    """
    return float(len(f1) / np.sum(1.0 / (f1 + eps)))


def rapor(gercek, tahmin) -> dict:
    m = karisiklik_matrisi(gercek, tahmin)
    f1 = sinif_f1(m)
    return {
        "dogruluk": float(np.trace(m) / max(m.sum(), 1)),
        "sinif_f1": {ad: round(float(v), 4) for ad, v in zip(SINIF_ADLARI, f1)},
        "makro_f1": float(f1.mean()),
        "hasar_f1_harmonik": harmonik_ortalama(f1),
        "karisiklik": m.tolist(),
    }


def yazdir(r: dict) -> None:
    print(f"  doğruluk={r['dogruluk']:.4f}  makro F1={r['makro_f1']:.4f}  "
          f"harmonik F1={r['hasar_f1_harmonik']:.4f}")
    for ad, v in r["sinif_f1"].items():
        print(f"    {ad:<13} F1={v:.4f}")
