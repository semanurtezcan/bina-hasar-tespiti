"""Her binayı öncesi ve sonrası görüntüden keserek temel (baseline) model için
küçük görüntü parçaları üretir.

Çıktı:
    <cikti>/parcalar/<ad>_<uid>.npz   → pre (H,W,3), post (H,W,3) uint8
    <cikti>/parcalar.csv              → dosya, afet, sinif, alan

Kullanım:
    python -m src.patches --xbd data/xbd/train --cikti data/parcalar_train --boyut 64
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.xbd import ETIKETSIZ, binalari_oku, goruntu_oku, ornekleri_listele


def bina_parcasi(img: np.ndarray, cokgen, boyut: int, kenar: float = 0.25) -> np.ndarray:
    """Binayı çevresinden biraz pay bırakarak kesip kare olarak yeniden boyutlandırır."""
    minx, miny, maxx, maxy = cokgen.bounds
    w, h = maxx - minx, maxy - miny
    kenar_px = max(w, h) * kenar + 4  # küçük binalarda da bağlam kalsın
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    yari = max(w, h) / 2 + kenar_px
    x0, y0 = int(np.floor(cx - yari)), int(np.floor(cy - yari))
    x1, y1 = int(np.ceil(cx + yari)), int(np.ceil(cy + yari))
    H, W = img.shape[:2]
    # görüntü dışına taşan kısım siyahla doldurulur
    parca = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        parca[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(parca, (boyut, boyut), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", required=True, help="xBD bölüm klasörü, ör. data/xbd/train")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--boyut", type=int, default=64)
    ap.add_argument("--min-alan", type=float, default=20.0, help="bundan küçük (piksel²) binaları atla")
    ap.add_argument("--afetler", nargs="*", default=None, help="sadece bu afetler (ör. mexico-earthquake)")
    a = ap.parse_args()

    cikti = Path(a.cikti)
    (cikti / "parcalar").mkdir(parents=True, exist_ok=True)
    ornekler = ornekleri_listele(a.xbd, a.afetler)
    print(f"{len(ornekler)} görüntü çifti bulundu")

    satirlar = []
    for i, o in enumerate(ornekler, 1):
        pre, post = goruntu_oku(o.pre_goruntu), goruntu_oku(o.post_goruntu)
        for j, b in enumerate(binalari_oku(o.post_etiket)):
            if b.sinif == ETIKETSIZ or b.cokgen.area < a.min_alan:
                continue
            dosya = f"{o.ad}_{j:04d}.npz"
            np.savez_compressed(cikti / "parcalar" / dosya,
                                pre=bina_parcasi(pre, b.cokgen, a.boyut),
                                post=bina_parcasi(post, b.cokgen, a.boyut))
            satirlar.append({"dosya": dosya, "afet": o.afet, "sinif": b.sinif,
                             "alan": round(b.cokgen.area, 1)})
        if i % 50 == 0:
            print(f"  {i}/{len(ornekler)} görüntü işlendi, {len(satirlar)} bina")

    with open(cikti / "parcalar.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=["dosya", "afet", "sinif", "alan"])
        yaz.writeheader()
        yaz.writerows(satirlar)
    print(f"Toplam {len(satirlar)} bina parçası kaydedildi → {cikti}")


if __name__ == "__main__":
    main()
