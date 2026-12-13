"""xBD etiketlerinden bina ve hasar maskelerini PNG olarak üretir (2. aşama: U-Net / siamese model için).

Kullanım:
    python scripts/maske_uret.py --xbd data/xbd/train
Çıktı:
    data/xbd/train/masks/<ad>_bina.png   (0 = arka plan, 1 = bina)
    data/xbd/train/masks/<ad>_hasar.png  (0 = arka plan, 1-4 = hasarsız…yıkılmış, 255 = etiketsiz)
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.xbd import binalari_oku, maskeleri_uret, ornekleri_listele  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", required=True)
    a = ap.parse_args()

    hedef = Path(a.xbd) / "masks"
    hedef.mkdir(exist_ok=True)
    ornekler = ornekleri_listele(a.xbd)
    for o in ornekler:
        h, w = cv2.imread(str(o.post_goruntu), cv2.IMREAD_UNCHANGED).shape[:2]
        bina, hasar = maskeleri_uret(binalari_oku(o.post_etiket), (h, w))
        cv2.imwrite(str(hedef / f"{o.ad}_bina.png"), bina)
        cv2.imwrite(str(hedef / f"{o.ad}_hasar.png"), hasar)
    print(f"{len(ornekler)} görüntü için maske üretildi → {hedef}")


if __name__ == "__main__":
    main()
