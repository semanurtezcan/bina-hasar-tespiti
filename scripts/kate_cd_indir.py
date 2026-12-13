"""KATE-CD (2023 Kahramanmaraş depremi, değişim tespiti) veri setini Hugging Face'ten indirir
ve PNG dosyaları olarak kaydeder.

KATE-CD: 512×512 öncesi–sonrası görüntü çiftleri + ikili hasar maskesi
(1 = hasarlı/yıkılmış bina, 0 = diğer). Görüntüler Maxar Açık Veri ve Airbus Pléiades kaynaklı.
Kaynak: https://huggingface.co/datasets/CSCRS/kate-cd

Kullanım:
    pip install datasets
    python scripts/kate_cd_indir.py --cikti data/kate_cd
"""
import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="data/kate_cd")
    a = ap.parse_args()

    ds = load_dataset("CSCRS/kate-cd")
    print(ds)
    for bolum, veri in ds.items():
        kok = Path(a.cikti) / bolum
        for alt in ("pre", "post", "label"):
            (kok / alt).mkdir(parents=True, exist_ok=True)
        for i, ornek in enumerate(veri):
            ad = f"{i:04d}.png"
            ornek["pre_image"].convert("RGB").save(kok / "pre" / ad)
            ornek["post_image"].convert("RGB").save(kok / "post" / ad)
            etiket = np.array(ornek["label"])
            if etiket.ndim == 3:
                etiket = etiket[..., 0]
            from PIL import Image
            Image.fromarray(((etiket > 0) * 255).astype(np.uint8)).save(kok / "label" / ad)
        print(f"{bolum}: {len(veri)} çift kaydedildi → {kok}")


if __name__ == "__main__":
    main()
