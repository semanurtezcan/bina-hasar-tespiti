"""Eğitilmiş Siamese U-Net'i 2023 Kahramanmaraş depremi (KATE-CD) üzerinde değerlendirir.

KATE-CD etiketleri ikilidir (1 = hasarlı/yıkılmış bina pikseli). Modelin 4 sınıflı çıktısı
ikiliye indirgenir: ağır hasarlı (3) ve yıkılmış (4) → hasarlı.
--az-hasar-dahil verilirse az hasarlı (2) da hasarlı sayılır.

Kullanım:
    python scripts/kate_cd_indir.py --cikti data/kate_cd
    python -m src.eval_kate --model sonuclar/siam_r34_focal/en_iyi_model.pth \
        --kate data/kate_cd/test --cikti sonuclar/kate_sifir_atis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.seg_data import normalize
from src.seg_metrics import ikili_olcutler
from src.seg_model import SiameseUNet

RENK = np.array([[0, 0, 0], [76, 175, 80], [255, 193, 7], [255, 112, 67], [198, 40, 40]], np.uint8)


def kate_ciftleri(kok: Path):
    for pre in sorted((kok / "pre").glob("*.png")):
        post, etiket = kok / "post" / pre.name, kok / "label" / pre.name
        if post.exists() and etiket.exists():
            yield pre.name, pre, post, etiket


def oku(yol):
    return cv2.cvtColor(cv2.imread(str(yol), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def gorsel_kaydet(yol, pre, post, gercek, tahmin_harita):
    """Öncesi | sonrası | gerçek hasar (kırmızı) | model tahmini (renkli sınıflar)."""
    g = post.copy(); g[gercek > 0] = (0.5 * g[gercek > 0] + [127, 0, 0]).astype(np.uint8)
    t = post.copy(); m = tahmin_harita > 0
    t[m] = (0.5 * t[m] + 0.5 * RENK[tahmin_harita[m]]).astype(np.uint8)
    cv2.imwrite(str(yol), cv2.cvtColor(np.hstack([pre, post, g, t]), cv2.COLOR_RGB2BGR))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kate", required=True, help="pre/ post/ label/ klasörlerini içeren KATE-CD bölümü")
    ap.add_argument("--kodlayici", default="resnet34")
    ap.add_argument("--esik", type=float, default=0.5)
    ap.add_argument("--az-hasar-dahil", action="store_true")
    ap.add_argument("--gorsel", type=int, default=20, help="kaç örnek görsel kaydedilsin")
    ap.add_argument("--cikti", default="sonuclar/kate_degerlendirme")
    a = ap.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseUNet(a.kodlayici, agirliklar=None).to(cihaz).eval()
    model.load_state_dict(torch.load(a.model, map_location=cihaz))
    cikti = Path(a.cikti); (cikti / "gorseller").mkdir(parents=True, exist_ok=True)
    hasarli = (2, 3, 4) if a.az_hasar_dahil else (3, 4)

    T, G, sayac = [], [], 0
    for ad, p_pre, p_post, p_et in kate_ciftleri(Path(a.kate)):
        pre, post = oku(p_pre), oku(p_post)
        gercek = cv2.imread(str(p_et), cv2.IMREAD_GRAYSCALE) > 0
        x1, x2 = normalize(pre)[None].to(cihaz), normalize(post)[None].to(cihaz)
        _, harita = model.tahmin(x1, x2, a.esik)
        harita = harita[0].cpu().numpy().astype(np.uint8)
        T.append(np.isin(harita, hasarli)); G.append(gercek)
        if sayac < a.gorsel:
            gorsel_kaydet(cikti / "gorseller" / ad, pre, post, gercek, harita)
        sayac += 1

    if not T:
        raise SystemExit(f"{a.kate} içinde pre/post/label çifti bulunamadı")
    r = ikili_olcutler(np.stack(T), np.stack(G))
    r.update(goruntu_sayisi=sayac, hasarli_siniflar=list(hasarli), model=a.model)
    print(f"{sayac} görüntü | F1={r['f1']:.4f}  IoU={r['iou']:.4f}  "
          f"kesinlik={r['kesinlik']:.4f}  duyarlılık={r['duyarlilik']:.4f}")
    with open(cikti / "sonuc.json", "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"Sonuçlar ve örnek görseller → {cikti}")


if __name__ == "__main__":
    main()
