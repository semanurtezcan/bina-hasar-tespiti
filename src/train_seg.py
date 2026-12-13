"""2. aşama: Siamese U-Net eğitimi (bina konumlandırma + 4 sınıflı hasar).

Kullanım (Kaggle):
    python -m src.train_seg --egitim /kaggle/input/xbd/train --dogrulama /kaggle/input/xbd/hold \
        --kodlayici resnet34 --kayip focal --epok 20 --batch 8 --cikti sonuclar/siam_r34_focal

Kayıp = konum kaybı (BCE + Dice) + hasar kaybı (yalnızca gerçek bina piksellerinde).
En iyi model xView2 skoruna göre kaydedilir.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.losses import FocalLoss, ters_frekans_agirliklari
from src.seg_data import XbdKaroVeriSeti, hasar_sinif_alanlari
from src.seg_metrics import XView2Olcer
from src.seg_model import SiameseUNet
from src.xbd import ornekleri_listele


def dice_kaybi(logit, hedef, eps=1.0):
    p = torch.sigmoid(logit)
    kesisim = (p * hedef).sum((1, 2))
    return (1 - (2 * kesisim + eps) / (p.sum((1, 2)) + hedef.sum((1, 2)) + eps)).mean()


class HasarKaybi(nn.Module):
    """Hasar kaybı sadece gerçek bina piksellerinde hesaplanır (arka plan ve etiketsiz hariç)."""

    def __init__(self, tur: str, alanlar: np.ndarray):
        super().__init__()
        w = ters_frekans_agirliklari(alanlar) if tur in ("wce", "focal") else None
        self.fn = FocalLoss(2.0, w) if tur == "focal" else nn.CrossEntropyLoss(weight=w)

    def forward(self, logit, hasar):
        maske = (hasar >= 1) & (hasar <= 4)
        if maske.sum() == 0:
            return logit.sum() * 0.0
        logit = logit.permute(0, 2, 3, 1)[maske]          # (N, 4)
        return self.fn(logit, hasar[maske] - 1)


@torch.no_grad()
def degerlendir(model, dl, cihaz, amp):
    model.eval()
    olcer = XView2Olcer()
    for pre, post, bina, hasar in dl:
        with torch.autocast(device_type=cihaz.type, enabled=amp):
            b, h = model.tahmin(pre.to(cihaz), post.to(cihaz))
        olcer.guncelle(b, h, bina, hasar)
    return olcer.sonuc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", required=True, help="xBD bölümü (images/ labels/ içeren klasör)")
    ap.add_argument("--dogrulama", default=None, help="verilmezse eğitimden %10 görüntü ayrılır")
    ap.add_argument("--afetler", nargs="*", default=None)
    ap.add_argument("--kodlayici", default="resnet34")
    ap.add_argument("--agirliksiz", action="store_true", help="ImageNet ağırlığı indirme (test için)")
    ap.add_argument("--kayip", default="focal", choices=["ce", "wce", "focal"])
    ap.add_argument("--konum-katsayi", type=float, default=1.0)
    ap.add_argument("--epok", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--karo", type=int, default=512)
    ap.add_argument("--tekrar", type=int, default=2, help="epok başına görüntü başına rastgele karo")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--devam", default=None, help="önceki checkpoint'ten devam (.pth)")
    ap.add_argument("--cikti", default="sonuclar/siamese")
    a = ap.parse_args()

    random.seed(a.tohum); np.random.seed(a.tohum); torch.manual_seed(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cihaz.type == "cuda"
    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)

    egit_o = ornekleri_listele(a.egitim, a.afetler)
    if a.dogrulama:
        val_o = ornekleri_listele(a.dogrulama, a.afetler)
    else:
        random.Random(a.tohum).shuffle(egit_o)
        n = max(1, len(egit_o) // 10)
        val_o, egit_o = egit_o[:n], egit_o[n:]
    alanlar = hasar_sinif_alanlari(egit_o)
    print(f"Cihaz: {cihaz} | eğitim {len(egit_o)} görüntü, doğrulama {len(val_o)} görüntü")
    print(f"Hasar sınıfı alanları (piksel): {alanlar.astype(int).tolist()}")

    egit_dl = DataLoader(XbdKaroVeriSeti(egit_o, a.karo, True, a.tekrar), a.batch, shuffle=True,
                         num_workers=a.isci, pin_memory=cihaz.type == "cuda", drop_last=True)
    val_dl = DataLoader(XbdKaroVeriSeti(val_o, a.karo, False), a.batch, shuffle=False,
                        num_workers=a.isci, pin_memory=cihaz.type == "cuda")

    model = SiameseUNet(a.kodlayici, None if a.agirliksiz else "imagenet").to(cihaz)
    if a.devam:
        model.load_state_dict(torch.load(a.devam, map_location=cihaz))
    hasar_fn = HasarKaybi(a.kayip, alanlar).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    zam = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epok * len(egit_dl),
                                              pct_start=0.1)
    olcek = torch.amp.GradScaler(enabled=amp)

    en_iyi, gecmis = -1.0, []
    for epok in range(1, a.epok + 1):
        model.train(); t0 = time.time(); toplam = 0.0
        for pre, post, bina, hasar in egit_dl:
            pre, post = pre.to(cihaz, non_blocking=True), post.to(cihaz, non_blocking=True)
            bina, hasar = bina.to(cihaz).float(), hasar.to(cihaz)
            with torch.autocast(device_type=cihaz.type, enabled=amp):
                k_logit, h_logit = model(pre, post)
            k_logit, h_logit = k_logit.float()[:, 0], h_logit.float()
            kayip = (a.konum_katsayi * (F.binary_cross_entropy_with_logits(k_logit, bina)
                                        + dice_kaybi(k_logit, bina))
                     + hasar_fn(h_logit, hasar))
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt); olcek.update(); zam.step()
            toplam += kayip.item()

        r = degerlendir(model, val_dl, cihaz, amp)
        r.update(epok=epok, egitim_kaybi=toplam / len(egit_dl))
        gecmis.append(r)
        print(f"Epok {epok}/{a.epok} kayıp={r['egitim_kaybi']:.4f} ({time.time() - t0:.0f} sn) | "
              f"konum F1={r['konum_f1']:.4f} hasar F1={r['hasar_f1_harmonik']:.4f} "
              f"xView2={r['xview2_skoru']:.4f}")
        print("   ", "  ".join(f"{k}={v:.3f}" for k, v in r["sinif_f1"].items()))
        torch.save(model.state_dict(), cikti / "son_model.pth")
        if r["xview2_skoru"] > en_iyi:
            en_iyi = r["xview2_skoru"]
            torch.save(model.state_dict(), cikti / "en_iyi_model.pth")
        with open(cikti / "gecmis.json", "w", encoding="utf-8") as f:
            json.dump({"ayarlar": vars(a), "gecmis": gecmis}, f, ensure_ascii=False, indent=2)
    print(f"Bitti. En iyi xView2 skoru: {en_iyi:.4f} → {cikti}")


if __name__ == "__main__":
    main()
