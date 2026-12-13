"""Temel (baseline) modelin eğitimi: bina parçalarından 4 sınıflı hasar sınıflandırması.

Kullanım (Kaggle/Colab):
    python -m src.train_baseline --egitim data/parcalar_train --dogrulama data/parcalar_hold \
        --model 18 --kayip focal --epok 10 --cikti sonuclar/r18_focal

--dogrulama verilmezse eğitim verisi GÖRÜNTÜ bazında %90/%10 bölünür
(aynı görüntüden binalar hem eğitimde hem doğrulamada olmasın diye).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import BinaParcaVeriSeti, csv_oku, sinif_sayilari
from src.losses import kayip_sec
from src.metrics import rapor, yazdir
from src.model import resnet_6kanal


def tohum_ayarla(t: int):
    random.seed(t); np.random.seed(t); torch.manual_seed(t)


def goruntu_bazli_bol(satirlar, oran=0.1, tohum=0):
    goruntuler = sorted({s["dosya"].rsplit("_", 1)[0] for s in satirlar})
    random.Random(tohum).shuffle(goruntuler)
    dogr = set(goruntuler[: max(1, int(len(goruntuler) * oran))])
    egit = [s for s in satirlar if s["dosya"].rsplit("_", 1)[0] not in dogr]
    val = [s for s in satirlar if s["dosya"].rsplit("_", 1)[0] in dogr]
    return egit, val


@torch.no_grad()
def degerlendir(model, yukleyici, cihaz):
    model.eval()
    gercek, tahmin = [], []
    for x, y in yukleyici:
        with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
            cikti = model(x.to(cihaz, non_blocking=True))
        tahmin.append(cikti.argmax(1).cpu())
        gercek.append(y)
    return rapor(torch.cat(gercek).numpy(), torch.cat(tahmin).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", required=True)
    ap.add_argument("--dogrulama", default=None)
    ap.add_argument("--afetler", nargs="*", default=None)
    ap.add_argument("--model", type=int, default=18, choices=[18, 34, 50])
    ap.add_argument("--kayip", default="ce", choices=["ce", "wce", "focal"])
    ap.add_argument("--asiri-ornekleme", action="store_true", help="az görülen sınıfları daha sık örnekle")
    ap.add_argument("--epok", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--onegitimsiz", action="store_true", help="ImageNet ağırlıklarını indirme (test için)")
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--cikti", default="sonuclar/baseline")
    a = ap.parse_args()

    tohum_ayarla(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)

    tum = csv_oku(a.egitim, a.afetler)
    if a.dogrulama:
        egit_s, val_s, val_klasor = tum, csv_oku(a.dogrulama, a.afetler), a.dogrulama
    else:
        (egit_s, val_s), val_klasor = goruntu_bazli_bol(tum, tohum=a.tohum), a.egitim

    sayilar = sinif_sayilari(egit_s)
    print(f"Cihaz: {cihaz} | eğitim: {len(egit_s)} bina, doğrulama: {len(val_s)} bina")
    print(f"Eğitim sınıf sayıları (hasarsız, az, ağır, yıkılmış): {sayilar.tolist()}")

    egit_ds = BinaParcaVeriSeti(a.egitim, egit_s, artirma=True)
    val_ds = BinaParcaVeriSeti(val_klasor, val_s, artirma=False)

    if a.asiri_ornekleme:
        w = 1.0 / np.sqrt(np.maximum(sayilar, 1))
        ornek_w = [w[s["sinif"]] for s in egit_s]
        ornekleyici = WeightedRandomSampler(ornek_w, num_samples=len(egit_s), replacement=True)
        egit_dl = DataLoader(egit_ds, a.batch, sampler=ornekleyici, num_workers=a.isci, pin_memory=cihaz.type == "cuda")
    else:
        egit_dl = DataLoader(egit_ds, a.batch, shuffle=True, num_workers=a.isci, pin_memory=cihaz.type == "cuda")
    val_dl = DataLoader(val_ds, a.batch * 2, shuffle=False, num_workers=a.isci, pin_memory=cihaz.type == "cuda")

    model = resnet_6kanal(a.model, onegitimli=not a.onegitimsiz).to(cihaz)
    kayip_fn = kayip_sec(a.kayip, sayilar).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epok * len(egit_dl))
    olcekleyici = torch.amp.GradScaler(enabled=cihaz.type == "cuda")

    en_iyi, gecmis = -1.0, []
    for epok in range(1, a.epok + 1):
        model.train(); t0 = time.time(); toplam = 0.0
        for x, y in egit_dl:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
                kayip = kayip_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(opt); olcekleyici.update(); zamanlayici.step()
            toplam += kayip.item() * len(y)

        r = degerlendir(model, val_dl, cihaz)
        r.update(epok=epok, egitim_kaybi=toplam / len(egit_ds))
        gecmis.append(r)
        print(f"Epok {epok}/{a.epok}  kayıp={r['egitim_kaybi']:.4f}  ({time.time() - t0:.0f} sn)")
        yazdir(r)
        # harmonik F1 başta sıkça 0 olur; eşitlikte makro F1 belirleyici olsun
        skor = r["hasar_f1_harmonik"] + 1e-3 * r["makro_f1"]
        if skor > en_iyi:
            en_iyi = skor
            torch.save(model.state_dict(), cikti / "en_iyi_model.pth")

    with open(cikti / "gecmis.json", "w", encoding="utf-8") as f:
        json.dump({"ayarlar": vars(a), "gecmis": gecmis}, f, ensure_ascii=False, indent=2)
    print(f"Bitti. En iyi skor (harmonik F1 + 0.001×makro F1): {en_iyi:.4f} → {cikti}")


if __name__ == "__main__":
    main()
