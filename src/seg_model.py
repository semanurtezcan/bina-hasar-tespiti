"""2. aşama modeli: Siamese U-Net.

- Ortak kodlayıcı (ResNet vb., ImageNet ön eğitimli) öncesi ve sonrası görüntüye AYRI AYRI
  uygulanır; ağırlıklar paylaşılır.
- Konumlandırma kafası: sadece afet ÖNCESİ özelliklerinden bina maskesi (1 kanal).
- Hasar kafası: öncesi ve sonrası özellikleri her seviyede birleştirilir (concat) →
  4 kanal (hasarsız, az, ağır, yıkılmış).
- Tahmin: bina olasılığı > 0.5 olan piksellerde hasar = argmax + 1, diğerleri 0.

Kodlayıcı segmentation-models-pytorch kütüphanesinden alınır; çözücü (decoder)
kütüphane sürümlerinden bağımsız olsun diye burada yazılmıştır.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Blok(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c1 = _conv(cin + cskip, cout)
        self.c2 = _conv(cout, cout)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.c2(self.c1(x))


class UNetCozucu(nn.Module):
    """Standart U-Net çözücüsü. kanallar: kodlayıcının out_channels listesi."""

    def __init__(self, kanallar, cozucu_kanallari=(256, 128, 64, 32, 16)):
        super().__init__()
        enc = list(kanallar)[1:][::-1]           # en derinden başla, giriş katmanını atla
        girdi = [enc[0]] + list(cozucu_kanallari[:-1])
        skip = enc[1:] + [0]
        self.bloklar = nn.ModuleList(_Blok(i, s, o) for i, s, o in zip(girdi, skip, cozucu_kanallari))
        self.cikis_kanali = cozucu_kanallari[-1]

    def forward(self, ozellikler):
        f = ozellikler[1:][::-1]
        x, skips = f[0], f[1:] + [None]
        for blok, s in zip(self.bloklar, skips):
            x = blok(x, s)
        return x


class SiameseUNet(nn.Module):
    def __init__(self, kodlayici: str = "resnet34", agirliklar: str | None = "imagenet",
                 n_hasar: int = 4):
        super().__init__()
        self.kodlayici = get_encoder(kodlayici, in_channels=3, depth=5, weights=agirliklar)
        k = self.kodlayici.out_channels
        self.konum_cozucu = UNetCozucu(k)
        self.hasar_cozucu = UNetCozucu([2 * c for c in k])
        self.konum_kafa = nn.Conv2d(self.konum_cozucu.cikis_kanali, 1, 1)
        self.hasar_kafa = nn.Conv2d(self.hasar_cozucu.cikis_kanali, n_hasar, 1)

    def forward(self, pre, post):
        f_pre = self.kodlayici(pre)
        f_post = self.kodlayici(post)
        konum = self.konum_kafa(self.konum_cozucu(f_pre))                    # (B,1,H,W)
        birlesik = [torch.cat([a, b], 1) for a, b in zip(f_pre, f_post)]
        hasar = self.hasar_kafa(self.hasar_cozucu(birlesik))                 # (B,4,H,W)
        return konum, hasar

    @torch.no_grad()
    def tahmin(self, pre, post, esik: float = 0.5):
        """Nihai harita: 0 = arka plan, 1..4 = hasar sınıfı."""
        konum, hasar = self(pre, post)
        bina = torch.sigmoid(konum[:, 0]) > esik
        return bina, (hasar.argmax(1) + 1) * bina
