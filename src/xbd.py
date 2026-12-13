"""xBD veri setini okuma yardımcıları.

xBD klasör yapısı (ör. train/):
    images/<afet>_<no>_pre_disaster.png
    images/<afet>_<no>_post_disaster.png
    labels/<afet>_<no>_pre_disaster.json
    labels/<afet>_<no>_post_disaster.json

Hasar etiketleri yalnızca *_post_disaster.json dosyalarında, her binanın
"properties.subtype" alanında bulunur. Bina çokgenleri piksel koordinatında
"wkt" alanında WKT formatında verilir.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from shapely import wkt as shapely_wkt

# xBD Ortak Hasar Ölçeği → sınıf numarası
HASAR_SINIFLARI = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}
SINIF_ADLARI = ["hasarsız", "az hasarlı", "ağır hasarlı", "yıkılmış"]
ETIKETSIZ = 255  # "un-classified" binalar eğitimde yok sayılır


@dataclass
class Bina:
    uid: str
    sinif: int          # 0-3 ya da 255 (etiketsiz)
    cokgen: object      # shapely Polygon (piksel koordinatı)


@dataclass
class Ornek:
    ad: str             # ör. "mexico-earthquake_00000001"
    afet: str           # ör. "mexico-earthquake"
    pre_goruntu: Path
    post_goruntu: Path
    post_etiket: Path


def ornekleri_listele(kok: str | Path, afetler: list[str] | None = None) -> list[Ornek]:
    """Bir xBD bölümündeki (train/test/hold/tier3) tüm öncesi–sonrası çiftlerini listeler.

    afetler verilirse sadece o afetlere ait örnekler döner (ör. ["mexico-earthquake"]).
    """
    kok = Path(kok)
    ornekler = []
    for etiket in sorted((kok / "labels").glob("*_post_disaster.json")):
        ad = etiket.name.replace("_post_disaster.json", "")
        afet = ad.rsplit("_", 1)[0]
        if afetler and afet not in afetler:
            continue
        pre = kok / "images" / f"{ad}_pre_disaster.png"
        post = kok / "images" / f"{ad}_post_disaster.png"
        if pre.exists() and post.exists():
            ornekler.append(Ornek(ad, afet, pre, post, etiket))
    return ornekler


def binalari_oku(post_etiket: str | Path) -> list[Bina]:
    """Afet sonrası etiket dosyasındaki binaları ve hasar sınıflarını okur."""
    with open(post_etiket, encoding="utf-8") as f:
        veri = json.load(f)
    binalar = []
    for ozellik in veri["features"]["xy"]:
        prop = ozellik.get("properties", {})
        if prop.get("feature_type", "building") != "building":
            continue
        sinif = HASAR_SINIFLARI.get(prop.get("subtype", ""), ETIKETSIZ)
        try:
            cokgen = shapely_wkt.loads(ozellik["wkt"])
        except Exception:
            continue
        if cokgen.is_empty:
            continue
        binalar.append(Bina(prop.get("uid", ""), sinif, cokgen))
    return binalar


def goruntu_oku(yol: str | Path) -> np.ndarray:
    """PNG görüntüyü RGB uint8 olarak okur (H, W, 3)."""
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(yol)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _cokgen_ciz(maske: np.ndarray, cokgen, deger: int) -> None:
    parcalar = getattr(cokgen, "geoms", [cokgen])
    for p in parcalar:
        noktalar = np.round(np.asarray(p.exterior.coords)).astype(np.int32)
        cv2.fillPoly(maske, [noktalar], int(deger))


def maskeleri_uret(binalar: list[Bina], boyut=(1024, 1024)) -> tuple[np.ndarray, np.ndarray]:
    """Bina maskesi (0/1) ve hasar maskesi (0=arka plan, 1-4=hasar sınıfı+1, 255=etiketsiz) üretir.

    Hasar maskesinde arka plan 0 olduğundan sınıflar 1 kaydırılır:
    1=hasarsız, 2=az, 3=ağır, 4=yıkılmış. Bu, xView2 yarışmasındaki düzenle aynıdır.
    """
    h, w = boyut
    bina_maskesi = np.zeros((h, w), np.uint8)
    hasar_maskesi = np.zeros((h, w), np.uint8)
    for b in binalar:
        _cokgen_ciz(bina_maskesi, b.cokgen, 1)
        _cokgen_ciz(hasar_maskesi, b.cokgen, ETIKETSIZ if b.sinif == ETIKETSIZ else b.sinif + 1)
    return bina_maskesi, hasar_maskesi


def ikili_hasar(sinif: int) -> int:
    """4 sınıfı Türkiye testi için ikiliye indirger: ağır hasarlı/yıkılmış → 1, diğerleri → 0.

    KATE-CD etiketleri ikili olduğundan Türkiye değerlendirmesinde bu eşleme kullanılır.
    """
    return int(sinif in (2, 3))
