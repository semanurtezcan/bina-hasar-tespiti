"""xBD'deki hasar sınıflarının dağılımını sayar ve grafiğini çizer.

Kullanım:
    python scripts/xbd_istatistik.py --xbd data/xbd/train --cikti docs/sinif_dagilimi.png
"""
import argparse
import collections
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.xbd import ETIKETSIZ, SINIF_ADLARI, binalari_oku, ornekleri_listele  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", required=True)
    ap.add_argument("--cikti", default="docs/sinif_dagilimi.png")
    a = ap.parse_args()

    toplam = collections.Counter()
    afet_bazli = collections.defaultdict(collections.Counter)
    ornekler = ornekleri_listele(a.xbd)
    for o in ornekler:
        for b in binalari_oku(o.post_etiket):
            ad = "etiketsiz" if b.sinif == ETIKETSIZ else SINIF_ADLARI[b.sinif]
            toplam[ad] += 1
            afet_bazli[o.afet][ad] += 1

    n = sum(toplam[s] for s in SINIF_ADLARI)
    print(f"{len(ornekler)} görüntü çifti, {n} etiketli bina (+{toplam['etiketsiz']} etiketsiz)\n")
    for s in SINIF_ADLARI:
        print(f"  {s:<13} {toplam[s]:>8}  (%{100 * toplam[s] / max(n, 1):.1f})")
    print("\nAfet bazında:")
    for afet, c in sorted(afet_bazli.items()):
        print(f"  {afet:<28} " + "  ".join(f"{s}={c[s]}" for s in SINIF_ADLARI))

    renkler = ["#4caf50", "#ffc107", "#ff7043", "#c62828"]
    fig, ax = plt.subplots(figsize=(7, 4))
    degerler = [toplam[s] for s in SINIF_ADLARI]
    cubuk = ax.bar(SINIF_ADLARI, degerler, color=renkler)
    for c, v in zip(cubuk, degerler):
        ax.text(c.get_x() + c.get_width() / 2, v, f"%{100 * v / max(n, 1):.1f}", ha="center", va="bottom")
    ax.set_ylabel("Bina sayısı")
    ax.set_title("xBD hasar sınıfı dağılımı")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.cikti, dpi=150)
    print(f"\nGrafik kaydedildi → {a.cikti}")


if __name__ == "__main__":
    main()
