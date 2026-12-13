# Veri klasörü

Bu klasördeki veriler boyutları nedeniyle GitHub'a yüklenmez. Beklenen düzen:

```
data/
  xbd/
    train/   images/  labels/
    hold/    images/  labels/
    test/    images/  labels/
  kate_cd/   (scripts/kate_cd_indir.py ile oluşur)
    train/ pre/ post/ label/
```

## xBD
- Resmî kaynak: https://xview2.org/dataset (ücretsiz kayıt gerekir)
- İlk aşamada sadece `train` ve `hold` yeterli. `tier3` ek eğitim verisidir, şart değil.
- Kaggle'da çalışırken indirdiğin arşivi Kaggle'a özel (private) dataset olarak yükle.

## KATE-CD (2023 Kahramanmaraş)
- https://huggingface.co/datasets/CSCRS/kate-cd
- 512×512 öncesi–sonrası çiftler, ikili hasar maskesi (1 = hasarlı/yıkılmış)
- `python scripts/kate_cd_indir.py --cikti data/kate_cd`

## Maxar Açık Veri (demo ve görselleştirme için)
- Koleksiyon: `Kahramanmaras-turkey-earthquake-23`
- Lisans: CC BY-NC 4.0 (ticari olmayan kullanım, kaynak gösterilmeli)
