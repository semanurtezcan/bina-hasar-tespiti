# Uydu Görüntülerinden Deprem Sonrası Bina Hasar Tespiti

**Bitirme Projesi – Bandırma Onyedi Eylül Üniversitesi, Bilgisayar Mühendisliği**
Sema Nur Tezcan (2211502051) · 2026–2027

Afet öncesi ve sonrası uydu görüntülerinden, derin öğrenme ile her binanın hasar seviyesini
(hasarsız / az hasarlı / ağır hasarlı / yıkılmış) otomatik olarak belirleyen bir sistem.
Model **xBD** veri setiyle eğitilir, **2023 Kahramanmaraş depremi** görüntülerinde (KATE-CD) test edilir.

## Araştırma sorusu
xBD ile eğitilen iki zamanlı (öncesi–sonrası) modeller 2023 Kahramanmaraş depremine aktarıldığında,
sınıf dengesizliğine yönelik kayıp fonksiyonları ve az sayıda yerel etiketle ince ayar, özellikle
*ağır hasarlı* ve *yıkılmış* sınıflarındaki başarımı nasıl etkiler?

## Klasör yapısı
```
src/
  xbd.py             xBD etiketlerini okuma, bina/hasar maskesi üretme
  patches.py         her binayı öncesi/sonrası görüntüden kesme (baseline için)
  dataset.py         PyTorch Dataset (6 kanallı girdi)
  model.py           6 kanallı ResNet sınıflandırıcı
  losses.py          ağırlıklı çapraz entropi, focal loss
  metrics.py         sınıf bazlı F1, harmonik ortalama, karışıklık matrisi
  train_baseline.py  temel modelin eğitimi
scripts/
  xbd_istatistik.py  sınıf dağılımı ve grafiği
  maske_uret.py      bina/hasar maskelerini PNG olarak üretme (2. aşama)
  kate_cd_indir.py   Kahramanmaraş test verisini indirme
notebooks/
  01_veri_kesfi_ve_baseline.ipynb   Kaggle'da çalıştırılacak ilk defter
data/                veriler (GitHub'a yüklenmez, bkz. data/README.md)
docs/                grafikler, rapor ekleri
```

## Hızlı başlangıç (Kaggle)
1. xBD'yi https://xview2.org/dataset adresinden indir ve Kaggle'a **private dataset** olarak yükle.
2. Kaggle'da yeni bir notebook aç, `notebooks/01_veri_kesfi_ve_baseline.ipynb` dosyasını içe aktar.
3. Ayarlar: **GPU** açık, **Internet** açık. Repo private olduğundan GitHub token'ını Kaggle *Secrets*'a `GITHUB_TOKEN` adıyla ekle (ayrıntılar defterin ilk hücresinde).
4. Veri yolunu kendi dataset adına göre düzelt.
5. Hücreleri sırayla çalıştır.

Yerelde komut satırından:
```bash
pip install -r requirements.txt
python scripts/xbd_istatistik.py --xbd data/xbd/train
python -m src.patches --xbd data/xbd/train --cikti data/parcalar_train
python -m src.train_baseline --egitim data/parcalar_train --kayip focal --epok 10
```

## Yol haritası

### 1. Dönem (Güz)
- [x] Literatür taraması ve proje raporu
- [x] Proje iskeleti, veri okuma ve temel model kodu
- [ ] xBD'yi indir, sınıf dağılımını çıkar (`docs/sinif_dagilimi.png`)
- [ ] Temel model: ResNet-18 + çapraz entropi
- [ ] Temel model: focal loss / ağırlıklı CE / aşırı örnekleme karşılaştırması
- [ ] Sonuçları ara rapora ekle

### 2. Dönem (Bahar)
- [ ] U-Net ile bina konumlandırma (segmentation-models-pytorch)
- [ ] Siamese U-Net ile piksel düzeyinde hasar sınıflandırması
- [ ] KATE-CD üzerinde sıfır atış (zero-shot) test
- [ ] KATE-CD'nin küçük bir kısmıyla ince ayar, tekrar test
- [ ] Grad-CAM ile hata analizi
- [ ] Streamlit/Gradio web demosu
- [ ] Bildiri ve bitirme tezi

## Veri kaynakları
- **xBD** – Gupta vd., 2019. https://xview2.org
- **KATE-CD** – Musaoğlu vd., 2025, *J. Appl. Remote Sens.* 19(4). https://huggingface.co/datasets/CSCRS/kate-cd
- **Maxar Açık Veri Programı** – Kahramanmaraş 2023 koleksiyonu, CC BY-NC 4.0
