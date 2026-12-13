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
  seg_data.py        2. aşama: 512×512 karo veri seti (öncesi, sonrası, bina ve hasar maskesi)
  seg_model.py       2. aşama: Siamese U-Net (ortak kodlayıcı, konum + hasar kafaları)
  seg_metrics.py     xView2 skoru (0.3 × konum F1 + 0.7 × hasar harmonik F1), ikili ölçütler
  train_seg.py       Siamese U-Net eğitimi
  eval_kate.py       2023 Kahramanmaraş (KATE-CD) üzerinde değerlendirme
scripts/
  xbd_istatistik.py  sınıf dağılımı ve grafiği
  maske_uret.py      bina/hasar maskelerini PNG olarak üretme (2. aşama)
  kate_cd_indir.py   Kahramanmaraş test verisini indirme
notebooks/
  00_xbd_indir.ipynb                 xBD'yi Kaggle'a indirip açar (bir kez, repo kodu gerektirmez)
  01_veri_kesfi_ve_baseline.ipynb    görselleştirme + temel model deneyleri
  02_siamese_ve_kahramanmaras.ipynb  Siamese U-Net eğitimi + Kahramanmaraş sıfır atış testi
data/                veriler (GitHub'a yüklenmez, bkz. data/README.md)
docs/                grafikler, rapor ekleri
```

## Hızlı başlangıç (Kaggle)
1. https://xview2.org adresinde ücretsiz hesap aç.
2. Kaggle'da `notebooks/00_xbd_indir.ipynb` içeriğiyle bir defter aç (*File → Import Notebook*), Accelerator **None**, Internet **On**.
   xView2 indirme sayfasından **Challenge training set** ve **Challenge holdout set** bağlantılarını kopyalayıp yapıştır,
   hemen **Save Version → Save & Run All** de. Veri `xbd-indir` defterinin çıktısı olarak kalıcı saklanır.
3. 01 ve 02 defterlerini içe aktar, **Add Input → Your Work → Notebook Output** ile `xbd-indir` çıktısını ekle.
4. Ayarlar: **GPU** açık, **Internet** açık. Hücreleri sırayla çalıştır; veri yolları otomatik bulunur.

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
- [x] xBD'yi Kaggle'a indir (train + hold)
- [ ] Sınıf dağılımını çıkar (`docs/sinif_dagilimi.png`)
- [ ] Temel model: ResNet-18 + çapraz entropi
- [ ] Temel model: focal loss / ağırlıklı CE / aşırı örnekleme karşılaştırması
- [ ] Sonuçları ara rapora ekle

### 2. Dönem (Bahar)
- [x] Siamese U-Net kodu (bina konumlandırma + 4 sınıflı hasar), xView2 skoru
- [x] KATE-CD değerlendirme kodu (4 sınıf → ikili: ağır hasarlı + yıkılmış = hasarlı)
- [ ] Siamese U-Net'i xBD üzerinde eğit (Kaggle GPU)
- [ ] KATE-CD üzerinde sıfır atış (zero-shot) test
- [ ] KATE-CD'nin küçük bir kısmıyla ince ayar, tekrar test
- [ ] Grad-CAM ile hata analizi
- [ ] Streamlit/Gradio web demosu
- [ ] Bildiri ve bitirme tezi

## Veri kaynakları
- **xBD** – Gupta vd., 2019. https://xview2.org
- **KATE-CD** – Musaoğlu vd., 2025, *J. Appl. Remote Sens.* 19(4). https://huggingface.co/datasets/CSCRS/kate-cd
- **Maxar Açık Veri Programı** – Kahramanmaraş 2023 koleksiyonu, CC BY-NC 4.0
