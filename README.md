# Ankara — Gölbaşı İlçesi GIS ve Makine Öğrenmesi Tabanlı Arazi Değerleme Karar Destek Sistemi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Web%20GIS-Streamlit%20%2B%20Leaflet-red)
![CRS](https://img.shields.io/badge/CRS-EPSG%3A32636-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> **CME434 Final Project — Ankara Gölbaşı Arazi Değerleme DSS**
> Karabük Üniversitesi · Bilgisayar Mühendisliği Bölümü · CME434 / CPE419
> **Danışman:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
> **Öğrenciler:** İrem Sena Bayizit (2210213066)
                  Zehra Gül Büyükarslan (2210213033)
> ⚠️ **Yasal uyarı:** Bu uygulama yalnızca akademik karar destek amaçlıdır, resmi gayrimenkul
> ekspertiz raporu yerine geçmez.

---

## İçindekiler
1. [Özet](#özet)
2. [Veri durumu (sentetik demo)](#veri-durumu-sentetik-demo)
3. [Mimari](#mimari)
4. [Proje yapısı](#proje-yapısı)
5. [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
6. [8 aşamalı iş akışı](#8-aşamalı-iş-akışı)
7. [Demo sonuçları](#demo-sonuçları)
8. [Web GIS DSS modülleri](#web-gis-dss-modülleri)
9. [Gerçek veriye geçiş](#gerçek-veriye-geçiş)
10. [GitHub ve Zenodo yayını](#github-ve-zenodo-yayını)
11. [Sınırlılıklar ve geliştirme önerileri](#sınırlılıklar-ve-geliştirme-önerileri)

---

## Özet

Gölbaşı (Ankara) ilçesindeki satılık arsa ilanlarının birim değerini (`unit_tl_m2` = TL/m²)
ilan özellikleri, Sentinel-2/SRTM uzaktan algılama göstergeleri ve GIS erişilebilirlik
ölçütleriyle tahmin eden; mekansal otokorelasyonu test eden; **Spatial Block Cross-Validation**
ile dürüst doğrulanmış Random Forest / XGBoost / LightGBM modelleri kuran; SHAP ile
açıklayan; ilçe genelinde **30 m çözünürlüklü değer haritası** üreten ve bunları
**tamamen yerel çalışan** bir Streamlit + Leaflet web karar destek sistemine bağlayan uçtan
uca bir GeoAI projesidir.

| Parametre | Değer |
|---|---|
| Çalışma alanı | Ankara — Gölbaşı İlçesi (~1,1 milyon adet 30 m hücre) |
| Projeksiyon | WGS 84 / UTM Zone 36N (`EPSG:32636`, metre) |
| Coğrafi referans | WGS 84 (`EPSG:4326`) |
| Hedef değişken | `unit_tl_m2 = fiyat_tl / alan_m2` |
| Öznitelik sayısı | 16 ham öznitelik → 18 model sütunu (3 grup) |
| Modeller | Random Forest, XGBoost, LightGBM |
| Doğrulama | Spatial Block CV (3 km blok, 5 kat) + karşılaştırma için rastgele K-Fold |

## Veri durumu (sentetik demo)

Depodaki varsayılan veri **tamamen sentetiktir** ve internet/GEE erişimi olmadan
tekrarlanabilir şekilde üretilir (`seed = 42`):

* **350 “Satılık Arsa” ilanı** — yerleşim odakları (Gölbaşı merkez, İncek, Kızılcaşar,
  Karşıyaka, Taşpınar, Bezirhane …) etrafında kümelenen konumlar; imar, KAKS, gabari, alan ve
  tapu durumu konuma bağlı olarak üretilir. Birim fiyat; erişilebilirlik, göl manzarası,
  yapılaşma, eğim, imar hakları ve tapu durumuna bağlı hedonik bir log-doğrusal süreç +
  mekansal olarak otokorelasyonlu gizil “mahalle” etkisi + gürültü ile türetilir
  (2026 Ankara fiyat düzeyine kabaca kalibre edilmiştir).
* **NDVI / NDBI / MNDWI / yükseklik / eğim** rasterleri fiziksel olarak tutarlı sentetik
  yüzeylerdir. Gerçek Sentinel-2/SRTM katmanları için `src/gee_export.py` hazırdır.
* **Referans coğrafya** (ilçe sınırı, Mogan & Eymir gölleri, ana yollar, üniversite ve
  hastaneler) `src/config.py` içinde **yaklaşık** koordinatlarla tanımlıdır;
  `--use-osm` ile OpenStreetMap geometrileri kullanılabilir.

Sonuçlar bu nedenle **yöntemin gösterimi** içindir; gerçek piyasa değeri değildir.
Web arayüzü demo modunu kenar çubuğunda açıkça belirtir.

## Mimari

```mermaid
flowchart LR
    subgraph HAZIRLIK["Veri hazırlama (çevrimdışı / isteğe bağlı çevrimiçi)"]
        L[İlan CSV / simülasyon] --> DP[src/data_prep.py]
        GEE[(Google Earth Engine<br/>Sentinel-2 + SRTM)] -.->|gee_export.py| DP
        OSM[(OpenStreetMap)] -.->|--use-osm| DP
    end
    DP --> R[/data/rasters/*.tif<br/>data/vectors/*.gpkg/]
    DP --> VP[/value_points.gpkg<br/>regression_dataset.csv/]
    VP --> SA[spatial_analysis.py<br/>Moran's I · LISA]
    VP --> ML[train_ml.py<br/>RF · XGB · LGBM<br/>Spatial Block CV · SHAP]
    ML --> M[/models/*.joblib<br/>registry.json/]
    M --> PG[predict_grid.py<br/>30 m grid]
    R --> PG
    PG --> LV[/land_value_raster.tif<br/>price_index_raster.tif/]
    R & VP & M & LV --> APP[app.py — Streamlit + Leaflet DSS<br/>YALNIZCA yerel dosyalar]
```

**Standalone backend kuralı:** `app.py` çalışma anında GEE, Google Maps veya başka bir harici
API'ye **istek atmaz**. Tıklanan noktanın öznitelikleri yerel GeoTIFF'lerden örneklenir,
uzaklıklar yerel GeoPackage katmanlarından KD-ağacı ile hesaplanır; tahmin yerel model
dosyasıyla yapılır. OpenStreetMap karo altlığı yalnızca görseldir ve kenar çubuğundaki
**“Çevrimdışı mod”** ile kapatılır (bu durumda yerel Sentinel-2 RGB GeoTIFF altlık olur).
`.streamlit/config.toml` Streamlit kullanım istatistiklerini de kapatır.

## Proje yapısı

```
golbasi-parcel-valuation/
├── data/                          # value_points.gpkg, regression_dataset.csv, GeoTIFF'ler
│   ├── raw/                       # ham ilanlar (URL içerir — .gitignore)
│   ├── uploads/                   # web arayüzünden yüklenen veri (.gitignore)
│   ├── rasters/                   # ndvi, ndbi, mndwi, elevation, slope, dist_*.tif, s2_rgb.tif
│   ├── vectors/reference_layers.gpkg
│   ├── overlays/                  # web haritası PNG katmanları + overlays.json
│   ├── value_points.{gpkg,shp,csv}
│   ├── regression_dataset.csv
│   ├── lisa_clusters.gpkg
│   ├── land_value_raster.tif      # 30 m TL/m² tahmin haritası
│   ├── price_index_raster.tif     # Gölbaşı medyanı = 100
│   ├── price_index_grid_1km.geojson
│   └── listing_template.csv       # gerçek veri girişi / yeniden eğitim şablonu
├── models/                        # random_forest / xgboost / lightgbm / best_model .joblib
├── reports/                       # metrik tabloları, JSON istatistikler, figures/*.png
├── src/
│   ├── config.py                  # yollar, CRS, künye, referans coğrafya, öznitelik listeleri
│   ├── data_prep.py               # AŞAMA 1-3: veri hazırlama, GEE/OSM, uzaklık hesapları
│   ├── gee_export.py              # GEE Sentinel-2 RGB/indeks + SRTM dışa aktarımı
│   ├── reference_layers.py        # sınır, göller, yollar, POI (config veya OSM)
│   ├── features.py                # ortak öznitelik çıkarımı (nokta / tıklama / grid)
│   ├── raster_utils.py            # GeoTIFF G/Ç, hizalama, web overlay üretimi
│   ├── spatial_analysis.py        # AŞAMA 4: Moran's I ve LISA
│   ├── model_utils.py             # Spatial Block CV, metrikler, adil fiyat, sürüm kaydı
│   ├── train_ml.py                # AŞAMA 5: ML eğitimi, Spatial Block CV, SHAP
│   └── predict_grid.py            # AŞAMA 6: grid tahmin haritası
├── app.py                         # AŞAMA 7: Streamlit Web GIS DSS
├── run_pipeline.py                # Aşama 1→6 tek komut
├── data_dictionary.md             # veri sözlüğü
├── requirements.txt
├── CITATION.cff · .zenodo.json · LICENSE
├── .gitignore                     # ham ilan URL ve kişisel veriler depoya EKLENMEZ
└── README.md
```

## Kurulum ve çalıştırma

Python 3.10+ (3.12 ile test edildi).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py      # Aşama 1→6 (~1 dk): veri, Moran/LISA, ML, SHAP, 30 m harita
streamlit run app.py        # Web DSS → http://localhost:8501
```

Aşamalar tek tek de çalıştırılabilir:

```bash
python src/data_prep.py --n-listings 350
python src/spatial_analysis.py --k 8 --permutations 999
python src/train_ml.py --block-size 3000 --folds 5
python src/predict_grid.py --imar Konut --kaks 1.0 --gabari 9.5 --alan 500
```

## 8 aşamalı iş akışı

| Aşama | Modül | Çıktılar |
|---|---|---|
| **1–2** İlan verisi ve koordinat katmanı | `data_prep.py` | `data/raw/ilanlar_raw.csv` (gizli), `value_points.gpkg/.shp/.csv` |
| **2.3** GEE Sentinel-2 RGB (< %20 bulut) | `gee_export.py` | `s2_rgb.tif`, `reports/figures/s2_rgb_preview.png` |
| **3** Öznitelik mühendisliği (16 öznitelik) | `data_prep.py`, `features.py` | Grup A (5) + Grup B (5) + Grup C (6) |
| **4** Regresyon veri seti, Moran's I, LISA | `data_prep.py`, `spatial_analysis.py` | `regression_dataset.csv`, `data_dictionary.md`, `lisa_clusters.gpkg`, `spatial_autocorrelation.json` |
| **5** ML + Spatial Block CV + SHAP | `train_ml.py`, `model_utils.py` | `models/*.joblib`, `model_comparison.{csv,md}`, SHAP grafikleri |
| **6** 30 m grid değer haritası | `predict_grid.py` | `land_value_raster.tif`, `price_index_raster.tif`, `price_index_grid_1km.geojson` |
| **7** Web GIS DSS | `app.py` | 6 modüllü Streamlit uygulaması |
| **8** GitHub & Zenodo | bu README, `CITATION.cff`, `.zenodo.json`, `.gitignore` | DOI rozeti |

**Spatial Block CV:** Noktalar 3 km × 3 km kare bloklara atanır; bloklar karıştırılarak nokta
sayısı dengelenecek şekilde 5 kata dağıtılır. Bir bloktaki tüm noktalar aynı katta
kaldığından test noktalarının yakın komşuları eğitimde yer almaz; rastgele bölmedeki
mekansal sızıntı (iyimser skor) engellenir.

## Demo sonuçları

_(Sentetik veri, `seed = 42`; `python run_pipeline.py` ile birebir yeniden üretilir.)_

**Mekansal otokorelasyon** — KNN (k = 8), 999 permütasyon, n = 349

| Değişken | Moran's I | z (permütasyon) | p |
|---|---|---|---|
| `unit_tl_m2` | 0,533 | 21,68 | 0,001 |
| `log(unit_tl_m2)` | 0,493 | 19,04 | 0,001 |

LISA (α = 0,05): **66 HH sıcak nokta** (Gölbaşı merkez, İncek), **62 LL soğuk nokta**
(güney kırsal), 13 HL ve 15 LH mekansal aykırı, 193 anlamsız.

**Model karşılaştırması** (TL/m², katlar dışı tahminler)

| Model | Spatial CV R² | Spatial CV RMSE | Spatial CV MAE | Spatial CV MAPE | Rastgele CV R² | Rastgele CV RMSE |
|---|---|---|---|---|---|---|
| **LightGBM** | **0,885** | **2.647** | 1.129 | %15,8 | 0,943 | 1.869 |
| XGBoost | 0,869 | 2.819 | 1.189 | %16,2 | 0,940 | 1.918 |
| Random Forest | 0,834 | 3.177 | 1.457 | %19,5 | 0,921 | 2.193 |

Rastgele K-Fold tüm modellerde R²'yi ~0,06–0,09 **olduğundan iyi** gösterir; bu fark mekansal
sızıntının büyüklüğüdür ve Spatial Block CV kullanımının gerekçesidir. En iyi modelin
artıklarında Moran's I = 0,362 (p = 0,001) kalmaktadır (bkz. geliştirme önerileri).

**SHAP — en etkili 10 öznitelik (LightGBM):** KAKS/emsal, imar: Bağ/Bahçe, hastaneye
uzaklık, göl kıyısına uzaklık, Kızılay'a uzaklık, imar: Konut, hisseli tapu, Gölbaşı
merkezine uzaklık, yükseklik, NDBI.

**30 m grid:** 1.101.228 hücre; standart Konut parseli için medyan **5.548 TL/m²**
(P5–P95: 3.956 – 10.825 TL/m²).

| | |
|---|---|
| ![LISA](reports/figures/lisa_clusters_map.png) | ![Değer haritası](reports/figures/land_value_map.png) |
| ![SHAP](reports/figures/shap_summary_top10.png) | ![Spatial CV](reports/figures/spatial_cv_blocks.png) |

## Web GIS DSS modülleri

| # | Modül | İşlev |
|---|---|---|
| 1 | 🗺️ **Değer Haritası & Fiyat Kontrolü** | Haritada tıklanan noktada öznitelikler yerel katmanlardan çıkarılır, aktif model TL/m² ve toplam parsel değerini tahmin eder; konum fiyat indeksi ve tipik model hatası gösterilir. İlan fiyatı girilirse **±%15** kuralıyla `Underpriced (Fırsat)` / `Fair Price (Adil)` / `Overpriced (Pahalı)` etiketi basılır. |
| 2 | 🔎 **Arama & Filtreleme** | Bütçe, parsel alanı, imar, KAKS, tapu ve fiyat durumuna göre canlı süzme; birim değer veya fırsat/pahalı renklendirmesi; CSV indirme. |
| 3 | 🧪 **Senaryo Analizi (What-If)** | Emsal artışı, imar değişikliği, gabari, yeni metro (Kızılay erişim mesafesi kısalması), yeni yol, park (NDVI↑/NDBI↓), yeni hastane kaydırıcıları; toplam ve kaldıraç başına etki; bölgesel (tüm ilanlar) etki özeti. |
| 4 | 📈 **Fiyat İndeksi Haritası** | Gölbaşı medyanı = 100; 30 m raster veya 1 km grid; sınıflara göre alan payı. |
| 5 | 🔁 **Modeli Yeniden Eğit** | CSV/GeoJSON/GPKG yükle → doğrulama → öznitelik çıkarımı → Spatial Block CV → yeni sürüm (`v002`, `v003` …), önceki aktif sürüme göre R²/RMSE/MAPE değişimi, sürüm seçme ve grid haritasını yeniden üretme. |
| 6 | 📊 **Mekansal Analiz & Model Raporu** | Moran's I, interaktif LISA haritası, model karşılaştırması, SHAP ve tanı grafikleri. |

Her sayfada proje başlığı, öğrenci isimleri/numaraları, danışman ve yasal uyarı bulunur.

## Gerçek veriye geçiş

1. **İlanlar:** `data/listing_template.csv` biçiminde (`imar_durumu, alan_m2, fiyat_tl,
   kaks_emsal, gabari, tapu_durumu, latitude, longitude` zorunlu) en az 300 ilan toplayın.
   Veri toplarken ilan sitelerinin kullanım koşullarına uyun; dosyayı `data/raw/` altında
   tutun (depoya eklenmez).
   ```bash
   python run_pipeline.py --listings data/raw/ilanlarim.csv
   ```
2. **Sentinel-2 / SRTM (GEE):**
   ```bash
   pip install earthengine-api
   earthengine authenticate
   python run_pipeline.py --use-gee --gee-project <gcp-proje-id>
   # Büyük alan / indirme sınırı aşılırsa:
   python src/gee_export.py --project <id> --mode drive
   python run_pipeline.py --raster-dir <drive_dan_indirilen_klasor>
   ```
3. **OSM referans katmanları ve resmi sınır:**
   ```bash
   pip install osmnx
   python run_pipeline.py --use-osm                       # © OpenStreetMap katkıcıları (ODbL)
   python run_pipeline.py --boundary resmi_sinir.gpkg     # ör. HGM / TKGM idari sınırı
   ```

## GitHub ve Zenodo yayını

```bash
git init && git add . && git commit -m "CME434 Gölbaşı arazi değerleme DSS v1.0.0"
git remote add origin https://github.com/<kullanici>/golbasi-parcel-valuation.git
git push -u origin main
```

1. `git status` ile `data/raw/`, `data/uploads/`, `.venv/` dizinlerinin **eklenmediğini**
   doğrulayın.
2. [zenodo.org](https://zenodo.org) → GitHub ile giriş → *GitHub* sekmesinde depoyu etkinleştirin.
3. GitHub'da **Release** (ör. `v1.0.0`) oluşturun; Zenodo `.zenodo.json` meta verisiyle
   otomatik arşivler ve DOI atar.
4. README'nin başındaki `XXXXXXX` değerlerini Zenodo DOI numarasıyla, `CITATION.cff` ve
   `.zenodo.json` içindeki yazar alanlarını öğrenci bilgileriyle değiştirin.

### Atıf

```
<Öğrenci Adları> (2026). Ankara Gölbaşı GIS ve Makine Öğrenmesi Tabanlı Arazi Değerleme
Karar Destek Sistemi (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX
```

## Sınırlılıklar ve geliştirme önerileri

* Demo veri sentetiktir; gerçek ilan fiyatları satış fiyatı değildir ve zaman içinde
  enflasyonla değişir (tek referans tarihe deflate edilmelidir).
* Grid haritası tek bir “standart parsel” profiliyle üretilir; parsel bazlı değer için
  TKGM parsel geometrileri ve imar planı katmanı eklenebilir.
* Model artıklarında anlamlı otokorelasyon kalmaktadır → mekansal gecikme öznitelikleri
  (komşu medyan fiyatı), koordinat/rotasyonlu koordinat öznitelikleri veya GWR/MGWR
  ile hibrit modeller denenebilir.
* Uzaklıklar Öklid'dir; ağ (yol) üzerinden seyahat süresi daha gerçekçi erişilebilirlik verir.
* Ağaç tabanlı modeller eğitim aralığı dışına ekstrapolasyon yapmaz; uç What-If senaryoları
  doygunluğa ulaşır.

## Lisans

Kaynak kod MIT lisansı ile sunulmuştur (bkz. `LICENSE`). OSM kullanıldığında türetilen
vektör veriler ODbL kapsamındadır; Copernicus Sentinel-2 verisi serbest ve açık erişimlidir.
