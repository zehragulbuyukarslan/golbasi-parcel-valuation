# Veri Sözlüğü — Ankara Gölbaşı Arazi Değerleme DSS

Bu belge projede üretilen tüm veri katmanlarının sütunlarını, birimlerini, kaynaklarını ve
hesaplama yöntemlerini açıklar.

| Genel parametre | Değer |
|---|---|
| Çalışma alanı | Ankara — Gölbaşı İlçesi |
| Projeksiyon (analiz) | WGS 84 / UTM Zone 36N — `EPSG:32636` (metre) |
| Coğrafi referans | WGS 84 — `EPSG:4326` |
| Raster çözünürlüğü | 30 m (ilçe sınırı + 1,5 km tampon) |
| Hedef değişken | `unit_tl_m2` = `fiyat_tl` / `alan_m2` (TL/m²) |
| Model hedefi | `log(unit_tl_m2)` — tahminler TL/m² ölçeğine geri dönüştürülür |

> ⚠️ **Demo veri uyarısı:** Depodaki varsayılan veri seti `src/data_prep.py` ile üretilmiş
> **sentetik** ilanlardan ve **sentetik** uzaktan algılama rasterlerinden oluşur
> (`data/dataset_meta.json` → `"listing_source": "synthetic"`). Referans coğrafya
> (ilçe sınırı, göller, yollar, POI'ler) `src/config.py` içinde **yaklaşık** koordinatlarla
> tanımlanmıştır. Gerçek veriye geçiş için README'deki “Gerçek veriye geçiş” bölümüne bakın.

---

## 1. Ham ilan verisi — `data/raw/ilanlar_raw.csv`

> 🔒 Bu dosya ilan URL'lerini ve ilan numaralarını içerir; `.gitignore` ile **depo dışında
> tutulur**. Yayınlanan çıktılarda bu alanlar yer almaz.

| Sütun | Tip | Birim | Açıklama |
|---|---|---|---|
| `ilan_no` | int | — | İlan portalındaki ilan numarası (kaynak izi — yayımlanmaz) |
| `ilan_tarihi` | tarih (YYYY-MM-DD) | — | İlanın yayın tarihi |
| `url` | metin | — | İlan bağlantısı (kaynak izi — yayımlanmaz). Sentetik veride `*.example` alan adı |
| `imar_durumu` | kategori | — | `Konut`, `Ticari`, `Bağ/Bahçe` |
| `alan_m2` | float | m² | Parsel yüzölçümü |
| `fiyat_tl` | float | TL | İlan toplam satış fiyatı |
| `kaks_emsal` | float | oran | Kat Alanı Katsayısı (emsal). Bağ/Bahçe için tipik 0,05–0,10 |
| `gabari` | float | m | İzin verilen azami bina yüksekliği |
| `tapu_durumu` | kategori | — | `Müstakil` (tam parsel) veya `Hisseli` |
| `latitude` | float | derece | Enlem (WGS 84) |
| `longitude` | float | derece | Boylam (WGS 84) |
| `unit_tl_m2` | float | TL/m² | Birim fiyat = `fiyat_tl / alan_m2` (**bağımlı değişken**) |

Şablon: `data/listing_template.csv` (aynı sütunlar, örnek iki satır).

## 2. Değer noktaları — `data/value_points.{gpkg,shp,csv}`

Temizlenmiş ilanlar + tüm öznitelikler. GeoPackage katmanı: `value_points` (EPSG:32636).
URL ve ilan numarası yerine anonim `point_id` kullanılır.

| Sütun | Shapefile adı | Tip | Birim | Açıklama |
|---|---|---|---|---|
| `point_id` | `point_id` | metin | — | Anonim nokta kimliği (`GB0001` …) |
| `ilan_tarihi` | `ilan_tarih` | tarih | — | İlan tarihi |
| `imar_durumu` | `imar_durum` | kategori | — | Konut / Ticari / Bağ/Bahçe |
| `alan_m2` | `alan_m2` | float | m² | Parsel alanı |
| `fiyat_tl` | `fiyat_tl` | float | TL | Toplam fiyat |
| `unit_tl_m2` | `unit_tl_m2` | float | TL/m² | **Hedef değişken** |
| `kaks_emsal` | `kaks_emsal` | float | oran | KAKS / emsal |
| `gabari` | `gabari` | float | m | Gabari |
| `tapu_durumu` | `tapu_durum` | kategori | — | Müstakil / Hisseli |
| `latitude`, `longitude` | aynı | float | derece | WGS 84 koordinatları |
| `x_utm`, `y_utm` | aynı | float | m | UTM 36N koordinatları |
| Grup B ve Grup C öznitelikleri | bkz. §4 | float | — | Aşağıdaki öznitelik tablosu |

Shapefile 10 karakter alan adı sınırı nedeniyle uzaklık sütunları kısaltılır:
`d_kizilay`, `d_center`, `d_mainroad`, `d_lake`, `d_univ`, `d_hospital`.

## 3. Regresyon veri seti — `data/regression_dataset.csv`

Model eğitimine doğrudan giren tablo (18 model özniteliği + hedef).

| Sütun | Açıklama |
|---|---|
| `point_id`, `x_utm`, `y_utm`, `latitude`, `longitude` | Kimlik ve konum (Spatial Block CV blokları `x_utm`/`y_utm` ile oluşturulur) |
| `imar_durumu`, `tapu_durumu` | Ham kategorik değerler (bilgi amaçlı) |
| 18 model özniteliği | §4'teki tablo |
| `unit_tl_m2` | Hedef (TL/m²) |
| `log_unit_tl_m2` | `ln(unit_tl_m2)` — modelin eğitildiği ölçek |

## 4. Model öznitelikleri (18 sütun, 3 grup, 16 ham öznitelik)

### Grup A — İlan özellikleri

| Öznitelik | Kaynak sütun | Kodlama | Birim | Açıklama |
|---|---|---|---|---|
| `alan_m2` | `alan_m2` | sayısal | m² | Parsel alanı (büyük parsellerde birim fiyat düşer) |
| `kaks_emsal` | `kaks_emsal` | sayısal | oran | Yapılaşma hakkı; değerin en güçlü belirleyicisi |
| `gabari` | `gabari` | sayısal | m | Azami yükseklik |
| `tapu_hisseli` | `tapu_durumu` | 1 = Hisseli, 0 = Müstakil | — | Hisseli tapu iskontosu |
| `imar_konut` | `imar_durumu` | one-hot (0/1) | — | Konut imarlı |
| `imar_ticari` | `imar_durumu` | one-hot (0/1) | — | Ticari imarlı |
| `imar_bag_bahce` | `imar_durumu` | one-hot (0/1) | — | Bağ/Bahçe (tarım) |

### Grup B — Uzaktan algılama (GeoTIFF, `data/rasters/`)

| Öznitelik | Dosya | Birim / aralık | Gerçek veri kaynağı (GEE) | Hesaplama |
|---|---|---|---|---|
| `ndvi` | `ndvi.tif` | −1 … 1 | `COPERNICUS/S2_SR_HARMONIZED` | (B8 − B4) / (B8 + B4) — bitki örtüsü |
| `ndbi` | `ndbi.tif` | −1 … 1 | Sentinel-2 SR | (B11 − B8) / (B11 + B8) — yapılaşma yoğunluğu |
| `mndwi` | `mndwi.tif` | −1 … 1 | Sentinel-2 SR | (B3 − B11) / (B3 + B11) — su (Mogan & Eymir etkisi) |
| `elevation` | `elevation.tif` | m | `USGS/SRTMGL1_003` | SRTM 30 m yükseklik |
| `slope` | `slope.tif` | derece | SRTM | `ee.Terrain.slope` (yerel: merkezi fark gradyanı) |

Sentinel-2 kompoziti: son 12 ay, sahne bulutluluğu `CLOUDY_PIXEL_PERCENTAGE < 20`,
SCL sınıfları 3/8/9/10/11 (gölge, bulut, sirrus, kar) maskeli **medyan** kompozit, ilçe
sınırına kırpılmış, 30 m / EPSG:32636'ya yeniden örneklenmiş. Noktalara **en yakın hücre**
değeri atanır. Görselleştirme için `s2_rgb.tif` (B4-B3-B2) üretilir.

### Grup C — GIS & erişilebilirlik (metre)

Tümü UTM 36N'de Öklid uzaklığıdır. Vektör katmanlar `data/vectors/reference_layers.gpkg`
içindedir; çizgi ve poligon sınırları 10 m aralıklarla noktalara bölünüp KD-ağacı ile
sorgulanır (hata ≤ 5 m). Aynı uzaklıklar 30 m grid için `data/rasters/dist_*.tif` olarak da
saklanır.

| Öznitelik | Referans katman (GPKG layer) | Açıklama |
|---|---|---|
| `dist_to_kizilay_m` | `kizilay` | Kızılay kent merkezine uzaklık |
| `dist_to_golbasi_center_m` | `golbasi_center` | Gölbaşı ilçe merkezine uzaklık |
| `dist_to_main_road_m` | `main_roads` | Konya Yolu (D-715), Çevre Yolu, Haymana ve Bala yolları, İncek Bulvarı |
| `dist_to_lake_m` | `lakes` | Mogan / Eymir göl kıyısına uzaklık (göl içi = 0) |
| `dist_to_university_m` | `universities` | Gazi / Ankara Üni. Gölbaşı yerleşkeleri |
| `dist_to_hospital_m` | `hospitals` | En yakın hastane |

## 5. Mekansal analiz çıktıları

| Dosya | İçerik |
|---|---|
| `data/lisa_clusters.gpkg` (layer `lisa_clusters`) | Değer noktaları + `lisa_I`, `lisa_z`, `lisa_p` (permütasyon p), `lisa_q` (1 HH, 2 LH, 3 LL, 4 HL), `lisa_cluster` (α = 0,05 ile anlamlı küme etiketi) |
| `reports/spatial_autocorrelation.json` | Global Moran's I (`I`, `expected_I`, `z_norm`, `p_norm`, `z_sim`, `p_sim`) — TL/m² ve log ölçek; KNN (k = 8) satır standartlaştırılmış ağırlıklar, 999 permütasyon |
| `reports/residual_morans_i.json` | En iyi modelin Spatial CV OOF log-artıkları için Global Moran's I |

## 6. Model çıktıları

| Dosya | İçerik |
|---|---|
| `models/random_forest.joblib`, `xgboost.joblib`, `lightgbm.joblib` | Tüm veriyle eğitilmiş model paketleri |
| `models/best_model.joblib` | Spatial CV RMSE'si en düşük model paketi |
| `models/registry.json`, `models/versions/` | Sürüm kaydı (yerel; web arayüzünden yeniden eğitimle büyür — `.gitignore`) |
| `reports/model_comparison.{csv,md}` | Spatial Block CV ve rastgele K-Fold metrikleri (R², RMSE, MAE, MAPE) |
| `reports/oof_predictions.csv` | `point_id`, gözlenen, OOF tahmin, oran, log-artık, adil fiyat etiketi, kat |
| `reports/shap_importance.csv` | Ortalama \|SHAP\| (log TL/m² ölçeğinde) öznitelik önemi |

Model paketi (`joblib`) anahtarları: `model`, `model_key`, `model_name`, `features`,
`target_transform` (`"log"`), `metrics`, `n_train`, `trained_at`, `block_size_m`, `n_folds`,
`reference_parcel`, `version`.

## 7. Grid / harita çıktıları

| Dosya | CRS | İçerik |
|---|---|---|
| `data/land_value_raster.tif` | EPSG:32636, 30 m | Tahmini TL/m² (nodata = −9999; ilçe dışı ve göller boş) |
| `data/price_index_raster.tif` | EPSG:32636, 30 m | Fiyat indeksi = değer / Gölbaşı medyanı × 100 |
| `data/price_index_grid_1km.geojson` | EPSG:4326 | 1 km hücreler: `median_tl_m2`, `price_index`, `n_cells_30m` |
| `data/overlays/*.png`, `overlays.json` | EPSG:3857 görüntü | Web haritası katmanları; sınırlar, sınıf kırılımları, renkler, model sürümü |

Grid hücrelerinde ilan özelliği bulunmadığından tüm hücrelere **standart parsel profili**
uygulanır (varsayılan: Konut, KAKS 1,00, gabari 9,5 m, 500 m², Müstakil — `config.REFERENCE_PARCEL`).
Harita böylece yalnızca **konumun** değere etkisini gösterir.

## 8. ±%15 Adil fiyat kuralı

`oran = ilan fiyatı / model tahmini`

| Koşul | Etiket |
|---|---|
| oran < 0,85 | **Underpriced (Fırsat)** |
| 0,85 ≤ oran ≤ 1,15 | **Fair Price (Adil)** |
| oran > 1,15 | **Overpriced (Pahalı)** |

## 9. Gerçek veri ile çalışırken notlar

* İlan fiyatları farklı tarihlerden geliyorsa tek bir referans tarihe (ör. TÜİK Konut Fiyat
  Endeksi ile) **deflate** edilmelidir; sentetik veri zaman trendi içermez.
* İlan fiyatı ≠ satış fiyatı; pazarlık payı nedeniyle sistematik yukarı yanlılık olabilir.
* Hisseli tapulu ilanlarda alan, hissenin değil parselin alanı olabilir — veri girişinde kontrol edin.
* Aykırı değer temizliği: imar sınıfı içinde log(TL/m²) için robust z-skoru (MAD) > 3,5 olan
  ilanlar çıkarılır (`data_prep.clean_listings`).
