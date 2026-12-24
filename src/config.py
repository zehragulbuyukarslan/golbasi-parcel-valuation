"""
Proje genel yapılandırması.

Bu modül; dosya yollarını, koordinat referans sistemlerini, künye bilgilerini,
Gölbaşı için yaklaşık referans coğrafyayı (sınır, göller, yollar, POI'ler)
ve model öznitelik listelerini tek bir yerde toplar. Diğer tüm modüller
sabitleri buradan okur.

NOT: Aşağıdaki referans koordinatlar *yaklaşık* değerlerdir ve çevrimdışı
çalışabilmek için elle tanımlanmıştır. Gerçek OSM geometrileriyle değiştirmek
için:  python src/data_prep.py --use-osm
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Dizin yapısı
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # ham ilan verisi (URL içerir -> .gitignore)
UPLOAD_DIR = DATA_DIR / "uploads"       # web arayüzünden yüklenen veriler (.gitignore)
RASTER_DIR = DATA_DIR / "rasters"       # öznitelik GeoTIFF'leri (NDVI, eğim, uzaklıklar...)
GEE_RAW_DIR = RASTER_DIR / "gee_raw"    # GEE'den indirilen ham (hizalanmamış) GeoTIFF'ler
VECTOR_DIR = DATA_DIR / "vectors"       # referans vektör katmanları (GPKG)
OVERLAY_DIR = DATA_DIR / "overlays"     # web haritası için önceden üretilmiş PNG katmanlar
MODEL_DIR = ROOT_DIR / "models"
MODEL_VERSION_DIR = MODEL_DIR / "versions"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# ---------------------------------------------------------------------------
# Dosyalar
# ---------------------------------------------------------------------------
RAW_LISTINGS_CSV = RAW_DIR / "ilanlar_raw.csv"
LISTING_TEMPLATE_CSV = DATA_DIR / "listing_template.csv"
VALUE_POINTS_GPKG = DATA_DIR / "value_points.gpkg"
VALUE_POINTS_SHP = DATA_DIR / "value_points.shp"
VALUE_POINTS_CSV = DATA_DIR / "value_points.csv"
REGRESSION_CSV = DATA_DIR / "regression_dataset.csv"
DATASET_META_JSON = DATA_DIR / "dataset_meta.json"
LISA_GPKG = DATA_DIR / "lisa_clusters.gpkg"
REFERENCE_GPKG = VECTOR_DIR / "reference_layers.gpkg"
LAND_VALUE_TIF = DATA_DIR / "land_value_raster.tif"
PRICE_INDEX_TIF = DATA_DIR / "price_index_raster.tif"
PRICE_INDEX_GRID_GEOJSON = DATA_DIR / "price_index_grid_1km.geojson"
OVERLAY_META_JSON = OVERLAY_DIR / "overlays.json"
BEST_MODEL_FILE = MODEL_DIR / "best_model.joblib"
REGISTRY_JSON = MODEL_DIR / "registry.json"
MODEL_COMPARISON_CSV = REPORT_DIR / "model_comparison.csv"
OOF_PREDICTIONS_CSV = REPORT_DIR / "oof_predictions.csv"
SPATIAL_STATS_JSON = REPORT_DIR / "spatial_autocorrelation.json"

# ---------------------------------------------------------------------------
# Koordinat referans sistemleri
# ---------------------------------------------------------------------------
CRS_GEO = "EPSG:4326"    # WGS 84 (coğrafi)
CRS_UTM = "EPSG:32636"   # WGS 84 / UTM Zone 36N (metre) — tüm analizler
CRS_WEB = "EPSG:3857"    # Web Mercator — yalnızca web haritası görüntü katmanları

RASTER_RES_M = 30.0      # grid / raster çözünürlüğü (metre)
GRID_BUFFER_M = 1500.0   # ilçe sınırı çevresinde raster tamponu
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Künye (her sayfada gösterilir)
# ---------------------------------------------------------------------------
PROJECT_TITLE = "CME434 Final Project — Ankara Gölbaşı Arazi Değerleme DSS"
PROJECT_SUBTITLE = (
    "Ankara — Gölbaşı İlçesi GIS ve Makine Öğrenmesi Tabanlı "
    "Arazi Değerleme Karar Destek Sistemi"
)
INSTITUTION = "Karabük Üniversitesi — Bilgisayar Mühendisliği Bölümü — CME434 / CPE419"
ADVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
STUDENTS: list[tuple[str, str]] = [
    ("İrem Sena BAYİZİT", "2210213066"),
    ("Zehra Gül BÜYÜKARSLAN", "2210213008"),
]
DISCLAIMER = (
    "Bu uygulama yalnızca akademik karar destek amaçlıdır, "
    "resmi gayrimenkul ekspertiz raporu yerine geçmez."
)

# ---------------------------------------------------------------------------
# Yaklaşık referans coğrafya (lon, lat — WGS 84)
# ---------------------------------------------------------------------------
# Gölbaşı ilçe sınırı — sadeleştirilmiş, YAKLAŞIK poligon.
# Resmi sınır için --use-osm veya --boundary <dosya> kullanın.
DISTRICT_BOUNDARY_LONLAT = [
    (32.700, 39.872), (32.760, 39.868), (32.800, 39.866), (32.850, 39.858),
    (32.910, 39.848), (32.975, 39.825), (33.025, 39.775), (33.030, 39.700),
    (33.010, 39.630), (32.965, 39.565), (32.890, 39.522), (32.800, 39.522),
    (32.720, 39.560), (32.672, 39.640), (32.650, 39.720), (32.655, 39.790),
    (32.672, 39.835), (32.700, 39.872),
]

KIZILAY_LONLAT = (32.8541, 39.9208)          # Kızılay Meydanı
GOLBASI_CENTER_LONLAT = (32.8050, 39.7920)   # Gölbaşı ilçe merkezi (belediye çevresi)

LAKES_LONLAT = {
    "Mogan Gölü": [
        (32.795, 39.788), (32.803, 39.786), (32.808, 39.779), (32.809, 39.768),
        (32.806, 39.757), (32.800, 39.746), (32.792, 39.736), (32.784, 39.727),
        (32.776, 39.724), (32.773, 39.730), (32.777, 39.741), (32.782, 39.752),
        (32.785, 39.763), (32.787, 39.775), (32.790, 39.784), (32.795, 39.788),
    ],
    "Eymir Gölü": [
        (32.812, 39.836), (32.822, 39.832), (32.835, 39.822), (32.848, 39.810),
        (32.852, 39.803), (32.846, 39.801), (32.833, 39.812), (32.820, 39.823),
        (32.810, 39.832), (32.812, 39.836),
    ],
}

MAIN_ROADS_LONLAT = {
    "Konya Yolu (D-715)": [
        (32.8000, 39.9050), (32.7980, 39.8750), (32.8035, 39.8450), (32.8060, 39.8150),
        (32.8080, 39.7990), (32.8180, 39.7800), (32.8200, 39.7550), (32.8120, 39.7200),
        (32.7980, 39.6800), (32.7800, 39.6300), (32.7600, 39.5800), (32.7400, 39.5300),
    ],
    "Ankara Çevre Yolu (O-20)": [
        (32.660, 39.880), (32.720, 39.868), (32.770, 39.862), (32.800, 39.862),
        (32.840, 39.868), (32.880, 39.878), (32.920, 39.890),
    ],
    "Haymana Yolu": [
        (32.800, 39.880), (32.770, 39.850), (32.740, 39.820), (32.710, 39.780),
        (32.680, 39.730), (32.650, 39.680),
    ],
    "Gölbaşı–Bala Yolu": [
        (32.808, 39.799), (32.850, 39.790), (32.900, 39.770), (32.950, 39.745),
        (33.000, 39.720), (33.050, 39.700),
    ],
    "İncek Bulvarı": [
        (32.735, 39.838), (32.770, 39.840), (32.8035, 39.8450),
    ],
}

UNIVERSITIES_LONLAT = {
    "Gazi Üniversitesi Gölbaşı Yerleşkesi (yaklaşık)": (32.8210, 39.7800),
    "Ankara Üniversitesi Gölbaşı Yerleşkesi (yaklaşık)": (32.7940, 39.7990),
}

HOSPITALS_LONLAT = {
    "Gölbaşı Şehit Ahmet Özsoy Devlet Hastanesi (yaklaşık)": (32.8120, 39.7960),
    "Ankara Bilkent Şehir Hastanesi (yaklaşık)": (32.7560, 39.9100),
}

# Simülasyon için yerleşim odakları: (lon, lat, ağırlık, yayılım_m)
SETTLEMENTS = {
    "Gölbaşı Merkez": (32.812, 39.795, 0.28, 1400),
    "İncek": (32.735, 39.835, 0.16, 1300),
    "Kızılcaşar": (32.768, 39.840, 0.10, 900),
    "Karşıyaka": (32.835, 39.805, 0.07, 900),
    "Eymir Batısı Koridoru": (32.790, 39.818, 0.05, 900),
    "Taşpınar": (32.865, 39.760, 0.06, 1000),
    "Bezirhane": (32.805, 39.712, 0.06, 900),
    "Hacılar": (32.760, 39.700, 0.05, 900),
    "Ahiboz": (32.920, 39.705, 0.05, 900),
    "Tulumtaş": (32.930, 39.780, 0.04, 900),
    "Oyaca": (32.740, 39.620, 0.04, 900),
    "Güney Kırsal": (32.860, 39.580, 0.04, 1500),
}

# ---------------------------------------------------------------------------
# Öznitelikler
# ---------------------------------------------------------------------------
TARGET = "unit_tl_m2"
LOG_TARGET = "log_unit_tl_m2"

IMAR_CLASSES = ["Konut", "Ticari", "Bağ/Bahçe"]
TAPU_CLASSES = ["Müstakil", "Hisseli"]

REQUIRED_LISTING_COLUMNS = [
    "imar_durumu", "alan_m2", "fiyat_tl", "kaks_emsal", "gabari", "tapu_durumu",
    "latitude", "longitude",
]
RAW_LISTING_COLUMNS = [
    "ilan_no", "ilan_tarihi", "url", "imar_durumu", "alan_m2", "fiyat_tl",
    "kaks_emsal", "gabari", "tapu_durumu", "latitude", "longitude",
]

# Grup A — İlan özellikleri (ham)
LISTING_FEATURES = ["imar_durumu", "kaks_emsal", "gabari", "alan_m2", "tapu_durumu"]
# Grup B — Uzaktan algılama (GeoTIFF)
RS_FEATURES = ["ndvi", "ndbi", "mndwi", "elevation", "slope"]
# Grup C — GIS & erişilebilirlik (metre)
GIS_FEATURES = [
    "dist_to_kizilay_m",
    "dist_to_golbasi_center_m",
    "dist_to_main_road_m",
    "dist_to_lake_m",
    "dist_to_university_m",
    "dist_to_hospital_m",
]
# Model matrisi (kategorikler kodlanmış hâlde) — 18 sütun
ENCODED_LISTING_FEATURES = [
    "alan_m2", "kaks_emsal", "gabari", "tapu_hisseli",
    "imar_konut", "imar_ticari", "imar_bag_bahce",
]
MODEL_FEATURES = ENCODED_LISTING_FEATURES + RS_FEATURES + GIS_FEATURES

FEATURE_LABELS_TR = {
    "alan_m2": "Parsel alanı (m²)",
    "kaks_emsal": "KAKS / Emsal",
    "gabari": "Gabari (m)",
    "tapu_hisseli": "Hisseli tapu (1/0)",
    "imar_konut": "İmar: Konut",
    "imar_ticari": "İmar: Ticari",
    "imar_bag_bahce": "İmar: Bağ/Bahçe",
    "ndvi": "NDVI (bitki örtüsü)",
    "ndbi": "NDBI (yapılaşma)",
    "mndwi": "MNDWI (su)",
    "elevation": "Yükseklik (m)",
    "slope": "Eğim (°)",
    "dist_to_kizilay_m": "Kızılay'a uzaklık (m)",
    "dist_to_golbasi_center_m": "Gölbaşı merkezine uzaklık (m)",
    "dist_to_main_road_m": "Ana yola uzaklık (m)",
    "dist_to_lake_m": "Göl kıyısına uzaklık (m)",
    "dist_to_university_m": "Üniversiteye uzaklık (m)",
    "dist_to_hospital_m": "Hastaneye uzaklık (m)",
}

# Raster dosya adları (data/rasters/ altında)
RASTER_FILES = {name: f"{name}.tif" for name in RS_FEATURES + GIS_FEATURES}
RGB_RASTER_FILE = "s2_rgb.tif"

# ---------------------------------------------------------------------------
# Modelleme & DSS parametreleri
# ---------------------------------------------------------------------------
MODEL_KEYS = ["rf", "xgb", "lgbm"]
MODEL_DISPLAY_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM"}
BLOCK_SIZE_M = 3000.0    # Spatial Block CV blok boyutu
N_FOLDS = 5
FAIR_PRICE_TOLERANCE = 0.15  # ±%15 adil fiyat bandı

# Grid haritası için "standart parsel" profili (grid hücrelerinde ilan özelliği yok)
REFERENCE_PARCEL = {
    "imar_durumu": "Konut",
    "kaks_emsal": 1.00,
    "gabari": 9.5,
    "alan_m2": 500.0,
    "tapu_durumu": "Müstakil",
}


def ensure_dirs() -> None:
    """Proje çıktı dizinlerini oluşturur."""
    for d in (DATA_DIR, RAW_DIR, UPLOAD_DIR, RASTER_DIR, VECTOR_DIR, OVERLAY_DIR,
              MODEL_DIR, MODEL_VERSION_DIR, REPORT_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
