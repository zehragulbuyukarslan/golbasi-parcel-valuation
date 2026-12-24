"""
Ortak öznitelik çıkarımı.

İlan noktaları (data_prep), web haritasındaki tıklamalar (app) ve yeniden
eğitim yüklemeleri AYNI kod yolunu kullanır; böylece eğitim ve tahmin
arasında öznitelik tutarsızlığı oluşmaz. Tüm sorgular yerel GeoTIFF ve
GeoPackage dosyaları üzerinden çalışır (GEE / harici servis bağımlılığı yok).

Grup B (uzaktan algılama): data/rasters/*.tif üzerinden en yakın hücre örneklemesi
Grup C (uzaklıklar): yerel vektör katmanlarından KD-ağacı ile Öklid uzaklık (m)
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from src import config
from src.reference_layers import load_layers

_TO_UTM = Transformer.from_crs(config.CRS_GEO, config.CRS_UTM, always_xy=True)
_TO_GEO = Transformer.from_crs(config.CRS_UTM, config.CRS_GEO, always_xy=True)


def lonlat_to_utm(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 (lon, lat) -> UTM 36N (x, y)."""
    x, y = _TO_UTM.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def utm_to_lonlat(x, y) -> tuple[np.ndarray, np.ndarray]:
    """UTM 36N (x, y) -> WGS84 (lon, lat)."""
    lon, lat = _TO_GEO.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.asarray(lon), np.asarray(lat)


# ---------------------------------------------------------------------------
# Kategori normalizasyonu
# ---------------------------------------------------------------------------
def _fold(text: str) -> str:
    """Türkçe karakterleri ASCII'ye katlayıp küçük harfe çevirir (eşleştirme için)."""
    text = str(text).replace("ı", "i").replace("İ", "i")
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def normalize_imar(value) -> str | None:
    """Serbest metin imar durumunu {Konut, Ticari, Bağ/Bahçe} sınıflarına eşler."""
    v = _fold(value)
    if not v or v == "nan":
        return None
    if "ticari" in v or "ticaret" in v:
        return "Ticari"
    if "konut" in v or "mesken" in v:
        return "Konut"
    if "bag" in v or "bahce" in v or "tarla" in v or "tarim" in v:
        return "Bağ/Bahçe"
    return None


def normalize_tapu(value) -> str | None:
    """Tapu durumunu {Müstakil, Hisseli} sınıflarına eşler."""
    v = _fold(value)
    if not v or v == "nan":
        return None
    if "hisse" in v:
        return "Hisseli"
    if "mustakil" in v or "mustakil parsel" in v or "tam" in v:
        return "Müstakil"
    return None


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    İlan + mekansal öznitelikleri model matrisine (``config.MODEL_FEATURES``) dönüştürür.

    Kategorik değişkenler: ``imar_durumu`` -> 3 adet 0/1 sütun,
    ``tapu_durumu`` -> ``tapu_hisseli`` (0/1).
    """
    out = pd.DataFrame(index=df.index)
    imar = df["imar_durumu"].map(normalize_imar)
    tapu = df["tapu_durumu"].map(normalize_tapu)
    out["alan_m2"] = pd.to_numeric(df["alan_m2"], errors="coerce")
    out["kaks_emsal"] = pd.to_numeric(df["kaks_emsal"], errors="coerce")
    out["gabari"] = pd.to_numeric(df["gabari"], errors="coerce")
    out["tapu_hisseli"] = (tapu == "Hisseli").astype(int)
    out["imar_konut"] = (imar == "Konut").astype(int)
    out["imar_ticari"] = (imar == "Ticari").astype(int)
    out["imar_bag_bahce"] = (imar == "Bağ/Bahçe").astype(int)
    for col in config.RS_FEATURES + config.GIS_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    return out[config.MODEL_FEATURES].astype(float)


# ---------------------------------------------------------------------------
# Raster örnekleme
# ---------------------------------------------------------------------------
class RasterLayer:
    """Bellekte tutulan tek bantlı raster; (x, y) noktalarında en yakın hücre örneklemesi."""

    def __init__(self, path: Path):
        with rasterio.open(path) as src:
            self.array = src.read(1).astype("float32")
            if src.nodata is not None:
                self.array[self.array == src.nodata] = np.nan
            self.transform = src.transform
            self.crs = src.crs.to_string()
        self.height, self.width = self.array.shape

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        col, row = ~self.transform * (np.asarray(x, float), np.asarray(y, float))
        col = np.floor(col).astype(int)
        row = np.floor(row).astype(int)
        ok = (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)
        out = np.full(np.shape(x), np.nan, dtype="float32")
        out[ok] = self.array[row[ok], col[ok]]
        return out


def _densify_xy(geoms, spacing: float) -> np.ndarray:
    """Çizgi/poligon sınırlarını ``spacing`` metrede bir noktaya böler (KD-ağacı için)."""
    lines = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type in ("Polygon", "MultiPolygon"):
            g = g.boundary
        lines.append(shapely.segmentize(g, spacing))
    return shapely.get_coordinates(lines)


class FeatureExtractor:
    """
    Yerel katmanlardan Grup B ve Grup C özniteliklerini hesaplar.

    Örnek:
        fx = FeatureExtractor()
        feats = fx.compute_lonlat([32.80], [39.79])
    """

    def __init__(self, raster_dir: Path = config.RASTER_DIR,
                 reference_gpkg: Path = config.REFERENCE_GPKG,
                 load_rasters: bool = True, densify_m: float = 10.0):
        self.raster_dir = Path(raster_dir)
        self.layers = load_layers(reference_gpkg)
        lay = self.layers

        self.boundary = shapely.union_all(lay["boundary"].geometry.values)
        self.lakes = shapely.union_all(lay["lakes"].geometry.values)
        shapely.prepare(self.boundary)
        shapely.prepare(self.lakes)

        self.kizilay_xy = shapely.get_coordinates(lay["kizilay"].geometry.values)[0]
        self.center_xy = shapely.get_coordinates(lay["golbasi_center"].geometry.values)[0]
        self.road_tree = cKDTree(_densify_xy(lay["main_roads"].geometry.values, densify_m))
        self.lake_tree = cKDTree(_densify_xy(lay["lakes"].geometry.values, densify_m))
        self.uni_tree = cKDTree(shapely.get_coordinates(lay["universities"].geometry.values))
        self.hosp_tree = cKDTree(shapely.get_coordinates(lay["hospitals"].geometry.values))

        self.rasters: dict[str, RasterLayer] = {}
        if load_rasters:
            self.load_rasters()

    # -- rasterler ---------------------------------------------------------
    def load_rasters(self) -> None:
        missing = [n for n in config.RS_FEATURES
                   if not (self.raster_dir / config.RASTER_FILES[n]).exists()]
        if missing:
            raise FileNotFoundError(
                f"Eksik raster(ler): {missing}. Önce `python src/data_prep.py` çalıştırın.")
        self.rasters = {n: RasterLayer(self.raster_dir / config.RASTER_FILES[n])
                        for n in config.RS_FEATURES}

    def raster_features(self, x, y) -> pd.DataFrame:
        if not self.rasters:
            self.load_rasters()
        return pd.DataFrame({n: self.rasters[n].sample(x, y) for n in config.RS_FEATURES})

    # -- uzaklıklar --------------------------------------------------------
    def distance_features(self, x, y) -> pd.DataFrame:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        pts = np.column_stack([x, y])
        d_lake, _ = self.lake_tree.query(pts)
        d_lake = np.where(shapely.contains_xy(self.lakes, x, y), 0.0, d_lake)
        return pd.DataFrame({
            "dist_to_kizilay_m": np.hypot(x - self.kizilay_xy[0], y - self.kizilay_xy[1]),
            "dist_to_golbasi_center_m": np.hypot(x - self.center_xy[0], y - self.center_xy[1]),
            "dist_to_main_road_m": self.road_tree.query(pts)[0],
            "dist_to_lake_m": d_lake,
            "dist_to_university_m": self.uni_tree.query(pts)[0],
            "dist_to_hospital_m": self.hosp_tree.query(pts)[0],
        })

    # -- toplu -------------------------------------------------------------
    def compute(self, x, y) -> pd.DataFrame:
        """UTM (x, y) için Grup B + Grup C özniteliklerini döndürür."""
        rs = self.raster_features(x, y)
        gis = self.distance_features(x, y)
        return pd.concat([rs, gis], axis=1)

    def compute_lonlat(self, lon, lat) -> pd.DataFrame:
        x, y = lonlat_to_utm(lon, lat)
        return self.compute(np.atleast_1d(x), np.atleast_1d(y))

    def inside_study_area(self, x, y) -> np.ndarray:
        """Nokta ilçe sınırı içinde VE göl dışında mı?"""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        return shapely.contains_xy(self.boundary, x, y) & ~shapely.contains_xy(self.lakes, x, y)


def build_feature_table(listings: pd.DataFrame, extractor: FeatureExtractor) -> pd.DataFrame:
    """
    Ham ilan tablosuna (``latitude``/``longitude`` içermeli) UTM koordinatları,
    Grup B/C öznitelikleri ve hedef değişkeni ekler.
    """
    df = listings.copy().reset_index(drop=True)
    x, y = lonlat_to_utm(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    df["x_utm"] = np.round(x, 2)
    df["y_utm"] = np.round(y, 2)
    feats = extractor.compute(x, y)
    for col in feats.columns:
        df[col] = feats[col].to_numpy()
    df["imar_durumu"] = df["imar_durumu"].map(normalize_imar)
    df["tapu_durumu"] = df["tapu_durumu"].map(normalize_tapu)
    if "fiyat_tl" in df.columns:
        df[config.TARGET] = pd.to_numeric(df["fiyat_tl"], errors="coerce") / pd.to_numeric(
            df["alan_m2"], errors="coerce")
        df[config.LOG_TARGET] = np.log(df[config.TARGET])
    return df
