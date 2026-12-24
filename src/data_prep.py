"""
AŞAMA 1-3 — İlan veri seti, koordinat katmanı ve öznitelik mühendisliği.

Akış:
  1. Referans vektör katmanları (sınır, göller, yollar, POI)  -> data/vectors/reference_layers.gpkg
  2. 30 m proje gridi (EPSG:32636)
  3. Uzaktan algılama rasterleri (NDVI, NDBI, MNDWI, yükseklik, eğim, S2 RGB)
       - varsayılan: sentetik (çevrimdışı, tekrarlanabilir)
       - --use-gee / --raster-dir: gerçek Sentinel-2 & SRTM (GEE)
  4. Uzaklık rasterleri (6 adet Grup C özniteliği)
  5. İlan verisi: simülasyon (varsayılan, ≥300 ilan) veya --listings ile gerçek CSV/GeoJSON
  6. Temizlik + öznitelik çıkarımı + çıktılar:
       data/value_points.{gpkg,shp,csv}, data/regression_dataset.csv, data/dataset_meta.json
       data/raw/ilanlar_raw.csv  (URL içerir — .gitignore ile depo dışında)

Kullanım:
    python src/data_prep.py                            # tamamen sentetik demo
    python src/data_prep.py --listings ilanlarim.csv   # gerçek ilanlar
    python src/data_prep.py --use-gee --gee-project ID # gerçek Sentinel-2/SRTM
    python src/data_prep.py --use-osm                  # gerçek OSM yol/göl/POI/sınır
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio import features as rio_features  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from src import config  # noqa: E402
from src import reference_layers as refl  # noqa: E402
from src.features import (  # noqa: E402
    FeatureExtractor, build_feature_table, encode_features, lonlat_to_utm,
    normalize_imar, normalize_tapu, utm_to_lonlat,
)
from src.raster_utils import (  # noqa: E402
    align_to_template, cell_centers, rgb_overlay, template_grid, update_overlay_meta,
    write_geotiff,
)

SHP_RENAME = {
    "imar_durumu": "imar_durum", "tapu_durumu": "tapu_durum", "ilan_tarihi": "ilan_tarih",
    "dist_to_kizilay_m": "d_kizilay", "dist_to_golbasi_center_m": "d_center",
    "dist_to_main_road_m": "d_mainroad", "dist_to_lake_m": "d_lake",
    "dist_to_university_m": "d_univ", "dist_to_hospital_m": "d_hospital",
}
URBAN_NORM = max(v[2] for v in config.SETTLEMENTS.values())


# ===========================================================================
# Yardımcılar
# ===========================================================================
def urban_intensity(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Yerleşim odaklarına göre 0-1 arası kentsel yoğunluk yüzeyi (simülasyon için)."""
    u = np.zeros_like(np.asarray(x, dtype=float))
    for lon, lat, weight, sigma in config.SETTLEMENTS.values():
        sx, sy = lonlat_to_utm(lon, lat)
        u += weight * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * sigma ** 2))
    return np.clip(u / URBAN_NORM, 0.0, 1.0)


def smooth_noise(shape: tuple[int, int], sigma_m: float, rng: np.random.Generator,
                 res: float = config.RASTER_RES_M, coarse_m: float = 300.0) -> np.ndarray:
    """Standartlaştırılmış (ortalama 0, std 1) mekansal olarak düzgün gürültü alanı."""
    factor = max(int(coarse_m // res), 1)
    cshape = (shape[0] // factor + 2, shape[1] // factor + 2)
    field = ndimage.gaussian_filter(rng.standard_normal(cshape), sigma=sigma_m / coarse_m,
                                    mode="reflect")
    up = ndimage.zoom(field, factor, order=1)[: shape[0], : shape[1]]
    return (up - up.mean()) / up.std()


def rasterize_mask(geoms, transform, width: int, height: int) -> np.ndarray:
    return rio_features.rasterize(
        [(g, 1) for g in geoms], out_shape=(height, width), transform=transform,
        fill=0, dtype="uint8").astype(bool)


# ===========================================================================
# AŞAMA 2-3: Uzaktan algılama rasterleri
# ===========================================================================
def generate_synthetic_rasters(layers: dict, transform, width: int, height: int,
                               seed: int = config.RANDOM_STATE) -> dict[str, np.ndarray]:
    """
    GEE erişimi olmadan çalışabilmek için fiziksel olarak tutarlı SENTETİK
    NDVI / NDBI / MNDWI / yükseklik / eğim / RGB rasterleri üretir.

    Gerçek veriler için ``src/gee_export.py`` kullanılmalıdır.
    """
    rng = np.random.default_rng(seed)
    res = config.RASTER_RES_M
    shape = (height, width)
    X, Y = cell_centers(transform, width, height)

    lake = rasterize_mask(layers["lakes"].geometry.values, transform, width, height)
    d_lake = ndimage.distance_transform_edt(~lake) * res
    urban = urban_intensity(X, Y)

    n_large = smooth_noise(shape, 8000, rng)
    n_med = smooth_noise(shape, 2000, rng)
    n_small = smooth_noise(shape, 600, rng)
    n_fine = ndimage.gaussian_filter(rng.standard_normal(shape), 3)
    n_fine = (n_fine - n_fine.mean()) / n_fine.std()

    # --- Yükseklik (m): plato + doğu/güney yükselimi + göl çanağı -------------
    cx, cy = lonlat_to_utm(*config.GOLBASI_CENTER_LONLAT)
    east_km = (X - cx) / 1000.0
    south_km = (cy - Y) / 1000.0
    hilly = np.clip((east_km + south_km) / 30.0, 0.0, 1.0)
    elev = (1040 + 3.0 * east_km + 1.2 * south_km + 90 * n_large + 35 * n_med
            + (15 + 40 * hilly) * n_small + 2.0 * n_fine)
    w_lake = np.exp(-d_lake / 1200.0)
    elev = w_lake * 978.0 + (1.0 - w_lake) * elev
    elev[lake] = 972.0
    elev = np.clip(elev, 975, 1600)
    elev[lake] = 972.0

    # --- Eğim (derece) ----------------------------------------------------
    dzdy, dzdx = np.gradient(elev, res)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))

    # --- NDVI -------------------------------------------------------------
    irrigated = np.clip(n_small - 1.2, 0.0, None)
    ndvi = (0.20 + 0.05 * n_med + 0.03 * n_fine - 0.12 * urban
            + 0.30 * np.exp(-d_lake / 350.0) + 0.25 * irrigated)
    ndvi[lake] = -0.15 + 0.03 * n_fine[lake]
    ndvi = np.clip(ndvi, -0.5, 0.9)

    # --- NDBI -------------------------------------------------------------
    ndbi = -0.08 + 0.30 * urban - 0.35 * (ndvi - 0.20) + 0.02 * n_fine
    ndbi[lake] = -0.45
    ndbi = np.clip(ndbi, -0.8, 0.6)

    # --- MNDWI ------------------------------------------------------------
    mndwi = -0.38 - 0.08 * urban + 0.04 * n_med + 0.20 * np.exp(-d_lake / 200.0)
    mndwi[lake] = 0.45 + 0.05 * n_fine[lake]
    mndwi = np.clip(mndwi, -0.9, 0.9)

    # --- Sentinel-2 benzeri RGB (çevrimdışı altlık) -------------------------
    veg = np.clip((ndvi - 0.10) / 0.40, 0, 1)[..., None]
    urb = np.clip(urban * 1.2, 0, 1)[..., None]
    steppe = np.array([196, 180, 145], float)
    green = np.array([86, 122, 62], float)
    gray = np.array([150, 148, 150], float)
    water = np.array([32, 62, 98], float)
    rgb = steppe * (1 - veg) + green * veg
    rgb = rgb * (1 - urb) + gray * urb
    rgb[lake] = water
    rgb += 6.0 * n_fine[..., None]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    return {
        "ndvi": ndvi.astype("float32"), "ndbi": ndbi.astype("float32"),
        "mndwi": mndwi.astype("float32"), "elevation": elev.astype("float32"),
        "slope": slope.astype("float32"), "s2_rgb": np.moveaxis(rgb, -1, 0),
    }


def write_rs_rasters(arrays: dict[str, np.ndarray], transform) -> None:
    """Grup B rasterlerini ve RGB altlığı data/rasters/ altına yazar."""
    for name in config.RS_FEATURES:
        write_geotiff(config.RASTER_DIR / config.RASTER_FILES[name], arrays[name], transform,
                      descriptions=[name])
    write_geotiff(config.RASTER_DIR / config.RGB_RASTER_FILE, arrays["s2_rgb"], transform,
                  nodata=None, dtype="uint8", descriptions=["red", "green", "blue"])


def prepare_external_rasters(src_dir: Path, transform, width: int, height: int) -> None:
    """GEE'den indirilen GeoTIFF'leri proje gridine hizalar (yeniden örnekleme)."""
    src_dir = Path(src_dir)
    for name in config.RS_FEATURES:
        src = src_dir / f"{name}.tif"
        if not src.exists():
            alt = list(src_dir.glob(f"*{name}*.tif"))
            if not alt:
                raise FileNotFoundError(f"{src} bulunamadı (GEE çıktısı bekleniyor).")
            src = alt[0]
        align_to_template(src, config.RASTER_DIR / config.RASTER_FILES[name],
                          transform, width, height)
        print(f"  [hizalandı] {name} <- {src.name}")

    rgb_src = next(iter(src_dir.glob("*s2_rgb*.tif")), None)
    if rgb_src is not None:
        tmp = config.RASTER_DIR / "_s2_rgb_tmp.tif"
        align_to_template(rgb_src, tmp, transform, width, height)
        with rasterio.open(tmp) as src:
            rgb = src.read().astype("float32")
            if src.nodata is not None:
                rgb[rgb == src.nodata] = 0
        tmp.unlink()
        rgb = np.clip(np.nan_to_num(rgb), 0, 255).astype(np.uint8)
        write_geotiff(config.RASTER_DIR / config.RGB_RASTER_FILE, rgb, transform,
                      nodata=None, dtype="uint8", descriptions=["red", "green", "blue"])


def write_distance_rasters(fx: FeatureExtractor, transform, width: int, height: int) -> None:
    """Grup C uzaklık özniteliklerini tüm grid için hesaplar ve GeoTIFF olarak yazar."""
    X, Y = cell_centers(transform, width, height)
    dists = fx.distance_features(X.ravel(), Y.ravel())
    for name in config.GIS_FEATURES:
        arr = dists[name].to_numpy(dtype="float32").reshape(height, width)
        write_geotiff(config.RASTER_DIR / config.RASTER_FILES[name], arr, transform,
                      descriptions=[name])


def write_rgb_overlay() -> None:
    """Çevrimdışı web altlığı olarak S2 RGB PNG katmanı üretir."""
    with rasterio.open(config.RASTER_DIR / config.RGB_RASTER_FILE) as src:
        rgb, transform = src.read(), src.transform
    bounds = rgb_overlay(rgb, transform, config.OVERLAY_DIR / "s2_rgb.png")
    update_overlay_meta("s2_rgb", {"png": "s2_rgb.png", "bounds": bounds})


# ===========================================================================
# AŞAMA 1: İlan verisi (simülasyon / gerçek veri)
# ===========================================================================
def sample_locations(n: int, fx: FeatureExtractor, rng: np.random.Generator,
                     p_uniform: float = 0.06, min_lake_dist: float = 60.0):
    """Yerleşim odakları etrafında kümelenen + kırsalda dağınık ilan konumları örnekler."""
    centers = np.array([lonlat_to_utm(v[0], v[1]) for v in config.SETTLEMENTS.values()])
    weights = np.array([v[2] for v in config.SETTLEMENTS.values()])
    sigmas = np.array([v[3] for v in config.SETTLEMENTS.values()])
    weights = weights / weights.sum()
    minx, miny, maxx, maxy = fx.boundary.bounds

    xs, ys = [], []
    while sum(len(a) for a in xs) < n:
        m = 4 * n
        uniform = rng.random(m) < p_uniform
        idx = rng.choice(len(weights), size=m, p=weights)
        x = centers[idx, 0] + rng.normal(0, 1, m) * sigmas[idx] * 1.4
        y = centers[idx, 1] + rng.normal(0, 1, m) * sigmas[idx] * 1.4
        x[uniform] = rng.uniform(minx, maxx, uniform.sum())
        y[uniform] = rng.uniform(miny, maxy, uniform.sum())
        ok = fx.inside_study_area(x, y)
        ok &= fx.lake_tree.query(np.column_stack([x, y]))[0] > min_lake_dist
        xs.append(x[ok])
        ys.append(y[ok])
    return np.concatenate(xs)[:n], np.concatenate(ys)[:n]


def latent_neighbourhood_field(fx: FeatureExtractor, rng: np.random.Generator,
                               cell: float = 250.0, sigma_m: float = 1800.0):
    """Ölçülmeyen 'mahalle kalitesi' etkisi için düzgün gizil alan (interpolatör döndürür)."""
    minx, miny, maxx, maxy = fx.boundary.bounds
    xs = np.arange(minx - 2000, maxx + 2000, cell)
    ys = np.arange(miny - 2000, maxy + 2000, cell)
    field = ndimage.gaussian_filter(rng.standard_normal((ys.size, xs.size)), sigma_m / cell)
    field = (field - field.mean()) / field.std()
    return RegularGridInterpolator((ys, xs), field, bounds_error=False, fill_value=0.0)


def _pick(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    """Satır bazlı olasılık matrisinden (n, k) kategori indeksi çeker."""
    cum = np.cumsum(probs / probs.sum(axis=1, keepdims=True), axis=1)
    return (rng.random((probs.shape[0], 1)) > cum).sum(axis=1)


def simulate_listings(n: int, fx: FeatureExtractor,
                      seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """
    Gölbaşı için ``n`` adet SENTETİK "Satılık Arsa" ilanı üretir.

    Birim fiyat, hedonik bir log-doğrusal veri üretim sürecinden (imar, KAKS,
    erişilebilirlik, göl manzarası, yapılaşma, eğim, tapu, parsel büyüklüğü)
    + mekansal olarak otokorelasyonlu gizil mahalle etkisi + rastgele gürültü
    ile türetilir. Değerler 2026 Ankara piyasası için kabaca kalibre edilmiştir.
    """
    rng = np.random.default_rng(seed)
    x, y = sample_locations(n, fx, rng)
    f = fx.compute(x, y)
    urban = urban_intensity(x, y)

    # --- İmar durumu -------------------------------------------------------
    near_road = np.exp(-(f["dist_to_main_road_m"].to_numpy() / 1000.0) / 0.8)
    p_tic = 0.05 + 0.30 * urban * near_road
    p_kon = 0.25 + 0.70 * urban
    p_bag = np.clip(1.0 - p_tic - p_kon, 0.05, None)
    imar_idx = _pick(rng, np.column_stack([p_kon, p_tic, p_bag]))
    imar = np.array(config.IMAR_CLASSES)[imar_idx]
    is_kon, is_tic, is_bag = imar_idx == 0, imar_idx == 1, imar_idx == 2

    # --- Parsel alanı (m²) -------------------------------------------------
    alan = np.where(is_kon, np.exp(rng.normal(np.log(600), 0.50, n)),
                    np.where(is_tic, np.exp(rng.normal(np.log(1500), 0.60, n)),
                             np.exp(rng.normal(np.log(3500), 0.70, n))))
    alan = np.where(is_kon, np.clip(alan, 150, 5000),
                    np.where(is_tic, np.clip(alan, 300, 15000), np.clip(alan, 500, 50000)))
    alan = np.round(alan)

    # --- KAKS & gabari -----------------------------------------------------
    kon_kaks = np.array([0.30, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00])
    kon_gab = np.array([6.5, 6.5, 9.5, 9.5, 12.5, 15.5, 21.5])
    tic_kaks = np.array([1.0, 1.5, 2.0, 2.5])
    tic_gab = np.array([9.5, 12.5, 15.5, 21.5])
    k_idx = np.clip(np.round(urban * 4 + rng.normal(0, 1.2, n) + 1), 0, 6).astype(int)
    t_idx = np.clip(np.round(urban * 2 + rng.normal(0, 0.8, n) + 0.5), 0, 3).astype(int)
    bag_kaks = np.where(rng.random(n) < 0.7, 0.05, 0.10)
    kaks = np.where(is_kon, kon_kaks[k_idx], np.where(is_tic, tic_kaks[t_idx], bag_kaks))
    gabari = np.where(is_kon, kon_gab[k_idx], np.where(is_tic, tic_gab[t_idx], 6.5))

    # --- Tapu durumu -------------------------------------------------------
    p_hisse = np.where(is_bag, 0.45, np.where(is_kon, 0.20, 0.10))
    hisseli = rng.random(n) < p_hisse
    tapu = np.where(hisseli, "Hisseli", "Müstakil")

    # --- Hedonik birim fiyat (TL/m²) ---------------------------------------
    km = {c: f[c].to_numpy() / 1000.0 for c in config.GIS_FEATURES}
    base = np.where(is_kon, 16000.0, np.where(is_tic, 26000.0, 2500.0))
    ref_alan = np.where(is_kon, 600.0, np.where(is_tic, 1500.0, 3500.0))
    develop = ~is_bag
    latent = latent_neighbourhood_field(fx, rng)(np.column_stack([y, x]))

    log_u = (
        np.log(base)
        - 0.30 * np.log(km["dist_to_kizilay_m"] / 20.0)
        - 0.22 * np.log1p(km["dist_to_golbasi_center_m"])
        - 0.10 * np.log1p(km["dist_to_main_road_m"])
        + 0.28 * np.exp(-km["dist_to_lake_m"] / 0.8)
        - 0.05 * np.log1p(km["dist_to_university_m"])
        - 0.04 * np.log1p(km["dist_to_hospital_m"])
        + 0.80 * f["ndbi"].to_numpy()
        - 0.025 * f["slope"].to_numpy()
        - 0.0008 * (f["elevation"].to_numpy() - 1000.0)
        + develop * (0.35 * (kaks - 1.0) + 0.012 * (gabari - 9.5))
        + is_bag * (1.5 * (kaks - 0.05) + 0.40 * urban)
        - 0.20 * hisseli
        - 0.09 * np.log(alan / ref_alan)
        + 0.18 * latent
        + rng.normal(0.0, 0.12, n)
    )
    unit = np.exp(log_u)
    fiyat = np.round(unit * alan / 5000.0) * 5000.0
    fiyat = np.maximum(fiyat, 50000.0)

    lon, lat = utm_to_lonlat(x, y)
    start = dt.date(2026, 3, 1)
    dates = [(start + dt.timedelta(days=int(d))).isoformat() for d in rng.integers(0, 270, n)]
    ilan_no = rng.choice(np.arange(1_100_000_000, 1_100_000_000 + 50 * n), size=n,
                         replace=False)

    df = pd.DataFrame({
        "ilan_no": ilan_no.astype(np.int64),
        "ilan_tarihi": dates,
        "url": [f"https://ornek-emlak-portali.example/ilan/{i}" for i in ilan_no],
        "imar_durumu": imar,
        "alan_m2": alan,
        "fiyat_tl": fiyat,
        "kaks_emsal": kaks,
        "gabari": gabari,
        "tapu_durumu": tapu,
        "latitude": np.round(lat, 6),
        "longitude": np.round(lon, 6),
    })
    df["unit_tl_m2"] = df["fiyat_tl"] / df["alan_m2"]
    return df.sort_values("ilan_tarihi").reset_index(drop=True)


def load_listings(path: Path) -> pd.DataFrame:
    """Gerçek ilan dosyasını (CSV / GeoJSON / GPKG) okur ve zorunlu sütunları denetler."""
    path = Path(path)
    if path.suffix.lower() in (".csv", ".txt"):
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    else:
        gdf = gpd.read_file(path).to_crs(config.CRS_GEO)
        df = pd.DataFrame(gdf.drop(columns="geometry"))
        if "latitude" not in df.columns or "longitude" not in df.columns:
            pts = gdf.geometry.representative_point()
            df["longitude"], df["latitude"] = pts.x, pts.y
    missing = [c for c in config.REQUIRED_LISTING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik zorunlu sütun(lar): {missing}")
    for col in ("ilan_no", "ilan_tarihi", "url"):
        if col not in df.columns:
            df[col] = None
    df["unit_tl_m2"] = pd.to_numeric(df["fiyat_tl"], errors="coerce") / pd.to_numeric(
        df["alan_m2"], errors="coerce")
    return df


def clean_listings(df: pd.DataFrame, fx: FeatureExtractor,
                   z_thresh: float = 3.5) -> tuple[pd.DataFrame, dict]:
    """
    Geçersiz / çalışma alanı dışı / mükerrer / aykırı ilanları ayıklar.
    Aykırı değer: imar sınıfı içinde log(TL/m²) için robust z-skoru (MAD) > ``z_thresh``.
    """
    report = {"n_input": int(len(df))}
    d = df.copy()
    for col in ("alan_m2", "fiyat_tl", "kaks_emsal", "gabari", "latitude", "longitude"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["imar_durumu"] = d["imar_durumu"].map(normalize_imar)
    d["tapu_durumu"] = d["tapu_durumu"].map(normalize_tapu)
    d = d.dropna(subset=config.REQUIRED_LISTING_COLUMNS)
    d = d[(d["alan_m2"] > 0) & (d["fiyat_tl"] > 0) & (d["kaks_emsal"] >= 0)
          & (d["gabari"] >= 0)]
    report["n_after_validity"] = int(len(d))

    x, y = lonlat_to_utm(d["longitude"].to_numpy(), d["latitude"].to_numpy())
    d = d[fx.inside_study_area(x, y)]
    report["n_after_study_area"] = int(len(d))

    d = d.drop_duplicates(subset=["latitude", "longitude", "alan_m2", "fiyat_tl"])
    report["n_after_dedup"] = int(len(d))

    log_u = np.log(d["fiyat_tl"] / d["alan_m2"])
    med = log_u.groupby(d["imar_durumu"]).transform("median")
    mad = (log_u - med).abs().groupby(d["imar_durumu"]).transform("median").replace(0, np.nan)
    robust_z = 0.6745 * (log_u - med) / mad
    d = d[~(robust_z.abs() > z_thresh)]
    report["n_clean"] = int(len(d))
    return d.reset_index(drop=True), report


# ===========================================================================
# Çıktılar
# ===========================================================================
PUBLIC_COLUMNS = [
    "point_id", "ilan_tarihi", "imar_durumu", "alan_m2", "fiyat_tl", config.TARGET,
    "kaks_emsal", "gabari", "tapu_durumu", "latitude", "longitude", "x_utm", "y_utm",
] + config.RS_FEATURES + config.GIS_FEATURES


def write_outputs(feat: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """
    value_points (GPKG / SHP / CSV) ve regression_dataset.csv dosyalarını yazar.
    Kişisel/kaynak izi taşıyan ``url`` ve ``ilan_no`` alanları bu çıktılara KONMAZ;
    yerine anonim ``point_id`` kullanılır.
    """
    df = feat.copy()
    df.insert(0, "point_id", [f"GB{i + 1:04d}" for i in range(len(df))])
    df[config.TARGET] = df[config.TARGET].round(2)

    vp = df[PUBLIC_COLUMNS].copy()
    gdf = gpd.GeoDataFrame(vp, geometry=gpd.points_from_xy(vp["x_utm"], vp["y_utm"]),
                           crs=config.CRS_UTM)
    for p in (config.VALUE_POINTS_GPKG,):
        if p.exists():
            p.unlink()
    gdf.to_file(config.VALUE_POINTS_GPKG, layer="value_points", driver="GPKG")
    gdf.rename(columns=SHP_RENAME).to_file(config.VALUE_POINTS_SHP, encoding="utf-8")
    vp.to_csv(config.VALUE_POINTS_CSV, index=False, encoding="utf-8")

    reg = pd.concat([
        df[["point_id", "x_utm", "y_utm", "latitude", "longitude",
            "imar_durumu", "tapu_durumu"]],
        encode_features(df).round(6),
        df[[config.TARGET, config.LOG_TARGET]].round(6),
    ], axis=1)
    reg.to_csv(config.REGRESSION_CSV, index=False, encoding="utf-8")

    meta = {**meta, "n_points": int(len(df)),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "crs": config.CRS_UTM, "n_model_features": len(config.MODEL_FEATURES)}
    config.DATASET_META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return reg


def write_listing_template() -> None:
    """Gerçek veri girişi / web'den yeniden eğitim için boş şablon CSV."""
    example = pd.DataFrame([
        {"ilan_no": 1234567890, "ilan_tarihi": "2026-10-01",
         "url": "https://ornek-emlak-portali.example/ilan/1234567890",
         "imar_durumu": "Konut", "alan_m2": 520, "fiyat_tl": 7800000, "kaks_emsal": 1.0,
         "gabari": 9.5, "tapu_durumu": "Müstakil", "latitude": 39.7985,
         "longitude": 32.8210},
        {"ilan_no": 1234567891, "ilan_tarihi": "2026-10-03",
         "url": "https://ornek-emlak-portali.example/ilan/1234567891",
         "imar_durumu": "Bağ/Bahçe", "alan_m2": 3100, "fiyat_tl": 4350000,
         "kaks_emsal": 0.05, "gabari": 6.5, "tapu_durumu": "Hisseli",
         "latitude": 39.7350, "longitude": 32.8600},
    ], columns=config.RAW_LISTING_COLUMNS)
    example.to_csv(config.LISTING_TEMPLATE_CSV, index=False, encoding="utf-8")


# ===========================================================================
# Ana akış
# ===========================================================================
def run(n_listings: int = 350, seed: int = config.RANDOM_STATE,
        listings: Path | None = None, use_gee: bool = False, gee_project: str | None = None,
        raster_dir: Path | None = None, use_osm: bool = False,
        boundary: Path | None = None) -> pd.DataFrame:
    config.ensure_dirs()

    print("[1/6] Referans vektör katmanları ...")
    if use_osm:
        layers, ref_source = refl.fetch_from_osm(), "osm"
    else:
        layers, ref_source = refl.build_from_config(), "config_approx"
    if boundary:
        b = gpd.read_file(boundary).to_crs(config.CRS_UTM)
        layers["boundary"] = gpd.GeoDataFrame(
            {"name": ["Gölbaşı (kullanıcı sınırı)"], "source": [str(boundary)]},
            geometry=[b.union_all()], crs=config.CRS_UTM)
        ref_source += "+user_boundary"
    refl.save_layers(layers)

    print("[2/6] 30 m proje gridi (EPSG:32636) ...")
    transform, width, height = template_grid(tuple(layers["boundary"].total_bounds))
    print(f"      grid: {width} x {height} hücre ({width * height:,} hücre)")

    print("[3/6] Uzaktan algılama rasterleri ...")
    if use_gee:
        from src import gee_export
        gee_export.run(project=gee_project, mode="download", out_dir=config.GEE_RAW_DIR)
        raster_dir = config.GEE_RAW_DIR
    if raster_dir:
        prepare_external_rasters(Path(raster_dir), transform, width, height)
        raster_source = "gee"
    else:
        write_rs_rasters(generate_synthetic_rasters(layers, transform, width, height, seed),
                         transform)
        raster_source = "synthetic"
    write_rgb_overlay()

    print("[4/6] Uzaklık rasterleri (Grup C) ...")
    fx = FeatureExtractor()
    write_distance_rasters(fx, transform, width, height)

    print("[5/6] İlan verisi ...")
    if listings:
        raw, listing_source = load_listings(Path(listings)), "real"
    else:
        raw, listing_source = simulate_listings(n_listings, fx, seed), "synthetic"
    raw.to_csv(config.RAW_LISTINGS_CSV, index=False, encoding="utf-8")
    clean, report = clean_listings(raw, fx)
    print(f"      temizlik raporu: {report}")

    print("[6/6] Öznitelik çıkarımı ve çıktılar ...")
    feat = build_feature_table(clean, fx)
    reg = write_outputs(feat, {
        "listing_source": listing_source, "raster_source": raster_source,
        "reference_source": ref_source, "seed": seed, "cleaning": report,
    })
    write_listing_template()
    print(f"      {len(reg)} nokta, {len(config.MODEL_FEATURES)} model özniteliği yazıldı.")
    print(f"      -> {config.VALUE_POINTS_GPKG.name}, {config.VALUE_POINTS_SHP.name}, "
          f"{config.VALUE_POINTS_CSV.name}, {config.REGRESSION_CSV.name}")
    return reg


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Gölbaşı arazi değerleme — veri hazırlama")
    p.add_argument("--n-listings", type=int, default=350, help="Simüle edilecek ilan sayısı")
    p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    p.add_argument("--listings", type=Path, help="Gerçek ilan dosyası (CSV/GeoJSON/GPKG)")
    p.add_argument("--use-gee", action="store_true", help="Sentinel-2/SRTM'yi GEE'den indir")
    p.add_argument("--gee-project", help="GEE için Google Cloud proje kimliği")
    p.add_argument("--raster-dir", type=Path, help="Önceden indirilmiş GEE GeoTIFF klasörü")
    p.add_argument("--use-osm", action="store_true", help="Referans katmanları OSM'den al")
    p.add_argument("--boundary", type=Path, help="Resmi ilçe sınırı dosyası (GPKG/SHP/GeoJSON)")
    a = p.parse_args(argv)
    if a.n_listings < 300 and not a.listings:
        p.error("Şartname gereği en az 300 ilan simüle edilmelidir.")
    run(a.n_listings, a.seed, a.listings, a.use_gee, a.gee_project, a.raster_dir,
        a.use_osm, a.boundary)


if __name__ == "__main__":
    main()
