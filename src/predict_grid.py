"""
AŞAMA 6 — Grid bazlı arazi değer haritalama.

Aktif (en iyi) model ile Gölbaşı ilçesinin tamamı için 30 m grid üzerinde
TL/m² tahmini yapılır. Grid hücrelerinde ilan özelliği olmadığından tüm
hücrelere aynı "standart parsel" profili (varsayılan: Konut, KAKS 1.00,
gabari 9.5 m, 500 m², müstakil tapu) uygulanır; böylece harita yalnızca
KONUMUN değere etkisini gösterir.

Çıktılar:
  data/land_value_raster.tif         — TL/m² (float32, EPSG:32636, 30 m)
  data/price_index_raster.tif        — Fiyat indeksi (Gölbaşı medyanı = 100)
  data/price_index_grid_1km.geojson  — 1 km hücre medyan değer + indeks (EPSG:4326)
  data/overlays/*.png + overlays.json — web haritası görüntü katmanları
  reports/figures/land_value_map.png, price_index_map.png

Kullanım:
    python src/predict_grid.py
    python src/predict_grid.py --imar Ticari --kaks 2.0 --gabari 15.5 --alan 1500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from rasterio import features as rio_features  # noqa: E402
from shapely.geometry import box  # noqa: E402

from src import config  # noqa: E402
from src.features import encode_features  # noqa: E402
from src.model_utils import ModelRegistry, predict_unit_price  # noqa: E402
from src.raster_utils import (  # noqa: E402
    cell_centers, classified_overlay, read_geotiff, update_overlay_meta, write_geotiff,
)
from src.reference_layers import load_layers  # noqa: E402

INDEX_INNER_BREAKS = [50, 70, 85, 95, 105, 115, 130, 150, 200]


def _hex_colors(cmap_name: str, n: int) -> list[str]:
    cmap = plt.get_cmap(cmap_name, n)
    return [mcolors.to_hex(cmap(i)) for i in range(n)]


def _nice(v: float) -> float:
    """Sınıf sınırlarını 2 anlamlı basamağa yuvarlar (lejant okunabilirliği)."""
    if v <= 0:
        return 0.0
    mag = 10 ** (np.floor(np.log10(v)) - 1)
    return float(np.round(v / mag) * mag)


def quantile_breaks(values: np.ndarray, n_classes: int = 10) -> list[float]:
    """Kuantil sınıflandırma sınırları (benzersiz ve artan)."""
    q = np.quantile(values, np.linspace(0, 1, n_classes + 1))
    inner = sorted({_nice(v) for v in q[1:-1]})
    return [float(np.floor(values.min()))] + inner + [float(np.ceil(values.max()))]


def index_breaks(index: np.ndarray) -> list[float]:
    lo, hi = float(np.nanmin(index)), float(np.nanmax(index))
    return [min(np.floor(lo), INDEX_INNER_BREAKS[0] - 1)] + INDEX_INNER_BREAKS + \
        [max(np.ceil(hi), INDEX_INNER_BREAKS[-1] + 1)]


def load_feature_stack() -> tuple[dict[str, np.ndarray], object, int, int]:
    """data/rasters altındaki 11 öznitelik rasterini (aynı grid) belleğe okur."""
    stack, transform = {}, None
    for name in config.RS_FEATURES + config.GIS_FEATURES:
        arr, transform, _ = read_geotiff(config.RASTER_DIR / config.RASTER_FILES[name])
        stack[name] = arr
    height, width = next(iter(stack.values())).shape
    return stack, transform, width, height


def study_mask(layers: dict, transform, width: int, height: int) -> np.ndarray:
    """İlçe sınırı içinde ve göl dışında kalan hücreler."""
    inside = rio_features.rasterize(
        [(g, 1) for g in layers["boundary"].geometry.values], out_shape=(height, width),
        transform=transform, fill=0, dtype="uint8").astype(bool)
    lake = rio_features.rasterize(
        [(g, 1) for g in layers["lakes"].geometry.values], out_shape=(height, width),
        transform=transform, fill=0, dtype="uint8").astype(bool)
    return inside & ~lake


def predict_surface(bundle: dict, profile: dict, chunk: int = 250_000):
    """Standart parsel profiliyle tüm grid için TL/m² yüzeyi üretir."""
    layers = load_layers()
    stack, transform, width, height = load_feature_stack()
    mask = study_mask(layers, transform, width, height)
    for arr in stack.values():
        mask &= np.isfinite(arr)

    df = pd.DataFrame({name: arr[mask] for name, arr in stack.items()})
    for k, v in profile.items():
        df[k] = v
    X = encode_features(df)
    pred = np.empty(len(X), dtype="float32")
    for start in range(0, len(X), chunk):
        pred[start:start + chunk] = predict_unit_price(bundle, X.iloc[start:start + chunk])

    value = np.full((height, width), np.nan, dtype="float32")
    value[mask] = pred
    return value, transform, width, height, layers


def aggregate_index_grid(value: np.ndarray, transform, width: int, height: int,
                         median: float, cell_m: float = 1000.0) -> gpd.GeoDataFrame:
    """30 m değerleri 1 km hücrelere toplar: medyan TL/m² ve fiyat indeksi."""
    X, Y = cell_centers(transform, width, height)
    ok = np.isfinite(value)
    df = pd.DataFrame({"x": X[ok], "y": Y[ok], "v": value[ok]})
    df["bx"] = np.floor(df["x"] / cell_m).astype(int)
    df["by"] = np.floor(df["y"] / cell_m).astype(int)
    agg = df.groupby(["bx", "by"])["v"].agg(["median", "count"]).reset_index()
    agg = agg[agg["count"] >= 100]  # hücrenin en az ~%9'u çalışma alanında olmalı
    geoms = [box(bx * cell_m, by * cell_m, (bx + 1) * cell_m, (by + 1) * cell_m)
             for bx, by in zip(agg["bx"], agg["by"])]
    gdf = gpd.GeoDataFrame({
        "cell_id": [f"{bx}_{by}" for bx, by in zip(agg["bx"], agg["by"])],
        "median_tl_m2": agg["median"].round(0),
        "price_index": (agg["median"] / median * 100).round(1),
        "n_cells_30m": agg["count"],
    }, geometry=geoms, crs=config.CRS_UTM)
    return gdf.to_crs(config.CRS_GEO)


def plot_static_map(arr: np.ndarray, transform, breaks: list[float], colors: list[str],
                    layers: dict, title: str, label: str, out_png: Path) -> None:
    """Sınıflandırılmış raster haritasını referans katmanlarla PNG olarak çizer."""
    height, width = arr.shape
    extent = (transform.c, transform.c + width * transform.a,
              transform.f + height * transform.e, transform.f)
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(breaks, cmap.N)
    fig, ax = plt.subplots(figsize=(9, 10))
    im = ax.imshow(np.ma.masked_invalid(arr), extent=extent, cmap=cmap, norm=norm,
                   interpolation="nearest")
    layers["lakes"].plot(ax=ax, color="#9ecae1", edgecolor="#3182bd", lw=0.6)
    layers["main_roads"].plot(ax=ax, color="#252525", lw=0.7, alpha=0.6)
    layers["boundary"].boundary.plot(ax=ax, color="black", lw=1)
    xmin, ymin, xmax, ymax = layers["boundary"].total_bounds
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, spacing="uniform")
    cb.set_label(label)
    cb.set_ticks(breaks)
    cb.set_ticklabels([f"{b:,.0f}" for b in breaks])
    ax.set_title(title)
    ax.ticklabel_format(style="plain")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run(profile: dict | None = None, version: str | None = None) -> dict:
    config.ensure_dirs()
    profile = {**config.REFERENCE_PARCEL, **(profile or {})}
    registry = ModelRegistry()
    bundle = registry.load_bundle(version)
    print(f"Model: {bundle['model_name']} ({bundle['version']}) | profil: {profile}")

    value, transform, width, height, layers = predict_surface(bundle, profile)
    valid = value[np.isfinite(value)]
    median = float(np.median(valid))
    index = value / median * 100.0

    write_geotiff(config.LAND_VALUE_TIF, value, transform, descriptions=["unit_tl_m2"])
    write_geotiff(config.PRICE_INDEX_TIF, index, transform,
                  descriptions=["price_index_median_100"])

    v_breaks = quantile_breaks(valid)
    v_colors = _hex_colors("YlOrRd", len(v_breaks) - 1)
    i_breaks = index_breaks(index)
    i_colors = _hex_colors("RdYlBu_r", len(i_breaks) - 1)

    common = {"profile": profile, "model_version": bundle["version"],
              "model_name": bundle["model_name"], "median_tl_m2": median,
              "resolution_m": config.RASTER_RES_M, "n_cells": int(valid.size)}
    bounds = classified_overlay(value, transform, v_breaks, v_colors,
                                config.OVERLAY_DIR / "land_value.png")
    update_overlay_meta("land_value", {
        "png": "land_value.png", "bounds": bounds, "breaks": v_breaks, "colors": v_colors,
        "label": "Tahmini arazi birim değeri (TL/m²)", **common})
    bounds = classified_overlay(index, transform, i_breaks, i_colors,
                                config.OVERLAY_DIR / "price_index.png")
    update_overlay_meta("price_index", {
        "png": "price_index.png", "bounds": bounds, "breaks": i_breaks, "colors": i_colors,
        "label": "Fiyat indeksi (Gölbaşı medyanı = 100)", **common})

    grid = aggregate_index_grid(value, transform, width, height, median)
    if config.PRICE_INDEX_GRID_GEOJSON.exists():
        config.PRICE_INDEX_GRID_GEOJSON.unlink()
    grid.to_file(config.PRICE_INDEX_GRID_GEOJSON, driver="GeoJSON")

    plot_static_map(value, transform, v_breaks, v_colors, layers,
                    f"Tahmini arazi değeri — {bundle['model_name']} "
                    f"(30 m, {profile['imar_durumu']}, KAKS {profile['kaks_emsal']})",
                    "TL/m² (kuantil sınıflar)", config.FIGURE_DIR / "land_value_map.png")
    plot_static_map(index, transform, i_breaks, i_colors, layers,
                    "Fiyat indeksi (Gölbaşı medyanı = 100)", "İndeks",
                    config.FIGURE_DIR / "price_index_map.png")

    summary = {
        **common,
        "p05_tl_m2": float(np.percentile(valid, 5)),
        "p95_tl_m2": float(np.percentile(valid, 95)),
        "min_tl_m2": float(valid.min()), "max_tl_m2": float(valid.max()),
        "n_index_cells_1km": int(len(grid)),
    }
    (config.REPORT_DIR / "grid_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{valid.size:,} hücre tahmin edildi | medyan {median:,.0f} TL/m² | "
          f"P5-P95: {summary['p05_tl_m2']:,.0f} — {summary['p95_tl_m2']:,.0f} TL/m²")
    print(f"-> {config.LAND_VALUE_TIF.name}, {config.PRICE_INDEX_TIF.name}, "
          f"{config.PRICE_INDEX_GRID_GEOJSON.name}")
    return summary


def main(argv: list[str] | None = None) -> None:
    ref = config.REFERENCE_PARCEL
    p = argparse.ArgumentParser(description="30 m grid arazi değer haritası")
    p.add_argument("--imar", default=ref["imar_durumu"], choices=config.IMAR_CLASSES)
    p.add_argument("--kaks", type=float, default=ref["kaks_emsal"])
    p.add_argument("--gabari", type=float, default=ref["gabari"])
    p.add_argument("--alan", type=float, default=ref["alan_m2"])
    p.add_argument("--tapu", default=ref["tapu_durumu"], choices=config.TAPU_CLASSES)
    p.add_argument("--version", help="Model sürümü (varsayılan: aktif)")
    a = p.parse_args(argv)
    run({"imar_durumu": a.imar, "kaks_emsal": a.kaks, "gabari": a.gabari,
         "alan_m2": a.alan, "tapu_durumu": a.tapu}, a.version)


if __name__ == "__main__":
    main()
