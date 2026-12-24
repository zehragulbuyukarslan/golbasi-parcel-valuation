"""GeoTIFF okuma/yazma ve web haritası için PNG görüntü katmanı üretimi."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from matplotlib import colors as mcolors
from PIL import Image
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from src import config

NODATA = -9999.0


def template_grid(bounds: tuple[float, float, float, float],
                  res: float = config.RASTER_RES_M,
                  buffer: float = config.GRID_BUFFER_M) -> tuple[Affine, int, int]:
    """
    Verilen UTM sınırları (minx, miny, maxx, maxy) için ``res`` metrelik,
    çözünürlüğe hizalanmış bir grid tanımı döndürür: (transform, width, height).
    """
    minx, miny, maxx, maxy = bounds
    minx = np.floor((minx - buffer) / res) * res
    miny = np.floor((miny - buffer) / res) * res
    maxx = np.ceil((maxx + buffer) / res) * res
    maxy = np.ceil((maxy + buffer) / res) * res
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    return from_origin(minx, maxy, res, res), width, height


def cell_centers(transform: Affine, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid hücre merkezlerinin (x, y) koordinat dizilerini (height, width) döndürür."""
    cols = np.arange(width) + 0.5
    rows = np.arange(height) + 0.5
    xs = transform.c + cols * transform.a
    ys = transform.f + rows * transform.e
    return np.meshgrid(xs, ys)


def write_geotiff(path: Path, array: np.ndarray, transform: Affine,
                  crs: str = config.CRS_UTM, nodata: float | None = NODATA,
                  dtype: str = "float32", descriptions: list[str] | None = None) -> None:
    """2B (tek bant) veya 3B (bant, satır, sütun) diziyi sıkıştırılmış GeoTIFF olarak yazar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array if array.ndim == 3 else array[np.newaxis, ...]
    data = data.astype(dtype)
    if nodata is not None and np.issubdtype(data.dtype, np.floating):
        data = np.where(np.isfinite(data), data, nodata).astype(dtype)
    profile = {
        "driver": "GTiff", "height": data.shape[1], "width": data.shape[2],
        "count": data.shape[0], "dtype": dtype, "crs": crs, "transform": transform,
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            for i, desc in enumerate(descriptions, start=1):
                dst.set_band_description(i, desc)


def read_geotiff(path: Path, band: int = 1) -> tuple[np.ndarray, Affine, str]:
    """Tek bandı float32 olarak okur; nodata değerlerini NaN yapar."""
    with rasterio.open(path) as src:
        arr = src.read(band).astype("float32")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        return arr, src.transform, src.crs.to_string()


def align_to_template(src_path: Path, dst_path: Path, transform: Affine, width: int,
                      height: int, crs: str = config.CRS_UTM,
                      resampling: Resampling = Resampling.bilinear) -> None:
    """Harici bir rasteri (ör. GEE çıktısı) proje gridine yeniden örnekler ve yazar."""
    with rasterio.open(src_path) as src:
        count = src.count
        dst = np.full((count, height, width), np.nan, dtype="float32")
        for b in range(1, count + 1):
            reproject(
                source=rasterio.band(src, b), destination=dst[b - 1],
                dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                resampling=resampling,
            )
    write_geotiff(dst_path, dst if count > 1 else dst[0], transform, crs)


# ---------------------------------------------------------------------------
# Web haritası görüntü katmanları
# ---------------------------------------------------------------------------
def _to_web_mercator(array: np.ndarray, transform: Affine, crs: str,
                     max_size: int, resampling: Resampling) -> tuple[np.ndarray, list]:
    """Diziyi EPSG:3857'ye yeniden projekte eder; Leaflet sınırlarını döndürür."""
    bands = array if array.ndim == 3 else array[np.newaxis, ...]
    height, width = bands.shape[1:]
    left, top = transform.c, transform.f
    right, bottom = left + width * transform.a, top + height * transform.e
    dst_transform, dst_w, dst_h = calculate_default_transform(
        crs, config.CRS_WEB, width, height, left, bottom, right, top)
    scale = max(dst_w, dst_h) / max_size
    if scale > 1:
        dst_w, dst_h = int(dst_w / scale), int(dst_h / scale)
        dst_transform = dst_transform * Affine.scale(scale, scale)
    out = np.full((bands.shape[0], dst_h, dst_w), np.nan, dtype="float32")
    for i in range(bands.shape[0]):
        reproject(
            source=bands[i].astype("float32"), destination=out[i],
            src_transform=transform, src_crs=crs, src_nodata=np.nan,
            dst_transform=dst_transform, dst_crs=config.CRS_WEB, dst_nodata=np.nan,
            resampling=resampling,
        )
    w3857 = dst_transform.c
    n3857 = dst_transform.f
    e3857 = w3857 + dst_w * dst_transform.a
    s3857 = n3857 + dst_h * dst_transform.e
    west, south, east, north = transform_bounds(config.CRS_WEB, config.CRS_GEO,
                                                w3857, s3857, e3857, n3857)
    return out, [[south, west], [north, east]]


def classified_overlay(array: np.ndarray, transform: Affine, breaks: list[float],
                       hex_colors: list[str], out_png: Path,
                       crs: str = config.CRS_UTM, max_size: int = 900,
                       alpha: int = 200) -> list:
    """
    Sürekli bir rasteri sınıf aralıklarına (``breaks``) göre renklendirip
    Web Mercator PNG olarak kaydeder. Leaflet ``ImageOverlay`` sınırlarını döndürür.
    """
    web, bounds = _to_web_mercator(array, transform, crs, max_size, Resampling.nearest)
    values = web[0]
    rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
    valid = np.isfinite(values)
    cls = np.clip(np.digitize(values, breaks[1:-1]), 0, len(hex_colors) - 1)
    palette = np.array([[int(c * 255) for c in mcolors.to_rgb(h)] for h in hex_colors],
                       dtype=np.uint8)
    rgba[..., :3] = palette[cls]
    rgba[..., 3] = np.where(valid, alpha, 0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(out_png, optimize=True)
    return bounds


def rgb_overlay(rgb: np.ndarray, transform: Affine, out_png: Path,
                crs: str = config.CRS_UTM, max_size: int = 1000) -> list:
    """3 bantlı (uint8) RGB rasteri Web Mercator PNG olarak kaydeder (palet ile sıkıştırılmış)."""
    web, bounds = _to_web_mercator(rgb.astype("float32"), transform, crs, max_size,
                                   Resampling.bilinear)
    valid = np.all(np.isfinite(web), axis=0)
    img = np.zeros(web.shape[1:] + (4,), dtype=np.uint8)
    img[..., :3] = np.clip(np.nan_to_num(np.moveaxis(web, 0, -1)), 0, 255).astype(np.uint8)
    img[..., 3] = np.where(valid, 255, 0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).quantize(colors=192, method=Image.Quantize.FASTOCTREE).save(
        out_png, optimize=True)
    return bounds


def update_overlay_meta(key: str, entry: dict,
                        path: Path = config.OVERLAY_META_JSON) -> None:
    """``overlays.json`` içindeki tek bir görüntü katmanı kaydını günceller."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    meta[key] = entry
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
