"""
Google Earth Engine (GEE) Python API betiği — yalnızca VERİ HAZIRLAMA aşaması.

Görevler:
  * Gölbaşı için güncel Sentinel-2 SR (Harmonized) medyan kompoziti
    (sahne bulutluluğu < %20, SCL tabanlı bulut/gölge maskesi), ilçe sınırına kırpılmış
  * RGB görselleştirme (B4-B3-B2) -> GeoTIFF + PNG önizleme
  * Spektral indeksler: NDVI, NDBI, MNDWI
  * SRTM 30 m yükseklik ve eğim (derece)
  * Çıktılar EPSG:32636, 30 m -> doğrudan indirme veya Google Drive'a dışa aktarma

Web uygulaması bu modülü KULLANMAZ; ürettiği GeoTIFF'ler data/rasters/ altına
hizalanıp kopyalanır ve uygulama yalnızca bu yerel dosyaları okur.

Kullanım:
    pip install earthengine-api
    earthengine authenticate
    python src/gee_export.py --project <gcp-proje-id> --mode download
    python src/gee_export.py --project <gcp-proje-id> --mode drive   # büyük alanlar için
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import urllib.request
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SRTM_IMAGE = "USGS/SRTMGL1_003"
# Sentinel-2 SCL sınıfları: 3 bulut gölgesi, 8-9 bulut, 10 ince sirrus, 11 kar
SCL_MASK_CLASSES = [3, 8, 9, 10, 11]


def init_ee(project: str | None = None):
    """Earth Engine oturumunu başlatır; gerekirse kimlik doğrulama ister."""
    import ee

    try:
        ee.Initialize(project=project)
    except Exception:  # noqa: BLE001 — ilk kullanımda kimlik doğrulama gerekir
        ee.Authenticate()
        ee.Initialize(project=project)
    return ee


def golbasi_region(ee, boundary_lonlat=None):
    """İlçe sınırını ee.Geometry olarak döndürür (varsayılan: config'teki yaklaşık sınır)."""
    coords = boundary_lonlat or config.DISTRICT_BOUNDARY_LONLAT
    return ee.Geometry.Polygon([list(map(list, coords))], proj="EPSG:4326", geodesic=False)


def mask_s2_clouds(image):
    """SCL bandına göre bulut, gölge, sirrus ve karı maskeler; yansıtımı 0-1'e ölçekler."""
    import ee

    scl = image.select("SCL")
    mask = ee.Image(1)
    for cls in SCL_MASK_CLASSES:
        mask = mask.And(scl.neq(cls))
    return image.updateMask(mask).divide(10000).copyProperties(image, ["system:time_start"])


def sentinel2_composite(ee, region, start: str, end: str, max_cloud: float = 20.0):
    """Bulutluluğu ``max_cloud`` altındaki sahnelerden medyan kompozit üretir ve kırpar."""
    collection = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(mask_s2_clouds)
    )
    n_images = collection.size().getInfo()
    if n_images == 0:
        raise RuntimeError("Belirtilen tarih aralığında uygun Sentinel-2 sahnesi bulunamadı.")
    print(f"[GEE] {n_images} Sentinel-2 sahnesi kullanılıyor ({start} — {end}).")
    return collection.median().clip(region)


def rgb_visual(composite):
    """Gerçek renk (B4, B3, B2) 8-bit görselleştirme."""
    return composite.visualize(bands=["B4", "B3", "B2"], min=0.0, max=0.3, gamma=1.2)


def spectral_indices(composite):
    """NDVI, NDBI ve MNDWI bantlarını döndürür."""
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndbi = composite.normalizedDifference(["B11", "B8"]).rename("ndbi")
    mndwi = composite.normalizedDifference(["B3", "B11"]).rename("mndwi")
    return ndvi.addBands(ndbi).addBands(mndwi)


def srtm_layers(ee, region):
    """SRTM 30 m yükseklik (m) ve eğim (derece)."""
    dem = ee.Image(SRTM_IMAGE).select("elevation").clip(region)
    slope = ee.Terrain.slope(dem).rename("slope")
    return dem.rename("elevation").addBands(slope)


def download_geotiff(image, region, out_path: Path, scale: float = config.RASTER_RES_M,
                     crs: str = config.CRS_UTM) -> Path:
    """
    Görüntüyü ``getDownloadURL`` ile GeoTIFF olarak indirir.
    Not: GEE doğrudan indirmede ~50 MB sınırı vardır; aşılırsa ``--mode drive`` kullanın.
    """
    url = image.getDownloadURL({
        "region": region, "scale": scale, "crs": crs,
        "format": "GEO_TIFF", "filePerBand": False,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, out_path)  # noqa: S310 — GEE imzalı indirme URL'si
    print(f"[GEE] İndirildi: {out_path}")
    return out_path


def export_to_drive(ee, image, region, description: str, folder: str = "golbasi_gee",
                    scale: float = config.RASTER_RES_M, crs: str = config.CRS_UTM):
    """Görüntüyü Google Drive'a GeoTIFF olarak dışa aktaran görevi başlatır."""
    task = ee.batch.Export.image.toDrive(
        image=image, description=description, folder=folder, fileNamePrefix=description,
        region=region, scale=scale, crs=crs, maxPixels=1e10, fileFormat="GeoTIFF",
    )
    task.start()
    print(f"[GEE] Drive görevi başlatıldı: {description} (klasör: {folder})")
    return task


def save_thumbnail(image, region, out_png: Path, dimensions: int = 1600) -> Path:
    """RGB kompozitin PNG önizlemesini kaydeder (rapor / sunum için)."""
    url = image.getThumbURL({"region": region, "dimensions": dimensions, "format": "png"})
    out_png.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, out_png)  # noqa: S310
    print(f"[GEE] Önizleme kaydedildi: {out_png}")
    return out_png


def build_products(ee, region, start: str, end: str, max_cloud: float) -> dict:
    """Tüm GEE ürünlerini (ee.Image) sözlük olarak döndürür."""
    composite = sentinel2_composite(ee, region, start, end, max_cloud)
    idx = spectral_indices(composite)
    terrain = srtm_layers(ee, region)
    return {
        "s2_rgb": rgb_visual(composite),
        "ndvi": idx.select("ndvi").toFloat(),
        "ndbi": idx.select("ndbi").toFloat(),
        "mndwi": idx.select("mndwi").toFloat(),
        "elevation": terrain.select("elevation").toFloat(),
        "slope": terrain.select("slope").toFloat(),
    }


def run(project: str | None = None, mode: str = "download", start: str | None = None,
        end: str | None = None, max_cloud: float = 20.0,
        out_dir: Path = config.GEE_RAW_DIR) -> dict[str, Path]:
    """GEE ürünlerini indirir (``download``) veya Drive'a aktarır (``drive``)."""
    ee = init_ee(project)
    end = end or dt.date.today().isoformat()
    start = start or (dt.date.fromisoformat(end) - dt.timedelta(days=365)).isoformat()
    region = golbasi_region(ee)
    products = build_products(ee, region, start, end, max_cloud)

    paths: dict[str, Path] = {}
    for name, image in products.items():
        if mode == "drive":
            export_to_drive(ee, image, region, description=f"golbasi_{name}")
        else:
            paths[name] = download_geotiff(image, region, Path(out_dir) / f"{name}.tif")
    if mode != "drive":
        save_thumbnail(products["s2_rgb"], region, config.FIGURE_DIR / "s2_rgb_preview.png")
    else:
        print("[GEE] Drive görevleri tamamlanınca GeoTIFF'leri indirip şu komutu çalıştırın:\n"
              "      python src/data_prep.py --raster-dir <indirilen_klasör>")
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gölbaşı GEE Sentinel-2 / SRTM dışa aktarımı")
    parser.add_argument("--project", help="Google Cloud proje kimliği (GEE)")
    parser.add_argument("--mode", choices=["download", "drive"], default="download")
    parser.add_argument("--start", help="Başlangıç tarihi (YYYY-MM-DD), varsayılan: son 1 yıl")
    parser.add_argument("--end", help="Bitiş tarihi (YYYY-MM-DD), varsayılan: bugün")
    parser.add_argument("--max-cloud", type=float, default=20.0)
    args = parser.parse_args(argv)
    run(args.project, args.mode, args.start, args.end, args.max_cloud)


if __name__ == "__main__":
    main()
