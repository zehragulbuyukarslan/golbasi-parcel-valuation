"""
Uçtan uca veri + model hattı (Aşama 1 → 6).

    python run_pipeline.py                       # sentetik demo (çevrimdışı)
    python run_pipeline.py --listings ilan.csv   # gerçek ilan verisiyle
    python run_pipeline.py --use-gee --gee-project <id> --use-osm

Ardından web uygulaması:  streamlit run app.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src import data_prep, predict_grid, spatial_analysis, train_ml


def main() -> None:
    p = argparse.ArgumentParser(description="Gölbaşı arazi değerleme — tam hat")
    p.add_argument("--n-listings", type=int, default=350)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--listings", type=Path, help="Gerçek ilan dosyası (CSV/GeoJSON/GPKG)")
    p.add_argument("--use-gee", action="store_true")
    p.add_argument("--gee-project")
    p.add_argument("--raster-dir", type=Path)
    p.add_argument("--use-osm", action="store_true")
    p.add_argument("--boundary", type=Path)
    p.add_argument("--keep-registry", action="store_true",
                   help="Önceki model sürümlerini silme (varsayılan: temiz kayıt)")
    a = p.parse_args()

    t0 = time.time()
    print("=" * 70 + "\nAŞAMA 1-3 | Veri hazırlama ve öznitelik mühendisliği\n" + "=" * 70)
    data_prep.run(a.n_listings, a.seed, a.listings, a.use_gee, a.gee_project, a.raster_dir,
                  a.use_osm, a.boundary)
    print("=" * 70 + "\nAŞAMA 4 | Mekansal otokorelasyon (Moran's I, LISA)\n" + "=" * 70)
    spatial_analysis.run()
    print("=" * 70 + "\nAŞAMA 5 | ML eğitimi, Spatial Block CV, SHAP\n" + "=" * 70)
    train_ml.run(reset_registry=not a.keep_registry)
    print("=" * 70 + "\nAŞAMA 6 | 30 m grid arazi değer haritası\n" + "=" * 70)
    predict_grid.run()
    print(f"\nTamamlandı ({time.time() - t0:.0f} sn). Web DSS: streamlit run app.py")


if __name__ == "__main__":
    main()
