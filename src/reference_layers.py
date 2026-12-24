"""
Referans vektör katmanları (ilçe sınırı, göller, ana yollar, POI'ler).

İki kaynak desteklenir:
  1. ``config`` içindeki yaklaşık koordinatlar (varsayılan, tamamen çevrimdışı)
  2. OpenStreetMap (``osmnx`` ile, yalnızca veri hazırlama aşamasında)

Her iki durumda da sonuç ``data/vectors/reference_layers.gpkg`` dosyasına
EPSG:32636 (UTM 36N) olarak yazılır. Web uygulaması çalışma anında yalnızca
bu yerel GeoPackage'ı okur.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from src import config

LAYER_NAMES = [
    "boundary", "kizilay", "golbasi_center", "lakes", "main_roads",
    "universities", "hospitals",
]


def _gdf(records: list[dict], geoms: list) -> gpd.GeoDataFrame:
    """WGS84 kayıtlarından UTM GeoDataFrame üretir."""
    gdf = gpd.GeoDataFrame(pd.DataFrame(records), geometry=geoms, crs=config.CRS_GEO)
    return gdf.to_crs(config.CRS_UTM)


def build_from_config() -> dict[str, gpd.GeoDataFrame]:
    """``config`` içindeki yaklaşık koordinatlardan referans katmanları üretir."""
    layers = {
        "boundary": _gdf(
            [{"name": "Gölbaşı (yaklaşık sınır)", "source": "config_approx"}],
            [Polygon(config.DISTRICT_BOUNDARY_LONLAT)],
        ),
        "kizilay": _gdf([{"name": "Kızılay Meydanı"}], [Point(config.KIZILAY_LONLAT)]),
        "golbasi_center": _gdf(
            [{"name": "Gölbaşı İlçe Merkezi"}], [Point(config.GOLBASI_CENTER_LONLAT)]
        ),
        "lakes": _gdf(
            [{"name": n} for n in config.LAKES_LONLAT],
            [Polygon(c) for c in config.LAKES_LONLAT.values()],
        ),
        "main_roads": _gdf(
            [{"name": n} for n in config.MAIN_ROADS_LONLAT],
            [LineString(c) for c in config.MAIN_ROADS_LONLAT.values()],
        ),
        "universities": _gdf(
            [{"name": n} for n in config.UNIVERSITIES_LONLAT],
            [Point(c) for c in config.UNIVERSITIES_LONLAT.values()],
        ),
        "hospitals": _gdf(
            [{"name": n} for n in config.HOSPITALS_LONLAT],
            [Point(c) for c in config.HOSPITALS_LONLAT.values()],
        ),
    }
    return layers


def fetch_from_osm(place: str = "Gölbaşı, Ankara, Türkiye",
                   search_buffer_m: float = 12000.0) -> dict[str, gpd.GeoDataFrame]:
    """
    OpenStreetMap'ten gerçek geometrileri indirir (``pip install osmnx`` gerekir).

    Yalnızca veri hazırlama aşamasında çağrılır; web uygulaması OSM'ye
    bağlanmaz. İndirilemeyen katmanlar için ``config`` değerleri kullanılır.
    OSM verisi ODbL lisanslıdır: "© OpenStreetMap contributors".
    """
    import osmnx as ox  # isteğe bağlı bağımlılık

    fallback = build_from_config()
    layers = dict(fallback)

    boundary = ox.geocode_to_gdf(place).to_crs(config.CRS_UTM)
    boundary = boundary[["geometry"]].assign(name=place, source="osm")
    layers["boundary"] = boundary

    search_area = (
        gpd.GeoSeries(boundary.geometry.buffer(search_buffer_m), crs=config.CRS_UTM)
        .to_crs(config.CRS_GEO)
        .union_all()
    )

    def _features(tags: dict) -> gpd.GeoDataFrame:
        gdf = ox.features_from_polygon(search_area, tags=tags)
        gdf = gdf.reset_index()
        if "name" not in gdf.columns:
            gdf["name"] = None
        return gdf[["name", "geometry"]].to_crs(config.CRS_UTM)

    try:
        roads = _features({"highway": ["motorway", "trunk", "primary"]})
        roads = roads[roads.geom_type.isin(["LineString", "MultiLineString"])]
        if len(roads):
            layers["main_roads"] = roads.reset_index(drop=True)
    except Exception as exc:  # noqa: BLE001 — ağ/sorgu hataları yaklaşık katmana düşer
        print(f"[OSM] Ana yollar alınamadı, yaklaşık katman kullanılıyor: {exc}")

    try:
        water = _features({"natural": "water"})
        water = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]
        lakes = water[water["name"].fillna("").str.contains("Mogan|Eymir", case=False)]
        if len(lakes):
            layers["lakes"] = lakes.dissolve(by="name").reset_index()
    except Exception as exc:  # noqa: BLE001
        print(f"[OSM] Göller alınamadı, yaklaşık katman kullanılıyor: {exc}")

    for key, tags in (("hospitals", {"amenity": "hospital"}),
                      ("universities", {"amenity": "university"})):
        try:
            pois = _features(tags)
            pois = pois.assign(geometry=pois.geometry.representative_point())
            if key == "universities":
                names = pois["name"].fillna("")
                pois = pois[names.str.contains("Gölbaşı|Gazi|Ankara Üniversitesi", case=False)]
            if len(pois):
                layers[key] = pois.reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[OSM] {key} alınamadı, yaklaşık katman kullanılıyor: {exc}")

    return layers


def save_layers(layers: dict[str, gpd.GeoDataFrame],
                path: Path = config.REFERENCE_GPKG) -> None:
    """Katmanları tek bir GeoPackage'a (her biri ayrı layer) yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for name in LAYER_NAMES:
        layers[name].to_crs(config.CRS_UTM).to_file(path, layer=name, driver="GPKG")


def load_layers(path: Path = config.REFERENCE_GPKG) -> dict[str, gpd.GeoDataFrame]:
    """GeoPackage'tan katmanları okur; dosya yoksa yaklaşık katmanları üretip kaydeder."""
    if not path.exists():
        save_layers(build_from_config(), path)
    return {name: gpd.read_file(path, layer=name).to_crs(config.CRS_UTM)
            for name in LAYER_NAMES}
