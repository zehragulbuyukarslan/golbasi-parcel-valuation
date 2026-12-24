"""
AŞAMA 4 — Mekansal otokorelasyon analizi (PySAL / esda).

  * Global Moran's I  (unit_tl_m2 ve log dönüşümlü hâli): I, E[I], z-skoru, p-değeri
  * LISA (Local Moran's I) — HH sıcak nokta, LL soğuk nokta, HL/LH mekansal aykırılar
  * Statik LISA haritası (PNG) + interaktif Folium katmanı fonksiyonları

Çıktılar:
  reports/spatial_autocorrelation.json
  reports/figures/moran_scatter.png, reports/figures/lisa_clusters_map.png
  data/lisa_clusters.gpkg

Kullanım:
    python src/spatial_analysis.py --k 8 --permutations 999
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from esda.moran import Moran, Moran_Local  # noqa: E402
from libpysal.weights import KNN  # noqa: E402

from src import config  # noqa: E402
from src.reference_layers import load_layers  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="libpysal")

LISA_LABELS = {
    1: "HH — Sıcak nokta",
    2: "LH — Düşük-Yüksek aykırı",
    3: "LL — Soğuk nokta",
    4: "HL — Yüksek-Düşük aykırı",
    0: "Anlamsız",
}
LISA_COLORS = {
    "HH — Sıcak nokta": "#d7191c",
    "LH — Düşük-Yüksek aykırı": "#abd9e9",
    "LL — Soğuk nokta": "#2c7bb6",
    "HL — Yüksek-Düşük aykırı": "#fdae61",
    "Anlamsız": "#bdbdbd",
}


def load_points(path: Path = config.VALUE_POINTS_GPKG) -> gpd.GeoDataFrame:
    """Değer noktalarını UTM 36N olarak okur."""
    return gpd.read_file(path, layer="value_points").to_crs(config.CRS_UTM)


def build_weights(gdf: gpd.GeoDataFrame, k: int = 8):
    """K-en yakın komşu mekansal ağırlık matrisi (satır standartlaştırılmış)."""
    w = KNN.from_dataframe(gdf, k=k)
    w.transform = "r"
    return w


def global_morans_i(values: np.ndarray, w, permutations: int = 999,
                    seed: int = config.RANDOM_STATE) -> dict:
    """Global Moran's I istatistiğini (normal yaklaşım + permütasyon testi) döndürür."""
    np.random.seed(seed)
    mi = Moran(np.asarray(values, dtype=float), w, permutations=permutations)
    return {
        "I": float(mi.I),
        "expected_I": float(mi.EI),
        "z_norm": float(mi.z_norm),
        "p_norm": float(mi.p_norm),
        "z_sim": float(mi.z_sim),
        "p_sim": float(mi.p_sim),
        "permutations": permutations,
        "n": int(len(values)),
        "interpretation": interpret_moran(mi.I, mi.p_sim),
    }


def interpret_moran(moran_i: float, p: float, alpha: float = 0.05) -> str:
    """Moran's I sonucunu Türkçe olarak yorumlar."""
    if p >= alpha:
        return "Anlamlı mekansal otokorelasyon yok (rastgele dağılım reddedilemedi)."
    if moran_i > 0:
        return "Pozitif mekansal otokorelasyon: benzer değerler mekânda kümeleniyor."
    return "Negatif mekansal otokorelasyon: komşu değerler birbirinden farklı (dağınık desen)."


def local_morans_lisa(values: np.ndarray, w, permutations: int = 999, alpha: float = 0.05,
                      seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """
    LISA (Local Moran's I) hesaplar. Anlamlı (p_sim < alpha) gözlemler için
    küme sınıfı: HH (sıcak nokta), LL (soğuk nokta), HL / LH (mekansal aykırı).
    """
    lisa = Moran_Local(np.asarray(values, dtype=float), w, permutations=permutations,
                       seed=seed)
    sig = lisa.p_sim < alpha
    quadrant = np.where(sig, lisa.q, 0)
    return pd.DataFrame({
        "lisa_I": lisa.Is,
        "lisa_z": lisa.z_sim,
        "lisa_p": lisa.p_sim,
        "lisa_q": lisa.q,
        "lisa_cluster": [LISA_LABELS[int(q)] for q in quadrant],
    })


def plot_moran_scatter(values: np.ndarray, w, moran: dict, out_png: Path,
                       title: str = "Moran Saçılım Grafiği") -> Path:
    """Standartlaştırılmış değer vs mekansal gecikme saçılım grafiği."""
    z = (values - values.mean()) / values.std()
    lag = np.asarray(w.sparse @ z).ravel()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(z, lag, s=14, alpha=0.65, color="#3182bd", edgecolor="white", linewidth=0.3)
    b = np.polyfit(z, lag, 1)
    xs = np.linspace(z.min(), z.max(), 50)
    ax.plot(xs, np.polyval(b, xs), color="#d7191c", lw=2,
            label=f"Eğim = Moran's I ≈ {moran['I']:.3f}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Standartlaştırılmış log(TL/m²)")
    ax.set_ylabel("Mekansal gecikme (komşu ortalaması)")
    ax.set_title(f"{title}\nz = {moran['z_sim']:.2f}, p (permütasyon) = {moran['p_sim']:.4f}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def plot_lisa_map(gdf: gpd.GeoDataFrame, out_png: Path, layers: dict | None = None,
                  title: str = "LISA Sıcak/Soğuk Nokta Haritası — Arazi Birim Değeri") -> Path:
    """
    LISA kümelerini (HH/LL/HL/LH) ilçe sınırı ve göllerle birlikte statik harita olarak çizer.
    ``gdf`` içinde ``lisa_cluster`` sütunu bulunmalıdır.
    """
    layers = layers or load_layers()
    fig, ax = plt.subplots(figsize=(9, 10))
    layers["boundary"].boundary.plot(ax=ax, color="black", lw=1)
    layers["lakes"].plot(ax=ax, color="#9ecae1", edgecolor="#3182bd", lw=0.6)
    layers["main_roads"].plot(ax=ax, color="#636363", lw=0.8, alpha=0.7)
    for label, color in LISA_COLORS.items():
        sub = gdf[gdf["lisa_cluster"] == label]
        if len(sub):
            sub.plot(ax=ax, color=color, markersize=22 if label != "Anlamsız" else 10,
                     edgecolor="black" if label != "Anlamsız" else "none", linewidth=0.3,
                     label=f"{label} ({len(sub)})", zorder=3)
    xmin, ymin, xmax, ymax = layers["boundary"].total_bounds
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    ax.set_title(title)
    ax.set_xlabel("UTM 36N Doğu (m)")
    ax.set_ylabel("UTM 36N Kuzey (m)")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    ax.ticklabel_format(style="plain")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def lisa_folium_layer(gdf: gpd.GeoDataFrame, name: str = "LISA kümeleri"):
    """LISA kümelerini interaktif Folium FeatureGroup olarak döndürür (web DSS için)."""
    import folium

    g = gdf.to_crs(config.CRS_GEO)
    fg = folium.FeatureGroup(name=name)
    for _, r in g.iterrows():
        color = LISA_COLORS.get(r["lisa_cluster"], "#bdbdbd")
        folium.CircleMarker(
            location=[r.geometry.y, r.geometry.x],
            radius=6 if r["lisa_cluster"] != "Anlamsız" else 3,
            color="black", weight=0.5, fill=True, fill_color=color, fill_opacity=0.9,
            tooltip=(f"{r['point_id']} — {r['lisa_cluster']}<br>"
                     f"{r[config.TARGET]:,.0f} TL/m² (p={r['lisa_p']:.3f})"),
        ).add_to(fg)
    return fg


def run(k: int = 8, permutations: int = 999, alpha: float = 0.05) -> dict:
    gdf = load_points()
    w = build_weights(gdf, k=k)
    values = gdf[config.TARGET].to_numpy(dtype=float)
    log_values = np.log(values)

    results = {
        "weights": f"KNN (k={k}), satır standartlaştırılmış",
        "alpha": alpha,
        "unit_tl_m2": global_morans_i(values, w, permutations),
        "log_unit_tl_m2": global_morans_i(log_values, w, permutations),
    }

    lisa = local_morans_lisa(log_values, w, permutations, alpha)
    out = pd.concat([gdf.reset_index(drop=True), lisa], axis=1)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=config.CRS_UTM)
    if config.LISA_GPKG.exists():
        config.LISA_GPKG.unlink()
    out.to_file(config.LISA_GPKG, layer="lisa_clusters", driver="GPKG")
    results["lisa_counts"] = out["lisa_cluster"].value_counts().to_dict()

    plot_moran_scatter(log_values, w, results["log_unit_tl_m2"],
                       config.FIGURE_DIR / "moran_scatter.png")
    plot_lisa_map(out, config.FIGURE_DIR / "lisa_clusters_map.png")

    config.SPATIAL_STATS_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    m = results["unit_tl_m2"]
    print(f"Global Moran's I (TL/m²): I={m['I']:.4f}  z={m['z_sim']:.2f}  p={m['p_sim']:.4f}")
    m = results["log_unit_tl_m2"]
    print(f"Global Moran's I (log):   I={m['I']:.4f}  z={m['z_sim']:.2f}  p={m['p_sim']:.4f}")
    print(f"LISA kümeleri: {results['lisa_counts']}")
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Moran's I ve LISA analizi")
    p.add_argument("--k", type=int, default=8, help="KNN komşu sayısı")
    p.add_argument("--permutations", type=int, default=999)
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(argv)
    run(a.k, a.permutations, a.alpha)


if __name__ == "__main__":
    main()
