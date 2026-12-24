"""
AŞAMA 7 — Ankara Gölbaşı Arazi Değerleme Web GIS Karar Destek Sistemi (DSS).

Çalıştırma:
    streamlit run app.py

Mimari (STANDALONE BACKEND):
    Tüm öznitelik sorguları ve tahminler yerel dosyalar üzerinden yapılır:
      data/rasters/*.tif            — NDVI, NDBI, MNDWI, yükseklik, eğim, uzaklık rasterleri
      data/vectors/*.gpkg           — ilçe sınırı, göller, yollar, POI'ler
      data/value_points.gpkg        — ilan noktaları
      models/                       — eğitilmiş modeller ve sürüm kaydı
    Çalışma anında GEE, Google Maps vb. hiçbir harici servise istek atılmaz.
    OpenStreetMap karo altlığı yalnızca görsel ve isteğe bağlıdır ("Çevrimdışı mod").

Modüller:
    1. Değer Haritası & ±%15 Adil Fiyat Kontrolü (haritaya tıkla -> tahmin)
    2. Arama & Filtreleme
    3. Senaryo Analizi (What-If)
    4. Fiyat İndeksi Haritası (Gölbaşı medyanı = 100)
    5. Modeli Yerelde Yeniden Eğitme (sürümleme + doğruluk değişimi)
    6. Mekansal Analiz & Model Raporu (Moran's I, LISA, SHAP, Spatial CV)
"""
from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src import config
from src.features import (
    FeatureExtractor, build_feature_table, encode_features, lonlat_to_utm,
)
from src.model_utils import (
    ModelRegistry, evaluate_model, fair_price_check, fair_price_labels, make_bundle,
    predict_unit_price, spatial_block_folds,
)
from src.spatial_analysis import LISA_COLORS, lisa_folium_layer

st.set_page_config(page_title="Gölbaşı Arazi Değerleme DSS", page_icon="🗺️", layout="wide")

MAP_CENTER = (39.70, 32.84)
MAP_ZOOM = 10
GABARI_OPTIONS = [6.5, 9.5, 12.5, 15.5, 18.5, 21.5, 30.5]
TYPICAL_PROFILE = {
    "Konut": {"kaks": 1.00, "gabari": 9.5, "alan": 500.0},
    "Ticari": {"kaks": 1.50, "gabari": 12.5, "alan": 1500.0},
    "Bağ/Bahçe": {"kaks": 0.05, "gabari": 6.5, "alan": 3500.0},
}
FAIR_COLORS = {"Underpriced (Fırsat)": "#1a9641", "Fair Price (Adil)": "#2b83ba",
               "Overpriced (Pahalı)": "#d7191c"}

CSS = """
<style>
.dss-header {background: linear-gradient(90deg,#0b3d5c,#1f6f8b); color:#fff;
  padding:14px 22px; border-radius:10px; margin-bottom:6px}
.dss-title {font-size:1.40rem; font-weight:700; letter-spacing:.2px}
.dss-sub {font-size:.92rem; opacity:.92}
.dss-meta {font-size:.80rem; opacity:.88; margin-top:6px; line-height:1.45}
.dss-footer {margin-top:28px; padding:12px 16px; border-top:1px solid rgba(128,128,128,.35);
  font-size:.80rem; opacity:.85; line-height:1.5}
.dss-disclaimer {font-weight:600; color:#b35806}
.fair-badge {display:inline-block; padding:8px 18px; border-radius:999px; color:#fff;
  font-weight:700; font-size:1.05rem}
.legend-row {display:flex; align-items:center; font-size:.78rem; margin:1px 0}
.legend-sw {width:22px; height:12px; margin-right:8px; border:1px solid rgba(0,0,0,.25)}
</style>
"""


# ===========================================================================
# Yardımcılar
# ===========================================================================
def tl(value: float, suffix: str = " TL") -> str:
    """Türkçe binlik ayraçlı TL biçimi: 1.234.567 TL"""
    return f"{value:,.0f}".replace(",", ".") + suffix


def render_header() -> None:
    students = " · ".join(f"{name} ({no})" for name, no in config.STUDENTS)
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"""
<div class="dss-header">
  <div class="dss-title">{config.PROJECT_TITLE}</div>
  <div class="dss-sub">{config.PROJECT_SUBTITLE}</div>
  <div class="dss-meta"><b>Öğrenciler:</b> {students}<br>
  <b>Danışman:</b> {config.ADVISOR} &nbsp;|&nbsp; {config.INSTITUTION}</div>
</div>""", unsafe_allow_html=True)


def render_footer(meta: dict | None) -> None:
    data_note = ""
    if meta and meta.get("listing_source") == "synthetic":
        data_note = ("Gösterilen ilan verileri ve uzaktan algılama katmanları <b>sentetik "
                     "(simüle)</b> verilerdir; gerçek piyasa değerlerini temsil etmez. ")
    st.markdown(f"""
<div class="dss-footer">
  <span class="dss-disclaimer">⚠️ Yasal Uyarı: {config.DISCLAIMER}</span><br>
  {data_note}Tüm analizler yerel GeoTIFF / GeoPackage katmanları üzerinden çalışır
  (EPSG:32636). Çevrimiçi altlık kullanıldığında harita karoları © OpenStreetMap katkıcıları.<br>
  {config.PROJECT_TITLE} — Danışman: {config.ADVISOR}
</div>""", unsafe_allow_html=True)


def render_legend(meta: dict, title: str | None = None) -> None:
    """Sınıflandırılmış raster katmanı için HTML lejant."""
    breaks, colors = meta["breaks"], meta["colors"]
    rows = "".join(
        f'<div class="legend-row"><div class="legend-sw" style="background:{c}"></div>'
        f'{breaks[i]:,.0f} – {breaks[i + 1]:,.0f}</div>'.replace(",", ".")
        for i, c in enumerate(colors))
    st.markdown(f"**{title or meta['label']}**" + rows, unsafe_allow_html=True)


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# ===========================================================================
# Önbellekli veri yükleyiciler (tamamı yerel dosyalar)
# ===========================================================================
@st.cache_resource(show_spinner="Yerel raster ve vektör katmanları yükleniyor ...")
def get_extractor() -> FeatureExtractor:
    return FeatureExtractor()


@st.cache_resource(show_spinner="Model yükleniyor ...")
def get_bundle(version: str) -> dict:
    return ModelRegistry().load_bundle(version)


@st.cache_data(show_spinner=False)
def load_value_points(_mtime: float) -> pd.DataFrame:
    gdf = gpd.read_file(config.VALUE_POINTS_GPKG, layer="value_points")
    return pd.DataFrame(gdf.drop(columns="geometry"))


@st.cache_data(show_spinner=False)
def load_regression(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.REGRESSION_CSV)


@st.cache_data(show_spinner=False)
def load_json(path_str: str, _mtime: float) -> dict:
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def reference_geojson(_mtime: float) -> dict[str, str]:
    layers = get_extractor().layers
    return {k: v.to_crs(config.CRS_GEO).to_json() for k, v in layers.items()}


@st.cache_data(show_spinner=False)
def load_index_grid(_mtime: float) -> gpd.GeoDataFrame:
    return gpd.read_file(config.PRICE_INDEX_GRID_GEOJSON)


@st.cache_data(show_spinner=False)
def load_lisa(_mtime: float) -> gpd.GeoDataFrame:
    return gpd.read_file(config.LISA_GPKG, layer="lisa_clusters")


def overlay_meta() -> dict:
    return load_json(str(config.OVERLAY_META_JSON), file_mtime(config.OVERLAY_META_JSON))


def dataset_meta() -> dict:
    return load_json(str(config.DATASET_META_JSON), file_mtime(config.DATASET_META_JSON))


# ===========================================================================
# Harita oluşturma
# ===========================================================================
def add_image_overlay(m: folium.Map, key: str, name: str, opacity: float = 0.72,
                      show: bool = True) -> None:
    meta = overlay_meta().get(key)
    if not meta:
        return
    folium.raster_layers.ImageOverlay(
        image=str(config.OVERLAY_DIR / meta["png"]), bounds=meta["bounds"], opacity=opacity,
        name=name, show=show, interactive=False,
    ).add_to(m)


def add_reference_layers(m: folium.Map) -> None:
    gj = reference_geojson(file_mtime(config.REFERENCE_GPKG))
    folium.GeoJson(gj["boundary"], name="Gölbaşı ilçe sınırı",
                   style_function=lambda _: {"color": "#111", "weight": 2, "fill": False},
                   ).add_to(m)
    folium.GeoJson(gj["lakes"], name="Mogan & Eymir gölleri",
                   style_function=lambda _: {"color": "#2171b5", "weight": 1,
                                             "fillColor": "#6baed6", "fillOpacity": 0.7},
                   tooltip=folium.GeoJsonTooltip(fields=["name"], labels=False)).add_to(m)
    folium.GeoJson(gj["main_roads"], name="Ana yollar",
                   style_function=lambda _: {"color": "#444", "weight": 2.5, "opacity": 0.8},
                   tooltip=folium.GeoJsonTooltip(fields=["name"], labels=False)).add_to(m)
    pois = folium.FeatureGroup(name="Üniversite & hastane", show=True)
    for key, color in (("universities", "#6a51a3"), ("hospitals", "#cb181d")):
        for feat in json.loads(gj[key])["features"]:
            lon, lat = feat["geometry"]["coordinates"][:2]
            folium.CircleMarker([lat, lon], radius=6, color="white", weight=1.5, fill=True,
                                fill_color=color, fill_opacity=1,
                                tooltip=feat["properties"].get("name")).add_to(pois)
    pois.add_to(m)


def make_map(overlays: tuple[tuple[str, str], ...] = (), center=MAP_CENTER,
             zoom: int = MAP_ZOOM) -> folium.Map:
    """Yerel katmanlarla temel Folium haritası (isteğe bağlı OSM altlık)."""
    offline = st.session_state.get("offline", False)
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True,
                   prefer_canvas=True)
    if not offline:
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap (çevrimiçi altlık)").add_to(m)
    if offline or st.session_state.get("show_s2", False):
        add_image_overlay(m, "s2_rgb", "Sentinel-2 RGB (yerel GeoTIFF)", opacity=1.0)
    for key, name in overlays:
        add_image_overlay(m, key, name)
    add_reference_layers(m)
    return m


def listing_layer(df: pd.DataFrame, color_by: str = "unit", name: str = "İlan noktaları",
                  radius: int = 4) -> folium.FeatureGroup:
    """İlan noktalarını birim değer sınıfına veya adil fiyat etiketine göre renklendirir."""
    fg = folium.FeatureGroup(name=name)
    lv = overlay_meta().get("land_value")
    breaks = lv["breaks"] if lv else list(np.quantile(df[config.TARGET], np.linspace(0, 1, 11)))
    colors = lv["colors"] if lv else ["#fd8d3c"] * 10
    for _, r in df.iterrows():
        if color_by == "fair" and isinstance(r.get("fair_price_label"), str):
            color = FAIR_COLORS.get(r["fair_price_label"], "#777")
        else:
            idx = int(np.clip(np.digitize(r[config.TARGET], breaks[1:-1]), 0, len(colors) - 1))
            color = colors[idx]
        tip = (f"<b>{r['point_id']}</b> — {r['imar_durumu']}<br>"
               f"{tl(r['fiyat_tl'])} · {tl(r['alan_m2'], ' m²')}<br>"
               f"<b>{tl(r[config.TARGET], ' TL/m²')}</b> · KAKS {r['kaks_emsal']:.2f} · "
               f"{r['tapu_durumu']}")
        if isinstance(r.get("fair_price_label"), str):
            tip += f"<br>Model (OOF): {tl(r['oof_pred_tl_m2'], ' TL/m²')} → {r['fair_price_label']}"
        folium.CircleMarker([r["latitude"], r["longitude"]], radius=radius, color="#222",
                            weight=0.6, fill=True, fill_color=color, fill_opacity=0.9,
                            tooltip=tip).add_to(fg)
    return fg


# ===========================================================================
# Tahmin yardımcıları
# ===========================================================================
def current_profile() -> dict:
    return {
        "imar_durumu": st.session_state.get("p_imar", "Konut"),
        "alan_m2": float(st.session_state.get("p_alan", 500.0)),
        "kaks_emsal": float(st.session_state.get("p_kaks", 1.0)),
        "gabari": float(st.session_state.get("p_gabari", 9.5)),
        "tapu_durumu": st.session_state.get("p_tapu", "Müstakil"),
    }


def predict_rows(bundle: dict, profile_rows: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    """Parsel profili + mekansal öznitelik tablolarından TL/m² tahmini."""
    rows = pd.concat([profile_rows.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    return predict_unit_price(bundle, encode_features(rows))


def on_imar_change() -> None:
    """İmar değiştiğinde KAKS/gabari/alanı tipik değerlere çeker."""
    t = TYPICAL_PROFILE[st.session_state["p_imar"]]
    st.session_state["p_kaks"] = t["kaks"]
    st.session_state["p_gabari"] = t["gabari"]
    st.session_state["p_alan"] = t["alan"]


def points_with_oof(registry: ModelRegistry, bundle: dict) -> tuple[pd.DataFrame, str]:
    """İlan noktalarına aktif modelin katlar dışı (OOF) tahminlerini ekler."""
    vp = load_value_points(file_mtime(config.VALUE_POINTS_GPKG)).copy()
    oof = registry.load_oof()
    if oof is not None and "point_id" in oof:
        vp = vp.merge(oof[["point_id", "oof_pred_tl_m2"]], on="point_id", how="left")
    else:
        vp["oof_pred_tl_m2"] = np.nan
    source = "Spatial CV OOF"
    missing = vp["oof_pred_tl_m2"].isna()
    if missing.any():
        prof = vp.loc[missing, config.LISTING_FEATURES]
        feats = vp.loc[missing, config.RS_FEATURES + config.GIS_FEATURES]
        vp.loc[missing, "oof_pred_tl_m2"] = predict_rows(bundle, prof, feats)
        source = "Spatial CV OOF + örneklem içi tahmin"
    vp["fair_price_label"] = fair_price_labels(vp[config.TARGET] / vp["oof_pred_tl_m2"])
    return vp, source


# ===========================================================================
# SAYFA 1 — Değer haritası & adil fiyat kontrolü
# ===========================================================================
def page_valuation(fx: FeatureExtractor, bundle: dict) -> None:
    st.subheader("🗺️ İnteraktif Değer Haritası & ±%15 Adil Fiyat Kontrolü")
    st.caption("Haritada herhangi bir noktaya tıklayın: öznitelikler yerel GeoTIFF/GeoPackage "
               "katmanlarından çıkarılır ve aktif ML modeli birim değeri tahmin eder.")
    lv = overlay_meta().get("land_value", {})
    col_map, col_panel = st.columns([3, 2], gap="medium")

    with col_map:
        show_points = st.toggle("İlan noktalarını göster", value=True, key="show_points_val")
        m = make_map(overlays=(("land_value", "Tahmini arazi değeri (30 m grid)"),))
        if show_points:
            vp = load_value_points(file_mtime(config.VALUE_POINTS_GPKG))
            listing_layer(vp, radius=3).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)

        marker = folium.FeatureGroup(name="Seçilen nokta")
        if "clicked" in st.session_state:
            lat, lon = st.session_state["clicked"]
            folium.Marker([lat, lon], tooltip="Seçilen nokta",
                          icon=folium.DivIcon(html='<div style="font-size:26px;'
                                              'transform:translate(-8px,-26px)">📍</div>')
                          ).add_to(marker)
        out = st_folium(m, key="valuation_map", height=600, use_container_width=True,
                        returned_objects=["last_clicked"], feature_group_to_add=marker)
        if out and out.get("last_clicked"):
            new = (round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6))
            if st.session_state.get("clicked") != new:
                st.session_state["clicked"] = new
                st.rerun()
        if lv:
            with st.expander("Lejant ve grid bilgisi", expanded=False):
                render_legend(lv)
                p = lv["profile"]
                st.caption(
                    f"Grid haritası standart parsel profiliyle üretildi: {p['imar_durumu']}, "
                    f"KAKS {p['kaks_emsal']}, gabari {p['gabari']} m, {p['alan_m2']:.0f} m², "
                    f"{p['tapu_durumu']} — model {lv['model_name']} ({lv['model_version']}).")

    with col_panel:
        st.markdown("##### 1) Parsel profili")
        c1, c2 = st.columns(2)
        c1.selectbox("İmar durumu", config.IMAR_CLASSES, key="p_imar", on_change=on_imar_change)
        c2.radio("Tapu durumu", config.TAPU_CLASSES, key="p_tapu", horizontal=True)
        c1.number_input("Parsel alanı (m²)", 50.0, 100000.0, step=50.0, key="p_alan")
        c2.number_input("KAKS / Emsal", 0.0, 5.0, step=0.05, key="p_kaks", format="%.2f")
        c1.select_slider("Gabari (m)", GABARI_OPTIONS, key="p_gabari")

        with st.expander("📌 Koordinatla nokta seç"):
            cc1, cc2 = st.columns(2)
            lat_in = cc1.number_input("Enlem", 39.40, 40.00, 39.7950, 0.0005, format="%.5f")
            lon_in = cc2.number_input("Boylam", 32.50, 33.20, 32.8150, 0.0005, format="%.5f")
            if st.button("Bu koordinatı kullan", width="stretch"):
                st.session_state["clicked"] = (lat_in, lon_in)
                st.rerun()

        st.markdown("##### 2) İlan fiyatı (isteğe bağlı)")
        listing_price = st.number_input("İlandaki toplam fiyat (TL)", 0.0, 5e10, 0.0,
                                        step=100000.0, format="%.0f",
                                        help="Girildiğinde ±%15 adil fiyat kontrolü yapılır.")

        st.markdown("##### 3) Sonuç")
        if "clicked" not in st.session_state:
            st.info("Tahmin için haritada bir noktaya tıklayın.")
            return
        lat, lon = st.session_state["clicked"]
        x, y = lonlat_to_utm([lon], [lat])
        if not fx.inside_study_area(x, y)[0]:
            st.warning(f"Seçilen nokta ({lat:.5f}, {lon:.5f}) Gölbaşı çalışma alanı dışında "
                       "veya göl yüzeyinde. Lütfen ilçe sınırı içinde kara üzerinde bir nokta "
                       "seçin.")
            return

        profile = current_profile()
        feats = fx.compute_lonlat([lon], [lat])
        unit = float(predict_rows(bundle, pd.DataFrame([profile]), feats)[0])
        total = unit * profile["alan_m2"]
        ref_unit = float(predict_rows(bundle, pd.DataFrame([config.REFERENCE_PARCEL]), feats)[0])
        median = lv.get("median_tl_m2")
        mape = bundle.get("metrics", {}).get("spatial_mape")

        st.caption(f"📍 {lat:.5f}, {lon:.5f} — model: {bundle['model_name']} ({bundle['version']})")
        m1, m2 = st.columns(2)
        m1.metric("Tahmini birim değer (TL/m²)", tl(unit, ""))
        m2.metric("Toplam parsel değeri (TL)", tl(total, ""))
        if median:
            m1.metric("Konum fiyat indeksi", f"{ref_unit / median * 100:.0f}",
                      help="Standart parsel profiliyle bu konumun değeri / Gölbaşı medyanı × 100")
        if mape:
            m2.metric("Tipik model hatası", f"±%{mape:.0f}",
                      help="Spatial Block CV ortalama mutlak yüzde hata (MAPE)")

        if listing_price > 0:
            res = fair_price_check(listing_price, total)
            st.markdown(
                f'<span class="fair-badge" style="background:{res["color"]}">'
                f'{res["label"]} — {res["label_tr"]}</span>', unsafe_allow_html=True)
            st.write(f"İlan fiyatı tahminin **%{res['ratio'] * 100:.0f}**'i "
                     f"({res['diff_pct']:+.1f}%). Adil fiyat bandı (±%15): "
                     f"**{tl(res['band_low'])} – {tl(res['band_high'])}**")
            st.bar_chart(pd.DataFrame(
                {"TL": [res["band_low"], total, res["band_high"], listing_price]},
                index=["Bant alt (−%15)", "Model tahmini", "Bant üst (+%15)", "İlan fiyatı"]),
                horizontal=True, height=200, sort=False)

        with st.expander("Bu noktadaki öznitelikler (yerel katmanlardan)"):
            row = pd.concat([pd.DataFrame([profile]), feats], axis=1).T.reset_index()
            row.columns = ["Öznitelik", "Değer"]
            row["Öznitelik"] = row["Öznitelik"].map(lambda k: config.FEATURE_LABELS_TR.get(k, k))
            row["Değer"] = row["Değer"].map(lambda v: f"{v:,.3f}" if isinstance(v, float) else v)
            st.dataframe(row, hide_index=True)


# ===========================================================================
# SAYFA 2 — Arama & filtreleme
# ===========================================================================
def page_filter(registry: ModelRegistry, bundle: dict) -> None:
    st.subheader("🔎 Arama ve Filtreleme")
    vp, src = points_with_oof(registry, bundle)
    st.caption(f"Filtreler haritayı canlı günceller. Fiyat durumu etiketi: ilan TL/m² ÷ model "
               f"tahmini ({src}), ±%15 bandı.")

    f1, f2, f3 = st.columns(3)
    price_max = float(np.ceil(vp["fiyat_tl"].max() / 1e6))
    budget = f1.slider("Bütçe (milyon TL)", 0.0, price_max, (0.0, price_max), 0.5)
    area_max = float(np.ceil(vp["alan_m2"].max() / 100) * 100)
    area = f2.slider("Parsel alanı (m²)", 0.0, area_max, (0.0, area_max), 50.0)
    kaks_max = float(max(3.0, vp["kaks_emsal"].max()))
    kaks = f3.slider("KAKS / Emsal", 0.0, kaks_max, (0.0, kaks_max), 0.05)
    g1, g2, g3, g4 = st.columns([2, 2, 3, 2])
    imar = g1.multiselect("İmar durumu", config.IMAR_CLASSES, default=config.IMAR_CLASSES)
    tapu = g2.multiselect("Tapu", config.TAPU_CLASSES, default=config.TAPU_CLASSES)
    fair = g3.multiselect("Fiyat durumu", list(FAIR_COLORS), default=list(FAIR_COLORS))
    color_by = g4.radio("Renklendirme", ["Birim değer", "Fiyat durumu"], horizontal=False)

    q = vp[
        vp["fiyat_tl"].between(budget[0] * 1e6, budget[1] * 1e6)
        & vp["alan_m2"].between(*area) & vp["kaks_emsal"].between(*kaks)
        & vp["imar_durumu"].isin(imar) & vp["tapu_durumu"].isin(tapu)
        & vp["fair_price_label"].isin(fair)
    ]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Eşleşen ilan", f"{len(q)} / {len(vp)}")
    k2.metric("Medyan birim fiyat", tl(q[config.TARGET].median(), " TL/m²") if len(q) else "—")
    k3.metric("Medyan toplam fiyat", tl(q["fiyat_tl"].median()) if len(q) else "—")
    k4.metric("Fırsat ilanı", int((q["fair_price_label"] == "Underpriced (Fırsat)").sum()))

    m = make_map()
    if len(q):
        listing_layer(q, "fair" if color_by == "Fiyat durumu" else "unit",
                      name="Filtrelenmiş ilanlar", radius=6).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, key="filter_map", height=520, use_container_width=True, returned_objects=[])
    if color_by == "Fiyat durumu":
        st.markdown(" ".join(f'<span class="fair-badge" style="background:{c};font-size:.8rem;'
                             f'padding:3px 10px">{k}</span>' for k, c in FAIR_COLORS.items()),
                    unsafe_allow_html=True)
    elif overlay_meta().get("land_value"):
        with st.expander("Lejant"):
            render_legend(overlay_meta()["land_value"], "İlan birim değeri (TL/m²)")

    cols = ["point_id", "ilan_tarihi", "imar_durumu", "alan_m2", "fiyat_tl", config.TARGET,
            "oof_pred_tl_m2", "fair_price_label", "kaks_emsal", "gabari", "tapu_durumu",
            "latitude", "longitude"]
    table = q[cols].sort_values(config.TARGET, ascending=False)
    table = table.round({config.TARGET: 0, "oof_pred_tl_m2": 0})
    st.dataframe(table, hide_index=True, height=320, column_config={
        "fiyat_tl": st.column_config.NumberColumn("Fiyat (TL)", format="localized"),
        config.TARGET: st.column_config.NumberColumn("TL/m²", format="localized"),
        "oof_pred_tl_m2": st.column_config.NumberColumn("Model TL/m²", format="localized"),
        "fair_price_label": "Fiyat durumu",
    })
    st.download_button("⬇️ Filtrelenmiş ilanları indir (CSV)",
                       table.to_csv(index=False).encode("utf-8"), "golbasi_filtre.csv",
                       "text/csv")


# ===========================================================================
# SAYFA 3 — Senaryo analizi (What-If)
# ===========================================================================
def page_scenario(fx: FeatureExtractor, bundle: dict) -> None:
    st.subheader("🧪 Senaryo Analizi (What-If)")
    st.caption("Plan ve altyapı değişikliklerinin tahmini değere etkisini simüle edin. "
               "Ağaç tabanlı modeller eğitim aralığı dışına ekstrapolasyon yapmaz; uç "
               "senaryolarda etki doygunluğa ulaşabilir.")
    vp = load_value_points(file_mtime(config.VALUE_POINTS_GPKG))

    options = ["Kayıtlı bir ilan"]
    if "clicked" in st.session_state:
        options.append("Haritada seçilen son nokta")
    src = st.radio("Senaryo konumu", options, horizontal=True)
    if src == "Kayıtlı bir ilan":
        labels = {r.point_id: f"{r.point_id} — {r.imar_durumu} — {tl(r.unit_tl_m2, ' TL/m²')}"
                  for r in vp.itertuples()}
        pid = st.selectbox("İlan", list(labels), format_func=labels.get)
        r = vp[vp["point_id"] == pid].iloc[0]
        lat, lon = float(r["latitude"]), float(r["longitude"])
        base_profile = {k: r[k] for k in config.LISTING_FEATURES}
    else:
        lat, lon = st.session_state["clicked"]
        base_profile = current_profile()
        st.caption("Parsel profili Değer Haritası sayfasındaki girdilerden alınır.")

    x, y = lonlat_to_utm([lon], [lat])
    if not fx.inside_study_area(x, y)[0]:
        st.warning("Seçilen nokta çalışma alanı dışında; lütfen Değer Haritası sayfasında "
                   "ilçe içinde bir nokta seçin.")
        return
    base_feats = fx.compute_lonlat([lon], [lat])
    b = base_feats.iloc[0]

    st.markdown("---")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### 📐 İmar parametreleri")
        new_imar = st.selectbox("İmar durumu", config.IMAR_CLASSES,
                                index=config.IMAR_CLASSES.index(base_profile["imar_durumu"]))
        new_kaks = st.slider("KAKS / Emsal (emsal artışı)", 0.05, 3.0,
                             float(round(base_profile["kaks_emsal"], 2)), 0.05)
        gab_opts = sorted(set(GABARI_OPTIONS) | {float(base_profile["gabari"])})
        new_gabari = st.select_slider("Gabari (m)", gab_opts, value=float(base_profile["gabari"]))
    with c2:
        st.markdown("##### 🏗️ Altyapı ve çevre")
        metro = st.slider("🚇 Yeni metro / raylı sistem — Kızılay'a efektif erişim mesafesi "
                          "kısalması (%)", 0, 60, 0, 5)
        road_max = int(max(5000, np.ceil(b["dist_to_main_road_m"] / 100) * 100))
        road_default = int(b["dist_to_main_road_m"] // 10 * 10)
        new_road = st.slider("🛣️ Yeni bağlantı yolu — ana yola uzaklık (m)", 0, road_max,
                             road_default, 10)
        park = st.slider("🌳 Park / yeşil alan yapılırsa — NDVI artışı", 0.0, 0.40, 0.0, 0.05)
        hosp_max = int(max(10000, np.ceil(b["dist_to_hospital_m"] / 100) * 100))
        hosp_default = int(b["dist_to_hospital_m"] // 10 * 10)
        new_hosp = st.slider("🏥 Yeni hastane — hastaneye uzaklık (m)", 0, hosp_max,
                             hosp_default, 10)

    levers = {
        "İmar değişikliği": ({"imar_durumu": new_imar}, {}),
        "KAKS / emsal": ({"kaks_emsal": new_kaks}, {}),
        "Gabari": ({"gabari": new_gabari}, {}),
        "Metro (Kızılay erişimi)": (
            {}, {"dist_to_kizilay_m": b["dist_to_kizilay_m"] * (1 - metro / 100)}),
        "Yeni yol": ({}, {"dist_to_main_road_m": float(new_road)}
                     if new_road != road_default else {}),
        "Park (NDVI↑, NDBI↓)": ({}, {"ndvi": min(b["ndvi"] + park, 1.0),
                                     "ndbi": max(b["ndbi"] - park * 0.5, -1.0)}),
        "Yeni hastane": ({}, {"dist_to_hospital_m": float(new_hosp)}
                         if new_hosp != hosp_default else {}),
    }

    def scenario(prof_changes: dict, feat_changes: dict) -> float:
        prof = {**base_profile, **prof_changes}
        feats = base_feats.copy()
        for k, v in feat_changes.items():
            feats[k] = v
        return float(predict_rows(bundle, pd.DataFrame([prof]), feats)[0])

    base_unit = scenario({}, {})
    all_prof = {k: v for p, _ in levers.values() for k, v in p.items()}
    all_feat = {k: v for _, f in levers.values() for k, v in f.items()}
    scen_unit = scenario(all_prof, all_feat)
    alan = float(base_profile["alan_m2"])

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    r1.metric("Mevcut tahmin", tl(base_unit, " TL/m²"), help=f"Toplam: {tl(base_unit * alan)}")
    r2.metric("Senaryo tahmini", tl(scen_unit, " TL/m²"),
              delta=f"{(scen_unit / base_unit - 1) * 100:+.1f}%")
    r3.metric("Toplam değer değişimi", tl(scen_unit * alan),
              delta=tl((scen_unit - base_unit) * alan))

    effects = pd.DataFrame({
        "Kaldıraç": list(levers),
        "Tekil etki (%)": [(scenario(p, f) / base_unit - 1) * 100 for p, f in levers.values()],
    })
    effects = effects[effects["Tekil etki (%)"].abs() > 1e-9]
    if len(effects):
        st.markdown("##### Tekil kaldıraç etkileri (diğerleri sabitken)")
        st.bar_chart(effects.set_index("Kaldıraç"), horizontal=True, height=260)
    else:
        st.info("Kaydırıcıları değiştirerek senaryo oluşturun.")

    with st.expander("🌍 Bölgesel etki — metro ve park senaryosunu tüm ilanlara uygula"):
        if metro == 0 and park == 0:
            st.caption("Metro veya park kaydırıcısını değiştirin.")
        else:
            prof = vp[config.LISTING_FEATURES]
            feats = vp[config.RS_FEATURES + config.GIS_FEATURES].copy()
            base_all = predict_rows(bundle, prof, feats)
            feats["dist_to_kizilay_m"] *= (1 - metro / 100)
            feats["ndvi"] = (feats["ndvi"] + park).clip(upper=1.0)
            feats["ndbi"] = (feats["ndbi"] - park * 0.5).clip(lower=-1.0)
            change = (predict_rows(bundle, prof, feats) / base_all - 1) * 100
            summary = pd.DataFrame({"imar": vp["imar_durumu"], "değişim_%": change}) \
                .groupby("imar")["değişim_%"].describe()[["count", "mean", "50%", "min", "max"]]
            st.dataframe(summary.round(2))


# ===========================================================================
# SAYFA 4 — Fiyat indeksi
# ===========================================================================
def page_index() -> None:
    st.subheader("📈 Fiyat İndeksi Haritası (Gölbaşı medyanı = 100)")
    meta = overlay_meta().get("price_index")
    if not meta:
        st.warning("Fiyat indeksi katmanı bulunamadı. `python src/predict_grid.py` çalıştırın.")
        return
    st.caption(f"Referans medyan: **{tl(meta['median_tl_m2'], ' TL/m²')}** (standart parsel: "
               f"{meta['profile']['imar_durumu']}, KAKS {meta['profile']['kaks_emsal']}). "
               "İndeks > 100: ilçe medyanının üzerinde; < 100: altında.")
    grid = load_index_grid(file_mtime(config.PRICE_INDEX_GRID_GEOJSON))
    breaks, colors = meta["breaks"], meta["colors"]

    c_map, c_side = st.columns([3, 1])
    with c_side:
        layer = st.radio("Katman", ["30 m indeks rasteri", "1 km indeks gridi"])
        render_legend(meta, "Fiyat indeksi")
    with c_map:
        m = make_map(overlays=(("price_index", "Fiyat indeksi (30 m)"),)
                     if layer.startswith("30") else ())
        if layer.startswith("1 km"):
            def style(feat):
                v = feat["properties"]["price_index"]
                i = int(np.clip(np.digitize(v, breaks[1:-1]), 0, len(colors) - 1))
                return {"fillColor": colors[i], "color": "#555", "weight": 0.3,
                        "fillOpacity": 0.75}
            folium.GeoJson(grid.to_json(), name="1 km fiyat indeksi", style_function=style,
                           tooltip=folium.GeoJsonTooltip(
                               fields=["cell_id", "price_index", "median_tl_m2"],
                               aliases=["Hücre", "İndeks", "Medyan TL/m²"])).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)
        st_folium(m, key="index_map", height=560, use_container_width=True, returned_objects=[])

    bins = pd.cut(grid["price_index"], bins=breaks, include_lowest=True)
    share = grid.groupby(bins, observed=False)["n_cells_30m"].sum()
    share = (share / share.sum() * 100).rename("Alan payı (%)")
    share.index = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in share.index]
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("##### İndeks sınıflarına göre alan dağılımı")
        st.bar_chart(share, height=260, sort=False)
    with s2:
        st.markdown("##### En yüksek indeksli 1 km hücreler")
        st.dataframe(grid.drop(columns="geometry").nlargest(10, "price_index"), hide_index=True)


# ===========================================================================
# SAYFA 5 — Modeli yerelde yeniden eğitme
# ===========================================================================
def read_upload(uploaded) -> pd.DataFrame:
    """Yüklenen CSV/GeoJSON/GPKG dosyasını geçici olarak kaydedip okur (sonra siler)."""
    from src.data_prep import load_listings

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.UPLOAD_DIR / f"_upload_tmp{Path(uploaded.name).suffix.lower()}"
    tmp.write_bytes(uploaded.getvalue())
    try:
        return load_listings(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def retrain(new_raw: pd.DataFrame, fx: FeatureExtractor, merge: bool, key: str,
            block_size: float, n_folds: int, activate_rule: str, filename: str,
            registry: ModelRegistry) -> dict:
    """Yüklenen veriyle Spatial Block CV + yeniden eğitim + sürüm kaydı."""
    from src.data_prep import clean_listings

    clean, report = clean_listings(new_raw, fx)
    if clean.empty:
        raise ValueError("Temizlik sonrası geçerli ilan kalmadı (sınır dışı / eksik alanlar).")
    feat = build_feature_table(clean, fx)
    version = registry.next_version()
    new_reg = pd.concat([
        pd.DataFrame({"point_id": [f"UP{version}_{i + 1:04d}" for i in range(len(feat))]}),
        feat[["x_utm", "y_utm", "latitude", "longitude", "imar_durumu", "tapu_durumu"]],
        encode_features(feat),
        feat[[config.TARGET, config.LOG_TARGET]],
    ], axis=1)
    data = pd.concat([load_regression(file_mtime(config.REGRESSION_CSV)), new_reg],
                     ignore_index=True) if merge else new_reg

    X = data[config.MODEL_FEATURES]
    y_log = np.log(data[config.TARGET].to_numpy(float))
    folds = spatial_block_folds(data["x_utm"], data["y_utm"], block_size, n_folds)
    res = evaluate_model(key, X, y_log, folds)
    metrics = {k: v for k, v in res["row"].items() if k not in ("key", "model")}
    bundle = make_bundle(key, X, y_log, metrics, extra={
        "block_size_m": block_size, "n_folds": n_folds, "trained_from": filename})

    prev = registry.get() if registry.active else None
    better = prev is None or metrics["spatial_rmse"] < prev["metrics"].get("spatial_rmse", np.inf)
    activate = activate_rule == "Her zaman" or (activate_rule == "Yalnızca daha iyiyse" and better)
    obs, pred = np.exp(y_log), np.exp(res["oof_spatial"])
    oof = pd.DataFrame({
        "point_id": data["point_id"], "observed_tl_m2": obs.round(2),
        "oof_pred_tl_m2": pred.round(2), "ratio": (obs / pred).round(4),
        "residual_log": (y_log - res["oof_spatial"]).round(5),
        "fair_price_label": fair_price_labels(obs / pred), "fold": folds,
    })
    new_version = registry.add(bundle, source=f"Web yükleme: {filename}",
                               note=f"{'Birleştirilmiş' if merge else 'Yalnızca yeni'} veri, "
                                    f"{len(clean)} yeni ilan", activate=activate, oof=oof)
    data.to_csv(config.UPLOAD_DIR / f"training_dataset_{new_version}.csv", index=False)
    return {"version": new_version, "metrics": metrics, "prev": prev, "activated": activate,
            "report": report, "n_total": len(data), "n_new": len(clean)}


def page_retrain(fx: FeatureExtractor, registry: ModelRegistry) -> None:
    st.subheader("🔁 Modeli Yerelde Yeniden Eğitme")
    st.caption("Yeni ilan verisi (CSV / GeoJSON / GPKG) yükleyin; öznitelikler yerel "
               "katmanlardan otomatik çıkarılır, model Spatial Block CV ile doğrulanıp yeni "
               "bir sürüm olarak kaydedilir.")

    st.markdown("##### Model sürümleri")
    table = registry.table().round({"Spatial CV RMSE (TL/m²)": 0})
    st.dataframe(table, hide_index=True, column_config={
        "Spatial CV R²": st.column_config.NumberColumn(format="%.3f"),
        "Spatial CV RMSE (TL/m²)": st.column_config.NumberColumn(format="localized")})
    if len(table) > 1:
        st.line_chart(table.set_index("Sürüm")[["Spatial CV R²"]], height=180)

    a1, a2, a3 = st.columns([2, 1, 2])
    choice = a1.selectbox("Aktif sürüm seç", [v["version"] for v in registry.versions],
                          index=[v["version"] for v in registry.versions].index(registry.active))
    if a2.button("Aktif yap", width="stretch") and choice != registry.active:
        registry.set_active(choice)
        st.toast(f"{choice} aktif sürüm yapıldı.")
        st.rerun()
    if a3.button("🗺️ Grid haritasını aktif modelle yeniden üret", width="stretch"):
        from src.predict_grid import run as run_grid

        with st.spinner("30 m grid tahmini yapılıyor (≈1 milyon hücre) ..."):
            summary = run_grid(version=registry.active)
        st.success(f"Grid yenilendi — medyan {tl(summary['median_tl_m2'], ' TL/m²')}")

    st.markdown("---")
    st.markdown("##### Yeni veri yükle")
    if config.LISTING_TEMPLATE_CSV.exists():
        st.download_button("⬇️ Şablon CSV indir", config.LISTING_TEMPLATE_CSV.read_bytes(),
                           "golbasi_ilan_sablonu.csv", "text/csv")
    st.caption("Zorunlu sütunlar: " + ", ".join(f"`{c}`" for c in config.REQUIRED_LISTING_COLUMNS)
               + ". `url` gibi alanlar eğitimde kullanılmaz ve kaydedilmez.")
    up = st.file_uploader("İlan dosyası", type=["csv", "geojson", "json", "gpkg"])
    if up is None:
        return
    try:
        raw = read_upload(up)
    except Exception as exc:  # noqa: BLE001 — kullanıcıya doğrulama hatası göster
        st.error(f"Dosya okunamadı / doğrulanamadı: {exc}")
        return
    preview_cols = [c for c in config.REQUIRED_LISTING_COLUMNS + ["ilan_tarihi"]
                    if c in raw and raw[c].notna().any()]
    st.write(f"**{len(raw)}** satır okundu. Önizleme:")
    st.dataframe(raw[preview_cols].head(10), hide_index=True)

    o1, o2, o3, o4 = st.columns(4)
    merge = o1.radio("Eğitim verisi", ["Mevcut veriyle birleştir", "Yalnızca yüklenen veri"]) \
        .startswith("Mevcut")
    key = o2.selectbox("Model", config.MODEL_KEYS, index=config.MODEL_KEYS.index("lgbm"),
                       format_func=config.MODEL_DISPLAY_NAMES.get)
    block = o3.slider("Blok boyutu (m)", 1000, 6000, int(config.BLOCK_SIZE_M), 500)
    folds = o3.slider("Kat sayısı", 3, 10, config.N_FOLDS)
    rule = o4.radio("Yeni sürüm aktif olsun mu?", ["Yalnızca daha iyiyse", "Her zaman", "Hayır"])

    if st.button("🚀 Modeli yeniden eğit", type="primary"):
        try:
            with st.spinner("Öznitelikler çıkarılıyor ve Spatial Block CV çalışıyor ..."):
                out = retrain(raw, fx, merge, key, float(block), folds, rule, up.name, registry)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Eğitim başarısız: {exc}")
            return
        # Kenar çubuğundaki aktif model bilgisinin de güncellenmesi için yeniden çalıştır
        st.session_state["last_retrain"] = out
        st.rerun()

    out = st.session_state.get("last_retrain")
    if out:
        st.success(f"Yeni sürüm **{out['version']}** kaydedildi "
                   f"({out['n_new']} yeni ilan, toplam {out['n_total']} gözlem). "
                   + ("Aktif sürüm yapıldı." if out["activated"] else "Aktif sürüm değişmedi."))
        st.caption(f"Temizlik raporu: {out['report']}")
        m, prev = out["metrics"], out["prev"]
        c1, c2, c3 = st.columns(3)
        pm = prev["metrics"] if prev else {}
        c1.metric("Spatial CV R²", f"{m['spatial_r2']:.3f}",
                  delta=f"{m['spatial_r2'] - pm['spatial_r2']:+.3f}" if pm else None)
        c2.metric("Spatial CV RMSE", tl(m["spatial_rmse"], " TL/m²"),
                  delta=tl(m["spatial_rmse"] - pm["spatial_rmse"], " TL/m²") if pm else None,
                  delta_color="inverse")
        c3.metric("Spatial CV MAPE", f"%{m['spatial_mape']:.1f}",
                  delta=f"{m['spatial_mape'] - pm['spatial_mape']:+.1f}" if pm else None,
                  delta_color="inverse")
        if prev:
            st.caption(f"Karşılaştırma önceki aktif sürüme göre: {prev['version']} "
                       f"({prev['model_name']}). Farklı veri setlerinde hesaplanan metrikler "
                       "doğrudan karşılaştırılırken dikkatli olunmalıdır.")
        st.info("Haritadaki 30 m katmanı güncellemek için yukarıdaki "
                "'Grid haritasını yeniden üret' düğmesini kullanın.")


# ===========================================================================
# SAYFA 6 — Mekansal analiz & model raporu
# ===========================================================================
def page_report(registry: ModelRegistry) -> None:
    st.subheader("📊 Mekansal Analiz & Model Raporu")
    stats = load_json(str(config.SPATIAL_STATS_JSON), file_mtime(config.SPATIAL_STATS_JSON))
    if stats:
        st.markdown("##### Global Moran's I — arazi birim değeri")
        c = st.columns(4)
        g = stats["unit_tl_m2"]
        c[0].metric("Moran's I (TL/m²)", f"{g['I']:.3f}")
        c[1].metric("z-skoru (permütasyon)", f"{g['z_sim']:.2f}")
        c[2].metric("p-değeri", f"{g['p_sim']:.4f}")
        c[3].metric("Moran's I (log)", f"{stats['log_unit_tl_m2']['I']:.3f}")
        st.caption(f"{stats['weights']}; {g['permutations']} permütasyon. {g['interpretation']}")

    l1, l2 = st.columns([3, 2])
    with l1:
        st.markdown("##### LISA sıcak / soğuk nokta haritası")
        if config.LISA_GPKG.exists():
            lisa = load_lisa(file_mtime(config.LISA_GPKG))
            m = make_map()
            lisa_folium_layer(lisa).add_to(m)
            folium.LayerControl(collapsed=True).add_to(m)
            st_folium(m, key="lisa_map", height=480, use_container_width=True,
                      returned_objects=[])
    with l2:
        if config.LISA_GPKG.exists():
            counts = lisa["lisa_cluster"].value_counts()
            st.markdown("".join(
                f'<div class="legend-row"><div class="legend-sw" style="background:{col}">'
                f'</div>{lab}: <b>{counts.get(lab, 0)}</b></div>'
                for lab, col in LISA_COLORS.items()), unsafe_allow_html=True)
        fig = config.FIGURE_DIR / "moran_scatter.png"
        if fig.exists():
            st.image(str(fig), width="stretch")

    st.markdown("##### Model karşılaştırması (Spatial Block CV vs rastgele K-Fold)")
    if config.MODEL_COMPARISON_CSV.exists():
        comp = pd.read_csv(config.MODEL_COMPARISON_CSV)
        show = comp[["model", "spatial_r2", "spatial_rmse", "spatial_mae", "spatial_mape",
                     "random_r2", "random_rmse"]].rename(columns={
                         "model": "Model", "spatial_r2": "Spatial R²",
                         "spatial_rmse": "Spatial RMSE (TL/m²)", "spatial_mae": "Spatial MAE",
                         "spatial_mape": "Spatial MAPE (%)", "random_r2": "Rastgele R²",
                         "random_rmse": "Rastgele RMSE"})
        st.dataframe(show.round(3), hide_index=True)
    figs = [("model_comparison.png", "Model karşılaştırması"),
            ("spatial_cv_blocks.png", "Spatial Block CV katları"),
            ("observed_vs_predicted.png", "Gözlenen vs tahmin (OOF)"),
            ("shap_summary_top10.png", "SHAP özet (ilk 10 öznitelik)"),
            ("shap_bar_top10.png", "SHAP önem sıralaması"),
            ("land_value_map.png", "30 m arazi değer haritası")]
    cols = st.columns(2)
    for i, (name, caption) in enumerate(figs):
        p = config.FIGURE_DIR / name
        if p.exists():
            cols[i % 2].image(str(p), caption=caption, width="stretch")
    resid = load_json(str(config.REPORT_DIR / "residual_morans_i.json"),
                      file_mtime(config.REPORT_DIR / "residual_morans_i.json"))
    if resid:
        st.caption(f"Model artıklarında Global Moran's I = {resid['I']:.3f} "
                   f"(p = {resid['p_sim']:.3f}). Anlamlı kalan otokorelasyon, mekansal gecikme "
                   "öznitelikleri veya GWR/MGWR gibi yerel modellerle iyileştirme alanı olduğunu "
                   "gösterir.")


# ===========================================================================
# Ana akış
# ===========================================================================
PAGES = {
    "🗺️ Değer Haritası & Fiyat Kontrolü": "valuation",
    "🔎 Arama & Filtreleme": "filter",
    "🧪 Senaryo Analizi (What-If)": "scenario",
    "📈 Fiyat İndeksi Haritası": "index",
    "🔁 Modeli Yeniden Eğit": "retrain",
    "📊 Mekansal Analiz & Model Raporu": "report",
}

SESSION_DEFAULTS = {
    "p_imar": config.REFERENCE_PARCEL["imar_durumu"],
    "p_tapu": config.REFERENCE_PARCEL["tapu_durumu"],
    "p_alan": float(config.REFERENCE_PARCEL["alan_m2"]),
    "p_kaks": float(config.REFERENCE_PARCEL["kaks_emsal"]),
    "p_gabari": float(config.REFERENCE_PARCEL["gabari"]),
    "offline": False,
    "show_s2": False,
}

REQUIRED_FILES = [config.VALUE_POINTS_GPKG, config.REGRESSION_CSV, config.REFERENCE_GPKG,
                  config.OVERLAY_META_JSON, config.BEST_MODEL_FILE] + [
    config.RASTER_DIR / f for f in config.RASTER_FILES.values()]


def main() -> None:
    render_header()
    missing = [p for p in REQUIRED_FILES if not p.exists()]
    if missing:
        st.error("Gerekli yerel veri/model dosyaları bulunamadı:\n\n"
                 + "\n".join(f"- `{p.relative_to(config.ROOT_DIR)}`" for p in missing))
        st.markdown("Önce veri hazırlama ve eğitim hattını çalıştırın:")
        st.code("python run_pipeline.py", language="bash")
        render_footer(None)
        st.stop()

    # Sayfalar arası geçişte widget durumunu korumak için kalıcı varsayılanlar
    for k, v in SESSION_DEFAULTS.items():
        st.session_state[k] = st.session_state.get(k, v)

    meta = dataset_meta()
    fx = get_extractor()
    registry = ModelRegistry()
    bundle = get_bundle(registry.active)

    with st.sidebar:
        st.markdown("### Gölbaşı Arazi Değerleme DSS")
        page = PAGES[st.radio("Modül", list(PAGES), label_visibility="collapsed")]
        st.markdown("---")
        st.toggle("Çevrimdışı mod", key="offline",
                  help="Açıkken hiçbir harici karo servisi kullanılmaz; altlık olarak yerel "
                       "Sentinel-2 RGB GeoTIFF gösterilir.")
        st.toggle("Yerel Sentinel-2 RGB altlığı", key="show_s2")
        st.markdown("---")
        mm = bundle.get("metrics", {})
        st.markdown(f"**Aktif model:** {bundle['model_name']} `{bundle['version']}`")
        if mm:
            st.caption(f"Spatial CV R² {mm.get('spatial_r2', float('nan')):.3f} · "
                       f"RMSE {tl(mm.get('spatial_rmse', 0), ' TL/m²')} · n={bundle['n_train']}")
        if meta.get("listing_source") == "synthetic":
            st.warning("Demo modu: ilanlar ve RS katmanları **sentetik** verilerdir.", icon="🧪")
        st.caption(f"Veri: {meta.get('n_points', '?')} ilan · RS: {meta.get('raster_source')} · "
                   f"Referans: {meta.get('reference_source')}")

    if page == "valuation":
        page_valuation(fx, bundle)
    elif page == "filter":
        page_filter(registry, bundle)
    elif page == "scenario":
        page_scenario(fx, bundle)
    elif page == "index":
        page_index()
    elif page == "retrain":
        page_retrain(fx, registry)
    else:
        page_report(registry)
    render_footer(meta)


if __name__ == "__main__":  # streamlit run app.py betiği __main__ olarak çalıştırır
    main()
