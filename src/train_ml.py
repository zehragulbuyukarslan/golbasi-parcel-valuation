"""
AŞAMA 5 — Makine öğrenmesi modelleri, Spatial Block CV ve SHAP açıklanabilirliği.

  * Modeller: Random Forest, XGBoost, LightGBM (hedef: log(TL/m²))
  * Spatial Block CV (varsayılan 3 km bloklar, 5 kat) + karşılaştırma için rastgele K-Fold
  * Metrikler (TL/m² ölçeğinde): R², RMSE, MAE, MAPE -> reports/model_comparison.{csv,md}
  * En iyi model (Spatial CV RMSE'ye göre) -> models/best_model.joblib + sürüm kaydı
  * OOF artıkları için Global Moran's I (modelin mekansal yapıyı ne kadar yakaladığı)
  * SHAP: en etkili ilk 10 öznitelik -> reports/figures/shap_*.png

Kullanım:
    python src/train_ml.py
    python src/train_ml.py --block-size 2500 --folds 5 --models rf lgbm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.model_utils import (  # noqa: E402
    MODEL_FILE_NAMES, ModelRegistry, evaluate_model, fair_price_labels, make_bundle,
    random_folds, spatial_block_folds,
)


# ===========================================================================
# Görseller
# ===========================================================================
def plot_spatial_folds(df: pd.DataFrame, folds: np.ndarray, block_size: float,
                       out_png: Path) -> None:
    """Spatial Block CV blok ızgarası ve kat atamalarını çizer."""
    from src.reference_layers import load_layers

    layers = load_layers()
    fig, ax = plt.subplots(figsize=(8, 9))
    layers["boundary"].boundary.plot(ax=ax, color="black", lw=1)
    layers["lakes"].plot(ax=ax, color="#c6dbef")
    xmin, ymin, xmax, ymax = layers["boundary"].total_bounds
    for gx in np.arange(np.floor(xmin / block_size) * block_size, xmax + block_size,
                        block_size):
        ax.axvline(gx, color="#d9d9d9", lw=0.5, zorder=0)
    for gy in np.arange(np.floor(ymin / block_size) * block_size, ymax + block_size,
                        block_size):
        ax.axhline(gy, color="#d9d9d9", lw=0.5, zorder=0)
    sc = ax.scatter(df["x_utm"], df["y_utm"], c=folds, cmap="tab10", s=16,
                    vmin=0, vmax=9, edgecolor="black", linewidth=0.2, zorder=3)
    handles = [plt.Line2D([], [], marker="o", ls="", color=sc.cmap(sc.norm(f)),
                          label=f"Kat {f + 1} (n={int((folds == f).sum())})")
               for f in np.unique(folds)]
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    ax.set_title(f"Spatial Block CV — {block_size / 1000:.1f} km bloklar")
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    ax.ticklabel_format(style="plain")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_model_comparison(comp: pd.DataFrame, out_png: Path) -> None:
    """Spatial vs rastgele CV R² ve RMSE karşılaştırma grafiği."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(comp))
    w = 0.38
    for ax, metric, title in ((axes[0], "r2", "R²"), (axes[1], "rmse", "RMSE (TL/m²)")):
        ax.bar(x - w / 2, comp[f"spatial_{metric}"], w, label="Spatial Block CV",
               color="#2c7fb8")
        if f"random_{metric}" in comp:
            ax.bar(x + w / 2, comp[f"random_{metric}"], w, label="Rastgele K-Fold",
                   color="#bdbdbd")
        ax.set_xticks(x, comp["model"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")
    fig.suptitle("Model karşılaştırması (katlar dışı tahminler)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_observed_vs_predicted(obs: np.ndarray, pred: np.ndarray, model_name: str,
                               out_png: Path) -> None:
    """OOF gözlenen vs tahmin (log eksen) ve ±%15 adil fiyat bandı."""
    fig, ax = plt.subplots(figsize=(6.2, 6))
    lo, hi = min(obs.min(), pred.min()) * 0.8, max(obs.max(), pred.max()) * 1.2
    xs = np.geomspace(lo, hi, 50)
    tol = config.FAIR_PRICE_TOLERANCE
    ax.fill_between(xs, xs * (1 - tol), xs * (1 + tol), color="#2b83ba", alpha=0.12,
                    label="±%15 adil fiyat bandı")
    ax.plot(xs, xs, color="black", lw=1, label="1:1")
    ax.scatter(obs, pred, s=14, alpha=0.7, color="#e6550d", edgecolor="white", lw=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Gözlenen (TL/m²)")
    ax.set_ylabel("Tahmin — Spatial CV OOF (TL/m²)")
    ax.set_title(f"{model_name}: gözlenen vs tahmin")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ===========================================================================
# SHAP
# ===========================================================================
def compute_shap_values(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """
    SHAP değerleri (log(TL/m²) ölçeğinde). Önce ``shap.TreeExplainer`` denenir;
    sürüm uyumsuzluğunda XGBoost/LightGBM'in yerleşik TreeSHAP katkılarına düşülür.
    """
    model, key = bundle["model"], bundle["model_key"]
    Xf = X[bundle["features"]]
    try:
        import shap

        values = shap.TreeExplainer(model).shap_values(Xf)
        return np.asarray(values)
    except Exception as exc:  # noqa: BLE001
        print(f"[SHAP] TreeExplainer başarısız ({exc}); yerleşik TreeSHAP kullanılıyor.")
        if key == "xgb":
            import xgboost as xgb

            return model.get_booster().predict(xgb.DMatrix(Xf), pred_contribs=True)[:, :-1]
        if key == "lgbm":
            return np.asarray(model.predict(Xf, pred_contrib=True))[:, :-1]
        raise


def shap_report(bundle: dict, X: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """En etkili ``top_n`` özniteliğin SHAP özet (beeswarm) ve çubuk grafikleri."""
    import shap

    values = compute_shap_values(bundle, X)
    features = bundle["features"]
    importance = pd.DataFrame({
        "feature": features,
        "label": [config.FEATURE_LABELS_TR.get(f, f) for f in features],
        "mean_abs_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.to_csv(config.REPORT_DIR / "shap_importance.csv", index=False)

    top = importance.head(top_n)
    idx = [features.index(f) for f in top["feature"]]

    # Beeswarm (yalnızca ilk 10 öznitelik)
    explanation = shap.Explanation(
        values=values[:, idx], data=X[bundle["features"]].to_numpy()[:, idx],
        feature_names=top["label"].tolist())
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=top_n, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    plt.title(f"SHAP özet grafiği — {bundle['model_name']} (ilk {top_n} öznitelik)")
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / "shap_summary_top10.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # Çubuk grafik
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["label"][::-1], top["mean_abs_shap"][::-1], color="#3182bd")
    ax.set_xlabel("Ortalama |SHAP| (log TL/m² etkisi)")
    ax.set_title(f"En etkili {top_n} öznitelik — {bundle['model_name']}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "shap_bar_top10.png", dpi=150)
    plt.close(fig)
    return top


# ===========================================================================
# Ana akış
# ===========================================================================
def to_markdown_table(comp: pd.DataFrame) -> str:
    cols = ["model", "spatial_r2", "spatial_rmse", "spatial_mae", "spatial_mape",
            "random_r2", "random_rmse"]
    head = ("| Model | Spatial CV R² | Spatial CV RMSE (TL/m²) | Spatial CV MAE | "
            "Spatial CV MAPE (%) | Rastgele CV R² | Rastgele CV RMSE |")
    lines = [head, "|" + "---|" * len(cols)]
    for _, r in comp[cols].iterrows():
        lines.append(f"| {r['model']} | {r['spatial_r2']:.3f} | {r['spatial_rmse']:,.0f} | "
                     f"{r['spatial_mae']:,.0f} | {r['spatial_mape']:.1f} | "
                     f"{r['random_r2']:.3f} | {r['random_rmse']:,.0f} |")
    return "\n".join(lines)


def run(models: list[str] | None = None, block_size: float = config.BLOCK_SIZE_M,
        n_folds: int = config.N_FOLDS, do_shap: bool = True,
        reset_registry: bool = False) -> pd.DataFrame:
    config.ensure_dirs()
    models = models or config.MODEL_KEYS
    df = pd.read_csv(config.REGRESSION_CSV)
    X = df[config.MODEL_FEATURES]
    y_log = np.log(df[config.TARGET].to_numpy(float))
    print(f"Veri: {len(df)} gözlem, {X.shape[1]} öznitelik")

    sp_folds = spatial_block_folds(df["x_utm"], df["y_utm"], block_size, n_folds)
    rnd_folds = random_folds(len(df), n_folds)
    plot_spatial_folds(df, sp_folds, block_size, config.FIGURE_DIR / "spatial_cv_blocks.png")

    rows, oofs = [], {}
    for key in models:
        print(f"  -> {config.MODEL_DISPLAY_NAMES[key]} çapraz doğrulanıyor ...")
        res = evaluate_model(key, X, y_log, sp_folds, rnd_folds)
        rows.append(res["row"])
        oofs[key] = res["oof_spatial"]

    comp = pd.DataFrame(rows).sort_values("spatial_rmse").reset_index(drop=True)
    comp.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    (config.REPORT_DIR / "model_comparison.md").write_text(
        "# Model Karşılaştırması\n\n"
        f"Spatial Block CV: {block_size / 1000:.1f} km bloklar, {n_folds} kat. "
        "Metrikler TL/m² ölçeğinde, katlar dışı (OOF) tahminlerle hesaplanmıştır.\n\n"
        + to_markdown_table(comp) + "\n", encoding="utf-8")
    plot_model_comparison(comp, config.FIGURE_DIR / "model_comparison.png")
    print("\n" + to_markdown_table(comp) + "\n")

    # Tüm modelleri tüm veriyle eğit ve kaydet
    best_key = comp.iloc[0]["key"]
    bundles = {}
    for key in models:
        metrics = comp[comp["key"] == key].iloc[0].drop(["key", "model"]).to_dict()
        bundles[key] = make_bundle(key, X, y_log, metrics, extra={
            "block_size_m": block_size, "n_folds": n_folds,
            "reference_parcel": config.REFERENCE_PARCEL})
        joblib.dump(bundles[key], config.MODEL_DIR / MODEL_FILE_NAMES[key], compress=3)
    best = bundles[best_key]
    joblib.dump(best, config.BEST_MODEL_FILE, compress=3)
    print(f"En iyi model: {best['model_name']} -> {config.BEST_MODEL_FILE.name}")

    # OOF tahminleri (web arayüzünde fırsat/pahalı etiketleri için)
    obs = np.exp(y_log)
    pred = np.exp(oofs[best_key])
    oof_df = pd.DataFrame({
        "point_id": df["point_id"], "observed_tl_m2": obs.round(2),
        "oof_pred_tl_m2": pred.round(2), "ratio": (obs / pred).round(4),
        "residual_log": (y_log - oofs[best_key]).round(5),
        "fair_price_label": fair_price_labels(obs / pred), "fold": sp_folds,
    })
    oof_df.to_csv(config.OOF_PREDICTIONS_CSV, index=False)
    plot_observed_vs_predicted(obs, pred, best["model_name"],
                               config.FIGURE_DIR / "observed_vs_predicted.png")

    registry = ModelRegistry()
    if reset_registry:
        registry.reset()
    version = registry.add(best, source="train_ml.py",
                           note=f"Temel model — Spatial Block CV ({block_size / 1000:.1f} km)",
                           oof=oof_df)
    print(f"Model kaydı: {version} aktif.")

    # Artıklarda mekansal otokorelasyon
    import geopandas as gpd

    from src.spatial_analysis import build_weights, global_morans_i

    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["x_utm"], df["y_utm"]),
                           crs=config.CRS_UTM)
    resid_moran = global_morans_i(oof_df["residual_log"].to_numpy(), build_weights(pts))
    (config.REPORT_DIR / "residual_morans_i.json").write_text(
        json.dumps({"model": best["model_name"], **resid_moran}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"OOF artık Moran's I = {resid_moran['I']:.3f} (p={resid_moran['p_sim']:.3f})")

    if do_shap:
        top = shap_report(best, X)
        print("SHAP — en etkili 10 öznitelik:")
        for _, r in top.iterrows():
            print(f"   {r['label']:<32s} {r['mean_abs_shap']:.4f}")
    return comp


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="ML eğitimi + Spatial Block CV + SHAP")
    p.add_argument("--models", nargs="+", choices=config.MODEL_KEYS, default=config.MODEL_KEYS)
    p.add_argument("--block-size", type=float, default=config.BLOCK_SIZE_M)
    p.add_argument("--folds", type=int, default=config.N_FOLDS)
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--reset-registry", action="store_true",
                   help="Önceki model sürümlerini temizleyip yeni kayıt başlat")
    a = p.parse_args(argv)
    run(a.models, a.block_size, a.folds, not a.no_shap, a.reset_registry)


if __name__ == "__main__":
    main()
