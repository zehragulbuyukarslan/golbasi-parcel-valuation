"""
Model yardımcıları: model fabrikası, Spatial Block CV, metrikler, model paketi,
±%15 adil fiyat kontrolü ve sürümlü model kaydı (registry).

Hem ``train_ml.py`` hem de web uygulamasındaki "canlı yeniden eğitim" modülü
bu fonksiyonları kullanır.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from src import config

MODEL_FILE_NAMES = {"rf": "random_forest.joblib", "xgb": "xgboost.joblib",
                    "lgbm": "lightgbm.joblib"}


# ===========================================================================
# Modeller
# ===========================================================================
def build_model(key: str, random_state: int = config.RANDOM_STATE):
    """Model anahtarına (rf / xgb / lgbm) göre yapılandırılmış regresör döndürür."""
    if key == "rf":
        return RandomForestRegressor(
            n_estimators=500, max_features=0.5, min_samples_leaf=2,
            n_jobs=-1, random_state=random_state)
    if key == "xgb":
        return XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
            objective="reg:squarederror", n_jobs=-1, random_state=random_state, verbosity=0)
    if key == "lgbm":
        return LGBMRegressor(
            n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=-1, random_state=random_state, verbose=-1)
    raise ValueError(f"Bilinmeyen model anahtarı: {key}")


# ===========================================================================
# Çapraz doğrulama
# ===========================================================================
def spatial_blocks(x: np.ndarray, y: np.ndarray, block_size: float) -> np.ndarray:
    """Her noktayı ``block_size`` metrelik kare bloğa atar; blok kimliği döndürür."""
    bx = np.floor(np.asarray(x) / block_size).astype(np.int64)
    by = np.floor(np.asarray(y) / block_size).astype(np.int64)
    return bx * 1_000_000 + by


def spatial_block_folds(x: np.ndarray, y: np.ndarray, block_size: float = config.BLOCK_SIZE_M,
                        n_folds: int = config.N_FOLDS,
                        seed: int = config.RANDOM_STATE) -> np.ndarray:
    """
    Spatial Block CV katlarını üretir.

    Nokta seviyesinde rastgele bölme yerine, bütün bir mekansal blok aynı kata
    atanır; böylece test noktalarının yakın komşuları eğitim setinde yer almaz
    ve mekansal otokorelasyon kaynaklı iyimser (sızıntılı) skorlar engellenir.
    Bloklar karıştırılıp katlara nokta sayısı dengelenecek şekilde dağıtılır.
    """
    blocks = spatial_blocks(x, y, block_size)
    uniq, counts = np.unique(blocks, return_counts=True)
    if len(uniq) < n_folds:
        raise ValueError(f"Blok sayısı ({len(uniq)}) kat sayısından ({n_folds}) az; "
                         "blok boyutunu küçültün.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_sizes = np.zeros(n_folds)
    block_fold = {}
    for i in order:
        f = int(np.argmin(fold_sizes))
        block_fold[uniq[i]] = f
        fold_sizes[f] += counts[i]
    return np.array([block_fold[b] for b in blocks])


def random_folds(n: int, n_folds: int = config.N_FOLDS,
                 seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Karşılaştırma için klasik rastgele K-Fold katları."""
    folds = np.zeros(n, dtype=int)
    for f, (_, te) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(
            np.arange(n))):
        folds[te] = f
    return folds


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """TL/m² ölçeğinde R², RMSE, MAE ve MAPE (%)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_pred - y_true) / y_true) * 100),
    }


def cross_validate(key: str, X: pd.DataFrame, y_log: np.ndarray,
                   folds: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """
    Verilen katlarla çapraz doğrulama. Modeller log(TL/m²) üzerinde eğitilir,
    metrikler TL/m² ölçeğinde raporlanır. Katlar dışı (OOF) tahminleri döndürür.
    """
    y_log = np.asarray(y_log, float)
    oof = np.full(len(y_log), np.nan)
    fold_metrics = []
    for f in np.unique(folds):
        te = folds == f
        model = build_model(key)
        model.fit(X.loc[~te], y_log[~te])
        oof[te] = model.predict(X.loc[te])
        m = regression_metrics(np.exp(y_log[te]), np.exp(oof[te]))
        fold_metrics.append({"fold": int(f), "n_test": int(te.sum()), **m})
    return oof, fold_metrics


def evaluate_model(key: str, X: pd.DataFrame, y_log: np.ndarray, sp_folds: np.ndarray,
                   rnd_folds: np.ndarray | None = None) -> dict:
    """Spatial Block CV (+ isteğe bağlı rastgele CV) sonuçlarını özetler."""
    oof_sp, folds_sp = cross_validate(key, X, y_log, sp_folds)
    sp = regression_metrics(np.exp(y_log), np.exp(oof_sp))
    row = {
        "key": key, "model": config.MODEL_DISPLAY_NAMES[key],
        "spatial_r2": sp["r2"], "spatial_rmse": sp["rmse"], "spatial_mae": sp["mae"],
        "spatial_mape": sp["mape"],
        "spatial_r2_fold_std": float(np.std([f["r2"] for f in folds_sp])),
    }
    out = {"row": row, "oof_spatial": oof_sp, "folds_spatial": folds_sp}
    if rnd_folds is not None:
        oof_rnd, _ = cross_validate(key, X, y_log, rnd_folds)
        rnd = regression_metrics(np.exp(y_log), np.exp(oof_rnd))
        row.update({"random_r2": rnd["r2"], "random_rmse": rnd["rmse"],
                    "random_mae": rnd["mae"]})
    return out


# ===========================================================================
# Model paketi (bundle) ve tahmin
# ===========================================================================
def make_bundle(key: str, X: pd.DataFrame, y_log: np.ndarray, metrics: dict,
                extra: dict | None = None) -> dict:
    """Modeli tüm veriyle eğitir ve meta veriyle birlikte paketler."""
    model = build_model(key)
    model.fit(X[config.MODEL_FEATURES], np.asarray(y_log, float))
    return {
        "model": model,
        "model_key": key,
        "model_name": config.MODEL_DISPLAY_NAMES[key],
        "features": list(config.MODEL_FEATURES),
        "target_transform": "log",
        "metrics": metrics,
        "n_train": int(len(X)),
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }


def predict_unit_price(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Model paketiyle TL/m² tahmini (log ölçekten geri dönüşüm)."""
    pred = bundle["model"].predict(X[bundle["features"]])
    return np.exp(np.asarray(pred, float))


# ===========================================================================
# ±%15 adil fiyat kontrolü
# ===========================================================================
def fair_price_check(listing_price: float, predicted_price: float,
                     tolerance: float = config.FAIR_PRICE_TOLERANCE) -> dict:
    """
    İlan fiyatını model tahminiyle karşılaştırır.
      oran < 1 - tol  -> Underpriced (Fırsat)
      oran > 1 + tol  -> Overpriced (Pahalı)
      aksi hâlde      -> Fair Price (Adil)
    """
    ratio = float(listing_price) / float(predicted_price)
    if ratio < 1 - tolerance:
        label, label_tr, color = "Underpriced", "Fırsat", "#1a9641"
    elif ratio > 1 + tolerance:
        label, label_tr, color = "Overpriced", "Pahalı", "#d7191c"
    else:
        label, label_tr, color = "Fair Price", "Adil", "#2b83ba"
    return {
        "label": label, "label_tr": label_tr, "color": color, "ratio": ratio,
        "diff_pct": (ratio - 1.0) * 100.0,
        "band_low": predicted_price * (1 - tolerance),
        "band_high": predicted_price * (1 + tolerance),
    }


def fair_price_labels(ratios: np.ndarray, tolerance: float = config.FAIR_PRICE_TOLERANCE
                      ) -> np.ndarray:
    """Vektörel etiketleme (ilan fiyatı / tahmin oranı dizisi için)."""
    ratios = np.asarray(ratios, float)
    return np.where(ratios < 1 - tolerance, "Underpriced (Fırsat)",
                    np.where(ratios > 1 + tolerance, "Overpriced (Pahalı)",
                             "Fair Price (Adil)"))


# ===========================================================================
# Sürümlü model kaydı
# ===========================================================================
class ModelRegistry:
    """
    ``models/registry.json`` üzerinde basit model sürümleme.

    Her sürüm ``models/versions/model_vNNN.joblib`` olarak saklanır; kayıt
    dosyası metrikleri, eğitim kaynağını ve aktif sürümü tutar. Kayıt yoksa
    ``models/best_model.joblib`` (train_ml.py çıktısı) ile v001 olarak başlatılır.
    """

    def __init__(self, path: Path = config.REGISTRY_JSON):
        self.path = Path(path)
        self.data = self._load()

    # -- iç -----------------------------------------------------------------
    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        data = {"active": None, "versions": []}
        if config.BEST_MODEL_FILE.exists():
            self.data = data
            bundle = joblib.load(config.BEST_MODEL_FILE)
            oof = (pd.read_csv(config.OOF_PREDICTIONS_CSV)
                   if config.OOF_PREDICTIONS_CSV.exists() else None)
            self.add(bundle, source="best_model.joblib (başlangıç)", oof=oof)
            return self.data
        return data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    # -- sorgu ----------------------------------------------------------------
    @property
    def versions(self) -> list[dict]:
        return self.data["versions"]

    @property
    def active(self) -> str | None:
        return self.data["active"]

    def get(self, version: str | None = None) -> dict:
        version = version or self.active
        for v in self.versions:
            if v["version"] == version:
                return v
        raise KeyError(f"Sürüm bulunamadı: {version}")

    def load_bundle(self, version: str | None = None) -> dict:
        entry = self.get(version)
        bundle = joblib.load(config.MODEL_DIR / entry["file"])
        bundle["version"] = entry["version"]
        return bundle

    def load_oof(self, version: str | None = None) -> pd.DataFrame | None:
        entry = self.get(version)
        f = entry.get("oof_file")
        return pd.read_csv(config.REPORT_DIR / f) if f and (config.REPORT_DIR / f).exists() \
            else None

    def table(self) -> pd.DataFrame:
        rows = []
        for v in self.versions:
            m = v.get("metrics", {})
            rows.append({
                "Sürüm": v["version"], "Aktif": "✅" if v["version"] == self.active else "",
                "Model": v["model_name"], "Eğitim n": v["n_train"],
                "Spatial CV R²": m.get("spatial_r2"), "Spatial CV RMSE (TL/m²)":
                    m.get("spatial_rmse"), "Tarih": v["created"], "Kaynak": v["source"],
                "Not": v.get("note", ""),
            })
        return pd.DataFrame(rows)

    # -- güncelleme -------------------------------------------------------------
    def next_version(self) -> str:
        nums = [int(v["version"][1:]) for v in self.versions] or [0]
        return f"v{max(nums) + 1:03d}"

    def add(self, bundle: dict, source: str, note: str = "", activate: bool = True,
            oof: pd.DataFrame | None = None) -> str:
        version = self.next_version()
        config.MODEL_VERSION_DIR.mkdir(parents=True, exist_ok=True)
        rel = Path("versions") / f"model_{version}.joblib"
        bundle = {**bundle, "version": version}
        joblib.dump(bundle, config.MODEL_DIR / rel, compress=3)
        entry = {
            "version": version, "file": rel.as_posix(), "model_key": bundle["model_key"],
            "model_name": bundle["model_name"], "n_train": bundle["n_train"],
            "metrics": bundle.get("metrics", {}), "created": bundle["trained_at"],
            "source": source, "note": note,
        }
        if oof is not None:
            config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
            oof_name = f"oof_predictions_{version}.csv"
            oof.to_csv(config.REPORT_DIR / oof_name, index=False)
            entry["oof_file"] = oof_name
        self.data["versions"].append(entry)
        if activate or self.data["active"] is None:
            self.data["active"] = version
        self.save()
        return version

    def set_active(self, version: str) -> None:
        self.get(version)
        self.data["active"] = version
        self.save()

    def reset(self) -> None:
        """Kaydı ve sürüm dosyalarını temizler (train_ml.py yeni temel model yazarken)."""
        if config.MODEL_VERSION_DIR.exists():
            shutil.rmtree(config.MODEL_VERSION_DIR)
        for f in config.REPORT_DIR.glob("oof_predictions_v*.csv"):
            f.unlink()
        self.data = {"active": None, "versions": []}
        self.save()
