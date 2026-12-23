"""İkinci el araç fiyat tahmini: dört modeli aynı test setinde karşılaştırır.

Ön işleme adımları ve model ayarları notebooks/ altındaki çalışmayla aynıdır;
RF ve GBR ayarları oradaki RandomizedSearchCV sonuçlarıdır.

    python train.py            # dört model
    python train.py --no-ann   # TensorFlow olmadan

Sonuçlar docs/sonuclar.json dosyasına, grafikler docs/ klasörüne yazılır.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
SEED = 42

NUMERIC = [
    "Kilometre", "Motor Hacmi", "Motor Gücü", "Tork", "Silindir Sayısı",
    "Minimum Güç", "Maksimum Hız", "Yakıt Deposu", "Şehir İçi Yakıt Tüketimi",
    "Uzunluk", "Genişlik", "Yükseklik", "Boş Ağırlığı", "Koltuk Sayısı",
    "Bagaj Hacmi", "Aks Aralığı", "Boya Sayısı", "Değişen Sayısı", "Araç Yaşı",
]
CATEGORICAL = [
    "Marka", "Garanti Durumu", "Aracın ilk sahibiyim", "Takasa Uygun",
    "Kimden", "Vites Tipi", "Yakıt Tipi", "Kasa Tipi", "Çekiş",
]

# Grafiklerde kullanılan İngilizce adlar
LABELS = {
    "Yapay Sinir Ağı": "Neural Network", "Kilometre": "Mileage", "Motor Hacmi": "Engine size",
    "Motor Gücü": "Engine power", "Tork": "Torque", "Silindir Sayısı": "Cylinders",
    "Minimum Güç": "Minimum power", "Maksimum Hız": "Top speed", "Yakıt Deposu": "Fuel tank",
    "Şehir İçi Yakıt Tüketimi": "City fuel consumption", "Uzunluk": "Length",
    "Genişlik": "Width", "Yükseklik": "Height", "Boş Ağırlığı": "Curb weight",
    "Koltuk Sayısı": "Seats", "Bagaj Hacmi": "Trunk volume", "Aks Aralığı": "Wheelbase",
    "Boya Sayısı": "Repainted parts", "Değişen Sayısı": "Replaced parts", "Araç Yaşı": "Car age",
    "Marka": "Brand", "Garanti Durumu": "Warranty", "Aracın ilk sahibiyim": "First owner",
    "Takasa Uygun": "Open to trade", "Kimden": "Seller type", "Vites Tipi": "Transmission",
    "Yakıt Tipi": "Fuel type", "Kasa Tipi": "Body type", "Çekiş": "Drivetrain",
}


def range_mean(value):
    """'1801 - 2000 cm3' -> 1900.5"""
    if isinstance(value, (int, float)):
        return float(value)
    numbers = [float(n) for n in re.findall(r"[\d.]+", str(value))[:2]]
    return sum(numbers) / len(numbers) if numbers else np.nan


def paint_counts(value):
    """'3 boyalı, 1 değişen' -> (3, 1)"""
    if not isinstance(value, str):
        return np.nan, np.nan
    text = value.lower()
    if "orjinal" in text or "orijinal" in text:
        return 0, 0
    found = [re.search(rf"(\d+)\s*{word}", text) for word in ("boyalı", "değişen")]
    return tuple(int(m.group(1)) if m else 0 for m in found)


def cap_iqr(series):
    q1, q3 = series.quantile([0.25, 0.75])
    return series.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))


def load_data():
    files = sorted(glob.glob(str(ROOT / "Data" / "*.json")))
    df = pd.concat([pd.read_json(f) for f in files], ignore_index=True)
    total = len(df)

    df = df.drop(columns=["Donanım Özellikleri"])
    shares = df["Kasa Tipi"].value_counts(normalize=True)
    df["Kasa Tipi"] = df["Kasa Tipi"].replace(list(shares[shares < 0.01].index), "Diğer")
    df = df.replace([-1, "Yok", "Belirtilmemiş"], np.nan)

    for col in ("Motor Hacmi", "Motor Gücü"):
        df[col] = df[col].map(range_mean)
    df[["Boya Sayısı", "Değişen Sayısı"]] = [paint_counts(v) for v in df["Boya-değişen"]]
    df["Araç Yaşı"] = 2025 - df["Yıl"]

    # Aynı aracın farklı tarihlerdeki ilanları test setine sızmasın
    df = df[NUMERIC + CATEGORICAL + ["İlan Konumu", "Fiyat"]]
    df = df.drop_duplicates().dropna(subset=["Fiyat"])
    for col in ("Fiyat", "Kilometre"):
        df[col] = cap_iqr(df[col])
    print(f"{total} ilan, temizlik sonrası {len(df)}")
    return df


def preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer()), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])


def scores(y_true, y_pred):
    error = np.abs(y_pred - y_true)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "ortanca_hata_yuzde": float(np.median(error / y_true) * 100),
    }


def train_ann(x_train, y_train, x_test, seed):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((x_train.shape[1],)),
        tf.keras.layers.Dense(x_train.shape[1]),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mae")
    model.fit(x_train, y_train, epochs=300, validation_split=0.2, verbose=0)
    return model.predict(x_test, verbose=0).ravel()


def plot_predictions(y_test, predictions, results, path):
    fig, axes = plt.subplots(1, len(predictions), figsize=(4 * len(predictions), 4.2),
                             sharex=True, sharey=True)
    limit = y_test.max() / 1e6
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.scatter(y_test / 1e6, y_pred / 1e6, s=4, alpha=0.2, color="#2563eb", linewidths=0)
        ax.plot([0, limit], [0, limit], color="#111827", lw=1)
        ax.set_title(f"{LABELS.get(name, name)}\nR² {results[name]['R2']:.3f}", fontsize=11)
        ax.set_xlabel("Actual price (million TL)")
        ax.set_xlim(0, limit * 1.05)
        ax.set_ylim(0, limit * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted price (million TL)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_importance(model, x_test, y_test, path):
    sample = x_test.sample(2000, random_state=SEED)
    imp = permutation_importance(model, sample, y_test[sample.index], n_repeats=5,
                                 scoring="neg_mean_absolute_error", random_state=SEED)
    top = pd.Series(imp.importances_mean, x_test.columns).sort_values().tail(10) / 1000
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh([LABELS.get(n, n) for n in top.index], top.values, color="#2563eb")
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.set_xlabel("Increase in mean error when shuffled (thousand TL)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-ann", action="store_true", help="yapay sinir ağını atla")
    parser.add_argument("--ann-seeds", type=int, default=3, help="ANN kaç kez eğitilsin")
    args = parser.parse_args()
    DOCS.mkdir(exist_ok=True)

    df = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df[NUMERIC + CATEGORICAL], df["Fiyat"], test_size=0.2, random_state=SEED)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_split=5, max_features="sqrt",
            bootstrap=False, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": TransformedTargetRegressor(
            GradientBoostingRegressor(
                n_estimators=800, max_depth=5, learning_rate=0.08,
                max_features="sqrt", min_samples_leaf=2, random_state=SEED),
            func=np.log1p, inverse_func=np.expm1),
    }
    results, predictions, fitted = {}, {}, {}
    for name, model in models.items():
        fitted[name] = Pipeline([("prep", preprocessor()), ("model", model)]).fit(x_train, y_train)
        predictions[name] = fitted[name].predict(x_test)
        results[name] = scores(y_test, predictions[name])
        print(name, results[name], flush=True)

    if not args.no_ann:
        prep = preprocessor()
        train, test = prep.fit_transform(x_train), prep.transform(x_test)
        runs = []
        for seed in range(args.ann_seeds):
            y_pred = train_ann(train, y_train.to_numpy(), test, seed)
            runs.append(scores(y_test, y_pred))
            predictions.setdefault("Yapay Sinir Ağı", y_pred)
            print("ANN", seed, runs[-1], flush=True)
        results["Yapay Sinir Ağı"] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        results["Yapay Sinir Ağı"]["kosular"] = runs

    (DOCS / "sonuclar.json").write_text(
        json.dumps({"egitim": len(x_train), "test": len(x_test), "modeller": results},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_predictions(y_test, predictions, results, DOCS / "tahminler.png")
    plot_importance(fitted["Gradient Boosting"], x_test, y_test, DOCS / "onem.png")


if __name__ == "__main__":
    main()
