"""OtoBul ilan sitesi için fiyat modeli.

OtoBul'da ilan verirken yalnızca bazı alanlar soruluyor (marka, yıl, kilometre,
motor, vites, yakıt, kasa, çekiş, garanti, takas, kimden). Bu betik, train.py'deki
Gradient Boosting modelini yalnızca bu alanlarla eğitir ve OtoBul arka ucunun
yükleyeceği dosyayı yazar:

    python otobul_model.py

Çıktılar:
    models/otobul_fiyat.joblib   model ve açıklama bilgileri
    models/otobul_fiyat.json     aynı bilgilerin okunabilir hali

Önce %80 / %20 bölünmüş veriyle başarı ölçülür, sonra model verinin tamamıyla
yeniden eğitilip kaydedilir.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from train import SEED, load_data, preprocessor, scores

OUT = Path(__file__).parent / "models"

# OtoBul formunda karşılığı olan sütunlar
NUMERIC = ["Kilometre", "Motor Hacmi", "Motor Gücü", "Araç Yaşı"]
CATEGORICAL = ["Marka", "Garanti Durumu", "Takasa Uygun", "Kimden",
               "Vites Tipi", "Yakıt Tipi", "Kasa Tipi", "Çekiş"]
REFERENCE_YEAR = 2025  # train.py'de Araç Yaşı = 2025 - Yıl


def build_model():
    model = TransformedTargetRegressor(
        GradientBoostingRegressor(
            n_estimators=800, max_depth=5, learning_rate=0.08,
            max_features="sqrt", min_samples_leaf=2, random_state=SEED),
        func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", preprocessor(NUMERIC, CATEGORICAL)), ("model", model)])


def main():
    df = load_data()
    x, y = df[NUMERIC + CATEGORICAL], df["Fiyat"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED)

    pipe = build_model().fit(x_train, y_train)
    pred = pipe.predict(x_test)
    result = scores(y_test, pred)
    rel = np.abs(pred - y_test.to_numpy()) / y_test.to_numpy()
    # Tahmin aralığı: test setindeki araçların %80'inde gerçek fiyat bu bandın içinde
    band = float(np.quantile(rel, 0.8))
    print("test:", {k: round(v, 3) for k, v in result.items()}, "band ±%.1f%%" % (band * 100))

    pipe = build_model().fit(x, y)

    meta = {
        "ad": "AracTahmin fiyat modeli (OtoBul sürümü)",
        "kaynak": "https://github.com/RdvnUmt/AracTahmin",
        "algoritma": "Gradient Boosting (scikit-learn)",
        "ilan_sayisi": int(len(df)),
        "veri": "arabam.com ilanları, çoğu Kasım 2025",
        "referans_yili": REFERENCE_YEAR,
        "test": {k: float(v) for k, v in result.items()},
        "aralik_yuzde": round(band * 100, 1),
        "girdiler": {"sayisal": NUMERIC, "kategorik": CATEGORICAL},
        "kategoriler": {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL},
        "fiyat_ust_siniri": float(y.max()),
        "sklearn": sklearn.__version__,
    }
    OUT.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "meta": meta}, OUT / "otobul_fiyat.joblib", compress=3)
    (OUT / "otobul_fiyat.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    size = (OUT / "otobul_fiyat.joblib").stat().st_size / 1e6
    print(f"models/otobul_fiyat.joblib yazıldı ({size:.1f} MB)")


if __name__ == "__main__":
    main()
