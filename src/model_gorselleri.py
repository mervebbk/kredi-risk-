"""Global SHAP önem grafiği ve kalibrasyon eğrisini üretir.

Çalıştırma (proje kökünden):  python src/model_gorselleri.py
Çıktılar: reports/global_shap.png, reports/global_shap.csv, reports/kalibrasyon.png
Test verisi yalnızca açıklama ve değerlendirme içindir; modelin eğitimine veya eşik seçimine girmez.
"""
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

import analiz  # noqa: E402
from decision_support import KOK, MODEL_YOLU  # noqa: E402
from features import oransal_ozellikler  # noqa: E402

RAPOR = os.path.join(KOK, "reports")
ADLAR = {
    "limit_kullanim_orani": "Limit kullanım oranı",
    "odeme_orani": "Ödeme oranı",
    "gecikme_sayisi": "Gecikilen ay sayısı",
    "en_uzun_gecikme": "En uzun gecikme",
    "son_ay_gecikme": "Son ay gecikmesi",
    "AGE": "Yaş",
}


def global_shap(model, X, ornek=400, arka=100):
    import shap
    f = lambda x: model.predict_proba(pd.DataFrame(x, columns=X.columns))[:, 1]
    arkaplan = X.sample(arka, random_state=42)
    secilen = X.sample(ornek, random_state=7)
    aciklama = shap.Explainer(f, arkaplan)(secilen)
    deger = pd.DataFrame(aciklama.values, columns=X.columns)
    onem = deger.abs().mean().sort_values(ascending=False) * 100   # yüzde puan
    onem.rename(index=ADLAR).to_frame("ortalama_mutlak_etki_puan").to_csv(
        os.path.join(RAPOR, "global_shap.csv"), encoding="utf-8")

    sirali = list(onem.index[::-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    a1.barh([ADLAR[c] for c in sirali], [onem[c] for c in sirali], color="#2F6DB5")
    a1.set_title("Ortalama |SHAP| (yüzde puan)")
    a1.set_xlabel("Riske ortalama etki")
    for i, c in enumerate(sirali):
        # her noktayı özellik değerine göre renklendir (düşük mavi, yüksek kırmızı)
        v = secilen[c].to_numpy(float)
        r = (v - v.min()) / (np.ptp(v) or 1)
        y = np.full(len(v), i) + np.random.default_rng(0).uniform(-0.28, 0.28, len(v))
        a2.scatter(deger[c] * 100, y, c=r, cmap="coolwarm", s=8, alpha=0.7)
    a2.set_yticks(range(len(sirali)), [ADLAR[c] for c in sirali])
    a2.axvline(0, color="gray", lw=0.8)
    a2.set_title("Her nokta bir müşteri (kırmızı: yüksek değer)")
    a2.set_xlabel("Riske etki (yüzde puan)")
    plt.tight_layout()
    fig.savefig(os.path.join(RAPOR, "global_shap.png"), dpi=150)
    plt.close(fig)
    return onem


def kalibrasyon(y, p):
    gercek, tahmin = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Mükemmel kalibrasyon")
    ax.plot(tahmin, gercek, "o-", color="#2F6DB5", label="Model (test)")
    ax.set_xlabel("Tahmin edilen olasılık")
    ax.set_ylabel("Gerçek temerrüt oranı")
    ax.set_title("Kalibrasyon eğrisi")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(RAPOR, "kalibrasyon.png"), dpi=150)
    plt.close(fig)


def main():
    model = joblib.load(MODEL_YOLU)
    test = analiz.test_verisi()
    X, y = oransal_ozellikler(test), test[analiz.HEDEF]
    kalibrasyon(y, model.predict_proba(X)[:, 1])
    print(global_shap(model, X).round(3))
    print("Yazıldı:", RAPOR)


if __name__ == "__main__":
    main()
