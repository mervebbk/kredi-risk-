<<<<<<< HEAD
"""Modeli oransal ozelliklerle egitir, kalibrasyonu ve esikleri belirler, kaydeder.
=======
"""Modeli oransal ozelliklerle egitir, esikleri belirler ve kaydeder.
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4

Calistirma (proje kokunden):  python src/train.py

Adimlar
1. Veri %80 egitim / %20 test ayrilir (random_state=42, stratify) - onceki notebooklarla ayni.
<<<<<<< HEAD
2. Egitim verisinde 5 katli capraz dogrulama (out-of-fold) ile kalibrasyon yontemi (sigmoid vs isotonic)
   ve maliyet-optimal onay esigi secilir.
=======
2. Esikler SADECE egitim verisinde, 5 katli capraz dogrulama (out-of-fold) olasiliklariyla secilir.
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
3. Nihai model tum egitim verisiyle egitilir; test verisi yalnizca bir kez, en sonda kullanilir.

Karar bolgeleri (kalibre temerrut olasiligi p icin):
- Onayla          : p < esik_onay (maliyet-optimal esik: yanlis onay maliyeti 5, yanlis ret maliyeti 1)
- Manuel İnceleme : esik_onay <= p < esik_red
- Reddet          : p >= esik_red (0.50: temerrut, temerrutsuzluktan daha olasi)
"""
import json
import os
import sys
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
<<<<<<< HEAD
                             precision_score, recall_score, roc_auc_score, roc_curve)
=======
                             recall_score, precision_score, roc_auc_score, roc_curve)
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
<<<<<<< HEAD
from decision_support import KOK, META_YOLU, MODEL_YOLU, karar_ver  # noqa: E402
from features import OZELLIK_SIRASI, oransal_ozellikler  # noqa: E402
=======
from features import OZELLIK_SIRASI, oransal_ozellikler  # noqa: E402
from decision_support import META_YOLU, MODEL_YOLU, ham_veri_yolu, karar_ver  # noqa: E402
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4

HEDEF = "default.payment.next.month"
YANLIS_ONAY_MALIYETI = 5   # temerrut eden musteriye kredi vermek
YANLIS_RET_MALIYETI = 1    # temerrut etmeyecek musteriyi reddetmek
ESIK_RED = 0.50


<<<<<<< HEAD
def maliyet_optimal_esik(y, p, ust_sinir: float = ESIK_RED) -> float:
    adaylar = np.round(np.arange(0.05, ust_sinir, 0.01), 2)
=======
def maliyet_optimal_esik(y, p):
    adaylar = np.round(np.arange(0.05, 0.51, 0.01), 2)
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
    maliyet = []
    for e in adaylar:
        tahmin = (p >= e).astype(int)
        fn = int(((tahmin == 0) & (y == 1)).sum())
        fp = int(((tahmin == 1) & (y == 0)).sum())
        maliyet.append(fn * YANLIS_ONAY_MALIYETI + fp * YANLIS_RET_MALIYETI)
    return float(adaylar[int(np.argmin(maliyet))])


<<<<<<< HEAD
def temel_siniflandirici():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=50,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def yeni_model(kalibrasyon_yontemi: str = "sigmoid"):
    return CalibratedClassifierCV(temel_siniflandirici(), method=kalibrasyon_yontemi, cv=3)


def en_iyi_kalibrasyonu_sec(X_egitim, y_egitim, cv):
    """Out-of-fold Brier skoruna gore en iyi kalibrasyon yontemini ve OOF olasiliklarini dondurur."""
    aday_sonuclari = {}
    for yontem in ("sigmoid", "isotonic"):
        p_oof = cross_val_predict(yeni_model(yontem), X_egitim, y_egitim, cv=cv, method="predict_proba")[:, 1]
        aday_sonuclari[yontem] = {
            "brier": float(brier_score_loss(y_egitim, p_oof)),
            "p_oof": p_oof,
        }
    secilen = min(aday_sonuclari, key=lambda k: aday_sonuclari[k]["brier"])
    return secilen, aday_sonuclari[secilen]["p_oof"], {
        k: round(v["brier"], 4) for k, v in aday_sonuclari.items()
    }


def main():
    df = pd.read_csv(os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv"))
=======
def yeni_model():
    return CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=50,
                               class_weight="balanced", random_state=42, n_jobs=-1),
        method="sigmoid", cv=3)


def main():
    df = pd.read_csv(ham_veri_yolu())
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
    egitim, test = train_test_split(df, test_size=0.20, random_state=42, stratify=df[HEDEF])
    X_egitim, y_egitim = oransal_ozellikler(egitim), egitim[HEDEF]
    X_test, y_test = oransal_ozellikler(test), test[HEDEF]

<<<<<<< HEAD
    # 1) Kalibrasyon yontemi ve esikler: yalnizca egitim verisinin OOF olasiliklariyla
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    kalibrasyon_yontemi, p_oof, oof_brier_karsilastirma = en_iyi_kalibrasyonu_sec(X_egitim, y_egitim, cv)
    esik_onay = maliyet_optimal_esik(y_egitim.values, p_oof, ust_sinir=ESIK_RED)

    # 2) Nihai model: tum egitim verisiyle
    model = yeni_model(kalibrasyon_yontemi).fit(X_egitim, y_egitim)
=======
    # 1) Esikler: yalnizca egitim verisinin out-of-fold olasiliklariyla
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    p_oof = cross_val_predict(yeni_model(), X_egitim, y_egitim, cv=cv, method="predict_proba")[:, 1]
    esik_onay = maliyet_optimal_esik(y_egitim.values, p_oof)

    # 2) Nihai model: tum egitim verisiyle
    model = yeni_model().fit(X_egitim, y_egitim)
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4

    # 3) Test degerlendirmesi (bir kez)
    p_test = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p_test)
    ikili = (p_test >= esik_onay).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, ikili).ravel()

    kararlar = pd.Series([karar_ver(p, esik_onay, ESIK_RED) for p in p_test])
    bolge = pd.DataFrame({"karar": kararlar, "y": y_test.values}).groupby("karar")["y"].agg(
        musteri="count", temerrut_orani="mean")
    bolge["pay"] = bolge["musteri"] / len(y_test)

    metrikler = {
        "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
        "pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
        "ks": round(float((tpr - fpr).max()), 4),
        "gini": round(float(2 * roc_auc_score(y_test, p_test) - 1), 4),
        "brier": round(float(brier_score_loss(y_test, p_test)), 4),
        f"precision_esik_{esik_onay}": round(float(precision_score(y_test, ikili)), 4),
        f"recall_esik_{esik_onay}": round(float(recall_score(y_test, ikili)), 4),
<<<<<<< HEAD
        "yanlis_onay_fn": int(fn),
        "yanlis_ret_fp": int(fp),
    }
    bolgeler = {
        k: {"pay": round(float(v.pay), 3), "temerrut_orani": round(float(v.temerrut_orani), 3)}
        for k, v in bolge.iterrows()
    }

    meta = {
        "model": f"CalibratedClassifierCV(RandomForest, {kalibrasyon_yontemi}, cv=3)",
        "kalibrasyon_yontemi": kalibrasyon_yontemi,
        "oof_kalibrasyon_brier": oof_brier_karsilastirma,
=======
        "yanlis_onay_fn": int(fn), "yanlis_ret_fp": int(fp),
    }
    bolgeler = {k: {"pay": round(float(v.pay), 3), "temerrut_orani": round(float(v.temerrut_orani), 3)}
                for k, v in bolge.iterrows()}

    meta = {
        "model": "CalibratedClassifierCV(RandomForest, sigmoid, cv=3)",
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
        "ozellikler": OZELLIK_SIRASI,
        "esik_onay": esik_onay,
        "esik_red": ESIK_RED,
        "maliyetler": {"yanlis_onay": YANLIS_ONAY_MALIYETI, "yanlis_ret": YANLIS_RET_MALIYETI},
        "esik_secimi": "Egitim verisinde 5 katli capraz dogrulama (out-of-fold) olasiliklariyla",
        "test_metrikleri": metrikler,
        "test_karar_bolgeleri": bolgeler,
        "veri": "UCI Default of Credit Card Clients (Yeh, 2009), CC BY 4.0, Tayvan 2005",
        "egitim_tarihi": date.today().isoformat(),
        "sklearn_surumu": sklearn.__version__,
    }

    os.makedirs(os.path.dirname(MODEL_YOLU), exist_ok=True)
    joblib.dump(model, MODEL_YOLU, compress=3)
    with open(META_YOLU, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

<<<<<<< HEAD
    print(json.dumps({
        "kalibrasyon_yontemi": kalibrasyon_yontemi,
        "esik_onay": esik_onay,
        "esik_red": ESIK_RED,
        **metrikler,
    }, indent=2))
=======
    print(json.dumps({"esik_onay": esik_onay, "esik_red": ESIK_RED, **metrikler}, indent=2))
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
    print(bolge.round(3))
    print("Kaydedildi:", MODEL_YOLU)


if __name__ == "__main__":
<<<<<<< HEAD
    main()
=======
    main()
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
