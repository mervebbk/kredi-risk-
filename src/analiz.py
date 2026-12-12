"""Test verisi, medyan referanslı açıklama, sabit senaryolar ve adalet analizi."""
from __future__ import annotations

import numpy as np
import pandas as pd

from decision_support import karar_ver, ham_veri_yolu, meta_yukle

HEDEF = "default.payment.next.month"
MIN_GRUP = 100  # özet tabloda bundan küçük gruplar dışarıda bırakılır


def test_verisi() -> pd.DataFrame:
    """Eğitimle aynı ayrımdaki (%20, random_state=42, stratify) test alt kümesini döndürür."""
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(ham_veri_yolu())
    return train_test_split(df, test_size=0.20, random_state=42, stratify=df[HEDEF])[1]


def aciklama(model, girdi: pd.DataFrame, referans: pd.DataFrame) -> pd.Series:
    """Medyan referanslı özellik etkisi.

    Her özellik tek tek referans verinin medyanına çekilir; olasılıktaki fark o özelliğin katkısıdır
    (pozitif = bu değer, tipik müşteriye göre riski artırıyor). SHAP/LIME kurulu değilse yedek olarak kullanılır.
    """
    x = girdi.iloc[[0]]
    medyan = referans.median()
    p = float(model.predict_proba(x)[0, 1])
    etki = {}
    for ad in x.columns:
        x_ref = x.copy()
        x_ref[ad] = medyan[ad]
        etki[ad] = p - float(model.predict_proba(x_ref)[0, 1])
    return pd.Series(etki, name="Medyan referanslı etki")


def senaryolar(model, girdi: pd.DataFrame, esik_onay: float | None = None, esik_red: float | None = None,
               duzelt=None) -> pd.DataFrame:
    """Sabit "ne farklı olsaydı?" senaryoları (girdi: modelin 6 oransal özelliği, tek satır)."""
    meta = meta_yukle()
    esik_onay = meta["esik_onay"] if esik_onay is None else esik_onay
    esik_red = meta["esik_red"] if esik_red is None else esik_red

    def risk(x: pd.DataFrame) -> float:
        p = float(model.predict_proba(x)[0, 1])
        return duzelt(p) if duzelt else p

    x0 = girdi.iloc[[0]]
    r0 = risk(x0)
    adaylar = {
        "Hiç gecikme olmasaydı": x0.assign(gecikme_sayisi=0, en_uzun_gecikme=0, son_ay_gecikme=0),
        "Ekstre borcu tamamen ödenseydi": x0.assign(odeme_orani=1.0),
        "Limit kullanımı yarıya insaydı": x0.assign(limit_kullanim_orani=x0["limit_kullanim_orani"] * 0.5),
    }
    satirlar = [{"Senaryo": "Şu anki durum", "Risk (%)": round(r0 * 100, 1), "Değişim (puan)": 0.0,
                 "Karar": karar_ver(r0, esik_onay, esik_red)}]
    for ad, x in adaylar.items():
        r = risk(x)
        satirlar.append({"Senaryo": ad, "Risk (%)": round(r * 100, 1), "Değişim (puan)": round((r - r0) * 100, 1),
                         "Karar": karar_ver(r, esik_onay, esik_red)})
    return pd.DataFrame(satirlar)


def _gruplar(df: pd.DataFrame) -> dict[str, pd.Series]:
    egitim = {1: "Lisansüstü", 2: "Üniversite", 3: "Lise"}
    medeni = {1: "Evli", 2: "Bekar"}
    return {
        "Cinsiyet": df["SEX"].map({1: "Erkek", 2: "Kadın"}),
        "Yaş": pd.cut(df["AGE"], [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]),
        "Eğitim": df["EDUCATION"].map(egitim).fillna("Diğer"),
        "Medeni durum": df["MARRIAGE"].map(medeni).fillna("Diğer"),
    }


def adalet(df: pd.DataFrame, risk, esik: float):
    """Gruplara göre onay oranı, yanlış pozitif (FPR) ve yakalama (TPR) oranları.

    Onay: risk < eşik. Yanlış pozitif: temerrüt etmeyecek biri reddedilmiş/işaretlenmiş (risk >= eşik).
    Dönüş: (grup tablosu, özet tablosu). Özet, en az MIN_GRUP kişilik gruplar arasındaki farkları verir.
    """
    risk = np.asarray(risk, dtype=float)
    y = df[HEDEF].to_numpy()
    isaret = risk >= esik
    satirlar = []
    for ozellik, grup in _gruplar(df).items():
        adlar = list(grup.cat.categories) if hasattr(grup, "cat") else sorted(grup.dropna().unique())
        for ad in adlar:
            m = (grup == ad).to_numpy()
            neg, poz = m & (y == 0), m & (y == 1)
            satirlar.append({
                "Özellik": ozellik, "Grup": ad, "Kişi": int(m.sum()),
                "Gerçek temerrüt": y[m].mean(),
                "Onay oranı": 1 - isaret[m].mean(),
                "Yanlış pozitif oranı": isaret[neg].mean() if neg.any() else np.nan,
                "Yakalama (TPR)": isaret[poz].mean() if poz.any() else np.nan,
            })
    tablo = pd.DataFrame(satirlar)

    ozet_satirlar = []
    for ozellik, t in tablo[tablo["Kişi"] >= MIN_GRUP].groupby("Özellik"):
        maks = t["Onay oranı"].max()
        ozet_satirlar.append({
            "Özellik": ozellik,
            "Onay oranı min/maks": t["Onay oranı"].min() / maks if maks > 0 else np.nan,
            "FPR farkı": t["Yanlış pozitif oranı"].max() - t["Yanlış pozitif oranı"].min(),
            "TPR farkı": t["Yakalama (TPR)"].max() - t["Yakalama (TPR)"].min(),
        })
    return tablo, pd.DataFrame(ozet_satirlar)
