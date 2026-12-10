"""Güncel (oransal) model için adalet analizi, yerel açıklama ve senaryolar."""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from decision_support import ham_veri_yolu
from features import oransal_ozellikler

HEDEF = "default.payment.next.month"


def test_verisi():
    """train.py ile aynı test bölünmesi."""
    df = pd.read_csv(ham_veri_yolu())
    return train_test_split(df, test_size=0.20, random_state=42, stratify=df[HEDEF])[1]


def adalet(df, risk, esik):
    """Riskli = otomatik onaylanmayan (risk >= eşik)."""
    d = df.assign(riskli=risk >= esik, y=df[HEDEF])
    gruplar = {
        "Cinsiyet": d["SEX"].map({1: "Erkek", 2: "Kadın"}),
        "Yaş": pd.cut(d["AGE"], [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]),
        "Eğitim": d["EDUCATION"].map({1: "Lisansüstü", 2: "Üniversite", 3: "Lise"}).fillna("Diğer"),
        "Medeni durum": d["MARRIAGE"].map({1: "Evli", 2: "Bekar"}).fillna("Diğer"),
    }
    satirlar = [{"Özellik": oz, "Grup": str(ad), "Kişi": len(x), "Gerçek temerrüt": x.y.mean(),
                 "Onay oranı": 1 - x.riskli.mean(), "Yanlış pozitif oranı": x.riskli[x.y == 0].mean(),
                 "Yakalama (TPR)": x.riskli[x.y == 1].mean()}
                for oz, g in gruplar.items() for ad, x in d.groupby(g, observed=True)]
    tablo = pd.DataFrame(satirlar)
    ozet = []
    for oz, t in tablo[tablo["Kişi"] >= 100].groupby("Özellik"):
        ozet.append({"Özellik": oz,
                     "Onay oranı min/maks": t["Onay oranı"].min() / t["Onay oranı"].max(),
                     "FPR farkı": t["Yanlış pozitif oranı"].max() - t["Yanlış pozitif oranı"].min(),
                     "TPR farkı": t["Yakalama (TPR)"].max() - t["Yakalama (TPR)"].min()})
    return tablo, pd.DataFrame(ozet)


def aciklama(model, girdi, referans):
    """Her özelliği medyanla değiştirip risk farkını ölçer (SHAP/LIME değildir)."""
    p = model.predict_proba(girdi)[0, 1]
    etki = {}
    for c in girdi.columns:
        x = girdi.astype(float)
        x[c] = referans[c].median()
        etki[c] = p - model.predict_proba(x)[0, 1]
    return pd.Series(etki, name="Riske etkisi").sort_values(key=abs, ascending=False)


def senaryolar(model, girdi):
    once = model.predict_proba(girdi)[0, 1]
    degisimler = {
        "Hiç gecikme olmasaydı": {"gecikme_sayisi": 0, "en_uzun_gecikme": 0, "son_ay_gecikme": 0},
        "Borcun tamamı ödenseydi": {"odeme_orani": 1.0},
        "Limit kullanımı yarı olsaydı": {"limit_kullanim_orani": girdi["limit_kullanim_orani"].iloc[0] / 2},
    }
    satirlar = []
    for ad, yeni in degisimler.items():
        p = model.predict_proba(girdi.assign(**yeni))[0, 1]
        satirlar.append({"Senaryo": ad, "Yeni risk (%)": round(p * 100, 1),
                         "Değişim (puan)": round((p - once) * 100, 1)})
    return pd.DataFrame(satirlar)
