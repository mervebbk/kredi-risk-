<<<<<<< HEAD
import os
import numpy as np
import pandas as pd
from decision_support import KOK, karar_ver, meta_yukle
from features import oransal_ozellikler

HEDEF = "default.payment.next.month"
def senaryolar(model, girdi_df):
    """Mevcut girdide tekil iyileştirmeler yapıldığında risk ve kararın nasıl değişeceğini döndürür."""
    meta = meta_yukle()
    esik_onay = meta["esik_onay"]
    esik_red = meta["esik_red"]

    baz_x = oransal_ozellikler(girdi_df)
    baz_risk = float(model.predict_proba(baz_x)[0, 1])
    baz_karar = karar_ver(baz_risk, esik_onay, esik_red)

    adaylar = []

    # 1. Gecikmeleri sıfırlama
    s1 = girdi_df.copy()
    for col in ("gecikme_sayisi", "en_uzun_gecikme", "son_ay_gecikme"):
        if col in s1.columns:
            s1[col] = 0
    adaylar.append(("Gecikmeler sıfırlansa", s1))

    # 2. Kart borcunu %50 azaltma
    s2 = girdi_df.copy()
    if "ort_borc" in s2.columns:
        s2["ort_borc"] = s2["ort_borc"] * 0.5
    adaylar.append(("Ortalama borç yarıya inse", s2))

    # 3. Ödeme tutarını %50 artırma
    s3 = girdi_df.copy()
    if "ort_odeme" in s3.columns:
        s3["ort_odeme"] = s3["ort_odeme"] * 1.5
    adaylar.append(("Aylık ödeme %50 artsa", s3))

    satirlar = []
    for etiket, df_s in adaylar:
        x_s = oransal_ozellikler(df_s)
        p_s = float(model.predict_proba(x_s)[0, 1])
        k_s = karar_ver(p_s, esik_onay, esik_red)
        fark_puan = (p_s - baz_risk) * 100
        satirlar.append({
            "Senaryo": etiket,
            "Yeni Risk (%)": f"%{p_s * 100:.1f}",
            "Değişim (puan)": f"{fark_puan:+.1f}",
            "Yeni Karar": k_s,
            "Mevcut Karar": baz_karar,
        })

    return pd.DataFrame(satirlar)
def test_verisi():
    """Train/test ayrımındaki %20 test alt kümesini döndürür."""
    from sklearn.model_selection import train_test_split
    from decision_support import KOK

    veri_yolu = os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv")
    df = pd.read_csv(veri_yolu)
    _, test = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df[HEDEF],
    )
    return test
def adalet(df, onay_veya_grup, esik: float = 0.25, grup_kolonu: str = "SEX"):
    """Grup bazında onay/risk tablosu ve kısa özet metni döndürür."""
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame(), "Veri bulunamadı."

    dizi = np.asarray(onay_veya_grup)

    # Eğer onay maskesi/olasılığı geldiyse eşiğe göre onay durumuna çevir
    if dizi.dtype == bool:
        onay_durumu = dizi.astype(int)
    elif np.issubdtype(dizi.dtype, np.number):
        # 0/1 dizisi veya olasılık dizisi: eşik altında kalanları onaylanmış say
        benzersiz = set(np.unique(dizi[~np.isnan(dizi)])) if len(dizi) > 0 else set()
        if benzersiz.issubset({0, 1, 0.0, 1.0}):
            onay_durumu = (dizi == 1).astype(int)
        else:
            onay_durumu = (dizi < float(esik)).astype(int)
    else:
        onay_durumu = pd.Series(dizi).astype(bool).astype(int).to_numpy()

    if grup_kolonu in df.columns:
        gruplar = df[grup_kolonu]
        grup_adi = grup_kolonu
    else:
        gruplar = pd.Series(["Tümü"] * len(df), index=df.index)
        grup_adi = "Grup"

    calisma = pd.DataFrame({
        grup_adi: gruplar.to_numpy() if hasattr(gruplar, "to_numpy") else gruplar,
        "_onay": onay_durumu,
    })

    tablo = (
        calisma.groupby(grup_adi, dropna=False)
        .agg(
            kisi_sayisi=("_onay", "size"),
            onay_sayisi=("_onay", "sum"),
            onay_orani=("_onay", "mean"),
        )
        .reset_index()
    )

    if len(tablo) == 0:
        ozet = "Grup özeti oluşturulamadı."
    else:
        min_oran = float(tablo["onay_orani"].min())
        max_oran = float(tablo["onay_orani"].max())
        fark_puan = (max_oran - min_oran) * 100
        ozet = f"Gruplar arası onay oranı farkı {fark_puan:.1f} puan."

    return tablo, ozet
=======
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
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
