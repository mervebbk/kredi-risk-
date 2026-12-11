import os
import numpy as np
import pandas as pd
from decision_support import KOK, karar_ver, meta_yukle
from features import OZELLIK_SIRASI

HEDEF = "default.payment.next.month"
def senaryolar(model, girdi_df):
    """Mevcut girdide tekil iyileştirmeler yapıldığında risk ve kararın nasıl değişeceğini döndürür."""
    meta = meta_yukle()
    esik_onay = meta["esik_onay"]
    esik_red = meta["esik_red"]

    baz_x = girdi_df[OZELLIK_SIRASI]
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
    s2["limit_kullanim_orani"] = s2["limit_kullanim_orani"] * 0.5
    adaylar.append(("Ortalama borç yarıya inse", s2))

    # 3. Ödeme tutarını %50 artırma
    s3 = girdi_df.copy()
    s3["odeme_orani"] = (s3["odeme_orani"] * 1.5).clip(upper=1.0)
    adaylar.append(("Aylık ödeme %50 artsa", s3))

    satirlar = []
    for etiket, df_s in adaylar:
        x_s = df_s[OZELLIK_SIRASI]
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
def aciklama(model, girdi_df, referans):
    """Medyan referanslı etki: her özellik tipik (medyan) değere çekilirse risk ne kadar değişir.

    Dönen seri: özellik -> olasılığa katkı (0-1 ölçeğinde; pozitif = riski artırır).
    """
    x = girdi_df[OZELLIK_SIRASI].iloc[[0]].reset_index(drop=True)
    medyan = referans[OZELLIK_SIRASI].median()
    baz = float(model.predict_proba(x)[0, 1])
    etki = {}
    for ad in OZELLIK_SIRASI:
        x_med = x.copy()
        x_med[ad] = medyan[ad]
        etki[ad] = baz - float(model.predict_proba(x_med)[0, 1])
    return pd.Series(etki, name="Medyan referanslı etki")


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
