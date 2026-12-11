"""Para birimine bagimsiz (oransal) ozellikler.

UCI verisindeki tutarlar Tayvan dolari cinsindendir. Tutarlar yerine oranlar kullanilirsa ayni
ozellikler TL icin de ayni anlami tasir. Model bu 6 ozellikle egitilir ve uygulama da ayni
fonksiyonlarla ozellik uretir (egitim ve tahmin tutarli kalir).
"""
import numpy as np
import pandas as pd

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Modelin bekledigi sutun sirasi (egitim ve tahminde ayni olmali)
OZELLIK_SIRASI = [
    "limit_kullanim_orani",
    "odeme_orani",
    "gecikme_sayisi",
    "en_uzun_gecikme",
    "son_ay_gecikme",
    "AGE",
]


def oransal_ozellikler(df: pd.DataFrame) -> pd.DataFrame:
    """Ham UCI sutunlarindan oransal ozellikler hesaplar."""
    out = pd.DataFrame(index=df.index)
    limit = df["LIMIT_BAL"].replace(0, np.nan)

    out["limit_kullanim_orani"] = (df[BILL_COLS].mean(axis=1) / limit).clip(0, 2)
    toplam_fatura = df[BILL_COLS].clip(lower=0).sum(axis=1).replace(0, np.nan)
    out["odeme_orani"] = (df[PAYAMT_COLS].sum(axis=1) / toplam_fatura).fillna(1).clip(0, 1)
    out["gecikme_sayisi"] = (df[PAY_COLS] > 0).sum(axis=1)
    out["en_uzun_gecikme"] = df[PAY_COLS].clip(lower=0).max(axis=1)
    out["son_ay_gecikme"] = df["PAY_0"].clip(lower=0)
    out["AGE"] = df["AGE"]
    return out.fillna(0)[OZELLIK_SIRASI]


def kullanici_ozellikleri(
    kart_limiti: float,
    ort_aylik_borc: float,
    ort_aylik_odeme: float,
    gecikme_sayisi: int,
    en_uzun_gecikme_ay: int,
    son_ay_gecikme_ay: int,
    yas: int,
) -> pd.DataFrame:
    """Kullanicinin uygulamaya girdigi (TL cinsinden) bilgilerden model girdisi uretir.

    Tutarlar ayni para biriminde olmalidir; yalnizca oranlar kullanilir.
    gecikme_sayisi: son 6 ayda odemenin gecikildigi ay sayisi (0-6).
    en_uzun_gecikme_ay / son_ay_gecikme_ay: gecikilen ay sayisi (0 = gecikme yok).
    """
    limit_orani = 0.0 if kart_limiti <= 0 else min(max(ort_aylik_borc / kart_limiti, 0.0), 2.0)
    odeme_orani = 1.0 if ort_aylik_borc <= 0 else min(max(ort_aylik_odeme / ort_aylik_borc, 0.0), 1.0)
<<<<<<< HEAD
    son_ay = max(0, int(son_ay_gecikme_ay))
    en_uzun = max(0, int(en_uzun_gecikme_ay), son_ay)
    gecikme_adet = min(max(0, int(gecikme_sayisi)), 6)
    if gecikme_adet == 0 and en_uzun > 0:
        gecikme_adet = 1

    satir = {
        "limit_kullanim_orani": limit_orani,
        "odeme_orani": odeme_orani,
        "gecikme_sayisi": gecikme_adet,
        "en_uzun_gecikme": en_uzun,
        "son_ay_gecikme": son_ay,
        "AGE": max(0, int(yas)),
=======
    satir = {
        "limit_kullanim_orani": limit_orani,
        "odeme_orani": odeme_orani,
        "gecikme_sayisi": int(gecikme_sayisi),
        "en_uzun_gecikme": int(en_uzun_gecikme_ay),
        "son_ay_gecikme": int(son_ay_gecikme_ay),
        "AGE": int(yas),
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
    }
    return pd.DataFrame([satir])[OZELLIK_SIRASI]
