"""Karar destek kurallari. Esikler tek kaynaktan (models/model_metadata.json) okunur."""
import json
import math
import os

KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
META_YOLU = os.path.join(KOK, "models", "model_metadata.json")
MODEL_YOLU = os.path.join(KOK, "models", "kredi_risk_modeli_oransal.pkl")
HAM_VERI_YOLU = os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv")


def ham_veri_yolu() -> str:
    """Ham veri dosyasının yolu; yoksa nereden indirileceğini söyleyen anlaşılır bir hata verir."""
    if not os.path.exists(HAM_VERI_YOLU):
        raise FileNotFoundError(
            "Ham veri bulunamadı: data/raw/UCI_Credit_Card.csv. UCI deposundan indirip bu klasöre koyun "
            "(https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Ayrıntı: data/raw/README.md")
    return HAM_VERI_YOLU


def meta_yukle(yol: str = META_YOLU) -> dict:
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def karar_ver(risk_olasiligi: float, esik_onay: float, esik_red: float) -> str:
    """Temerrut olasiligina gore karar: Onayla / Manuel İnceleme / Reddet."""
    if risk_olasiligi < esik_onay:
        return "Onayla"
    if risk_olasiligi < esik_red:
        return "Manuel İnceleme"
    return "Reddet"


# UCI egitim verisindeki temerrut orani (30.000 kayit, data/raw/UCI_Credit_Card.csv)
EGITIM_TEMERRUT_ORANI = 0.2212


def taban_orani_duzelt(p: float, kaynak_oran: float = EGITIM_TEMERRUT_ORANI, hedef_oran: float = EGITIM_TEMERRUT_ORANI) -> float:
    """Temerrut olasiligini farkli bir populasyonun taban oranina uyarlar (prior shift duzeltmesi).

    Model Tayvan verisinde (%22.1 temerrut) kalibre edilmistir. Hedef populasyonun temerrut orani
    farkliysa, logit uzayinda sabit kaydirma uygulanir: logit(p') = logit(p) + logit(hedef) - logit(kaynak).
    Yalnizca taban orani degisir; ozellik-temerrut iliskisinin ayni kaldigi varsayilir (guclu bir varsayim).
    hedef_oran == kaynak_oran ise p degismez.
    """
    for ad, d in (("p", p), ("kaynak_oran", kaynak_oran), ("hedef_oran", hedef_oran)):
        if not 0 < d < 1:
            if ad == "p" and d in (0, 1):
                return float(d)
            raise ValueError(f"{ad} 0 ile 1 arasinda olmali: {d}")
    logit = lambda x: math.log(x / (1 - x))
    z = logit(p) + logit(hedef_oran) - logit(kaynak_oran)
    return 1 / (1 + math.exp(-z))
