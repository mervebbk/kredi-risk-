import os

import joblib

from analiz import adalet, test_verisi
from decision_support import KOK, MODEL_YOLU, meta_yukle
from features import oransal_ozellikler

df = test_verisi()
esik = meta_yukle()["esik_onay"]
risk = joblib.load(MODEL_YOLU).predict_proba(oransal_ozellikler(df))[:, 1]
tablo, ozet = adalet(df, risk, esik)
metin = (f"# Adalet Analizi\n\nTest kümesi: {len(df)} kişi, onay eşiği: {esik}. "
         "Özet tabloda 100 kişiden küçük gruplar dışarıdadır.\n")
for baslik, t in (("Özet", ozet), ("Gruplar", tablo)):
    t = t.round(3)
    satirlar = [list(t.columns), ["---"] * len(t.columns), *t.values.tolist()]
    metin += f"\n## {baslik}\n\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in satirlar)
os.makedirs(os.path.join(KOK, "reports"), exist_ok=True)
with open(os.path.join(KOK, "reports", "adalet_analizi.md"), "w", encoding="utf-8") as f:
    f.write(metin)
print(metin)
