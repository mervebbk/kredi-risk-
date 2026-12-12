"""Ek ozellik adaylari icin ablasyon deneyi (egitim verisinde, eslestirilmis 5 katli CV).

Calistirma (proje kokunden):  python src/ozellik_deneyi.py   ->  reports/ozellik_deneyi.md

Her aday ozellik, mevcut 6 ozellige tek basina eklenir ve ayni katmanlarda ayni modelle
(kalibre Random Forest) degerlendirilir. Fark, katman bazinda eslestirilerek raporlanir.
Test verisi kullanilmaz. Uretimdeki model (src/train.py) bu betikten etkilenmez.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_support import KOK  # noqa: E402
from features import BILL_COLS, PAY_COLS, PAYAMT_COLS, oransal_ozellikler  # noqa: E402
from train import HEDEF, yeni_model  # noqa: E402


def adaylar(df: pd.DataFrame) -> pd.DataFrame:
    P, B, A = df[PAY_COLS], df[BILL_COLS], df[PAYAMT_COLS]
    limit = df["LIMIT_BAL"].replace(0, np.nan)
    ek = pd.DataFrame(index=df.index)
    ek["tam_odeme_ay (PAY<=-1 sayisi)"] = (P <= -1).sum(axis=1)
    ek["asgari_odeme_ay (PAY==0 sayisi)"] = (P == 0).sum(axis=1)
    ek["gecikme_siddeti (toplam gecikme ayi)"] = P.clip(lower=0).sum(axis=1)
    ek["son3_gecikme (son 3 ayda gecikme)"] = (P[["PAY_0", "PAY_2", "PAY_3"]] > 0).sum(axis=1)
    ek["odeme_limit_orani (ort. odeme / limit)"] = (A.mean(axis=1) / limit).clip(0, 2).fillna(0)
    ek["fatura_trendi ((son-ilk ekstre) / limit)"] = ((B["BILL_AMT1"] - B["BILL_AMT6"]) / limit).clip(-2, 2).fillna(0)
    return ek


def katman_metrikleri(X, y, cv):
    sonuc = []
    for tr, te in cv.split(X, y):
        p = yeni_model().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        sonuc.append((roc_auc_score(y.iloc[te], p), average_precision_score(y.iloc[te], p),
                      brier_score_loss(y.iloc[te], p)))
    return np.array(sonuc)


def main():
    df = pd.read_csv(os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv"))
    egitim = train_test_split(df, test_size=0.20, random_state=42, stratify=df[HEDEF])[0]
    y, baz, ek = egitim[HEDEF], oransal_ozellikler(egitim), adaylar(egitim)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    b = katman_metrikleri(baz, y, cv)
    satirlar = [("Mevcut 6 özellik (temel)", b, None)]
    for c in ek:
        satirlar.append((f"+ {c}", katman_metrikleri(baz.join(ek[[c]]), y, cv), c))
    satirlar.append(("+ fatura_trendi + gecikme_siddeti + odeme_limit_orani",
                     katman_metrikleri(baz.join(ek[[c for c in ek if c.split(' ')[0] in
                                                    ("fatura_trendi", "gecikme_siddeti", "odeme_limit_orani")]]), y, cv), "x"))

    metin = ["# Ek Özellik Ablasyonu (eğitim verisi, eşleştirilmiş 5 katlı CV)\n",
             "Her satır, temel 6 özelliğe aday özelliklerin eklenmesiyle elde edilen sonuçtur. "
             "Fark sütunları aynı katmanlarda temel modele göre alınmıştır. Test verisi kullanılmamıştır.\n",
             "| Özellik kümesi | ROC-AUC | PR-AUC | Brier | ΔROC-AUC (ort.) | Δ std | ΔAUC > 0 olan katman |",
             "|---|---|---|---|---|---|---|"]
    for ad, m, c in satirlar:
        ort = m.mean(axis=0)
        if c is None:
            metin.append(f"| {ad} | {ort[0]:.4f} | {ort[1]:.4f} | {ort[2]:.4f} | - | - | - |")
        else:
            d = m[:, 0] - b[:, 0]
            metin.append(f"| {ad} | {ort[0]:.4f} | {ort[1]:.4f} | {ort[2]:.4f} | {d.mean():+.4f} | "
                         f"{d.std(ddof=1):.4f} | {(d > 0).sum()}/5 |")
    metin.append("\n**Yorum:** Kazanımlar çok küçüktür (en fazla yaklaşık +0.003 ROC-AUC). "
                 "Fatura trendi tüm katmanlarda tutarlı (+0.003) fayda sağlar; tam/asgari ödeme sayıları yaklaşık +0.001 ile "
                 "pratikte ihmal edilebilir, gecikme şiddeti, son 3 ay gecikmesi ve ödeme/limit oranı ise katkı vermez. "
                 "Mevcut gecikme özellikleri bu bilgiyi zaten büyük ölçüde taşımaktadır.\n")
    yol = os.path.join(KOK, "reports", "ozellik_deneyi.md")
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        f.write("\n".join(metin))
    print("\n".join(metin))


if __name__ == "__main__":
    main()
