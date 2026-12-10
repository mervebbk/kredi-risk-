"""Eğitim verisinde 5 katlı çapraz doğrulama ile model karşılaştırması."""
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decision_support import KOK
from features import oransal_ozellikler

df = pd.read_csv(os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv"))
hedef = "default.payment.next.month"
egitim = train_test_split(df, test_size=0.2, random_state=42, stratify=df[hedef])[0]
X, y = oransal_ozellikler(egitim), egitim[hedef]
modeller = {
    "Lojistik Regresyon": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=50, random_state=42),
}
try:
    from xgboost import XGBClassifier
    modeller["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
except ImportError:
    print("xgboost kurulu değil, atlandı.")
satirlar = ["| Model | ROC-AUC | PR-AUC | KS | Brier |", "|---|---|---|---|---|"]
for ad, m in modeller.items():
    p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    fpr, tpr, _ = roc_curve(y, p)
    satirlar.append(f"| {ad} | {roc_auc_score(y, p):.4f} | {average_precision_score(y, p):.4f} | "
                    f"{(tpr - fpr).max():.4f} | {brier_score_loss(y, p):.4f} |")
metin = "# Model Karşılaştırması (kalibrasyonsuz, 5 katlı CV)\n\n" + "\n".join(satirlar) + "\n"
with open(os.path.join(KOK, "reports", "model_karsilastirma.md"), "w", encoding="utf-8") as f:
    f.write(metin)
print(metin)
