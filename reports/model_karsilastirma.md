<<<<<<< HEAD
# Model Karşılaştırması (Eğitim verisi, 5 katlı CV)

| Model | ROC-AUC | PR-AUC | KS | Gini | Brier |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0.7522 | 0.5188 | 0.4076 | 0.5044 | 0.1388 |
| Random Forest (ham) | 0.7686 | 0.5491 | 0.4239 | 0.5371 | 0.1352 |
| Random Forest (balanced, sigmoid kalibre) | 0.7688 | 0.5480 | 0.4252 | 0.5376 | 0.1358 |
| XGBoost (ham) | 0.7696 | 0.5543 | 0.4214 | 0.5391 | 0.1349 |

> Not: Brier skoru düşük olan model olasılık kalibrasyonu açısından daha tutarlıdır.
=======
# Model Karşılaştırması (kalibrasyonsuz, 5 katlı CV)

| Model | ROC-AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|
| Lojistik Regresyon | 0.7522 | 0.5188 | 0.4076 | 0.1388 |
| Random Forest | 0.7686 | 0.5491 | 0.4239 | 0.1352 |
| XGBoost | 0.7696 | 0.5543 | 0.4214 | 0.1349 |
>>>>>>> ae380dd140a6d30c1531c4cf697db5aeac09bca4
