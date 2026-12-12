# Model Karşılaştırması (Eğitim verisi, 5 katlı CV)

| Model | ROC-AUC | PR-AUC | KS | Gini | Brier |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0.7522 | 0.5188 | 0.4076 | 0.5044 | 0.1388 |
| Random Forest (ham) | 0.7686 | 0.5491 | 0.4239 | 0.5371 | 0.1352 |
| Random Forest (balanced, sigmoid kalibre) | 0.7688 | 0.5480 | 0.4252 | 0.5376 | 0.1358 |
| XGBoost (ham) | 0.7696 | 0.5543 | 0.4214 | 0.5391 | 0.1349 |

> Not: Brier skoru düşük olan model olasılık kalibrasyonu açısından daha tutarlıdır.

## %95 Güven Aralıkları (bootstrap, 500 yeniden örnekleme)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Lojistik Regresyon | 0.7522 [0.7438, 0.7604] | 0.5196 [0.5034, 0.5338] | 0.1389 [0.1358, 0.1420] |
| Random Forest (ham) | 0.7687 [0.7613, 0.7765] | 0.5497 [0.5349, 0.5633] | 0.1353 [0.1324, 0.1383] |
| Random Forest (balanced, sigmoid kalibre) | 0.7689 [0.7615, 0.7766] | 0.5485 [0.5340, 0.5622] | 0.1359 [0.1329, 0.1387] |
| XGBoost (ham) | 0.7696 [0.7622, 0.7774] | 0.5549 [0.5395, 0.5690] | 0.1350 [0.1321, 0.1379] |

## Modeller Arası ROC-AUC Farkı (eşleştirilmiş bootstrap)

| Karşılaştırma (A - B) | ROC-AUC farkı [%95 GA] | Fark 0'dan ayırt edilebilir mi? |
|---|---|---|
| Lojistik Regresyon - Random Forest (ham) | -0.0165 [-0.0202, -0.0128] | evet |
| Lojistik Regresyon - Random Forest (balanced, sigmoid kalibre) | -0.0168 [-0.0205, -0.0129] | evet |
| Lojistik Regresyon - XGBoost (ham) | -0.0175 [-0.0215, -0.0134] | evet |
| Random Forest (ham) - Random Forest (balanced, sigmoid kalibre) | -0.0003 [-0.0008, +0.0003] | hayır |
| Random Forest (ham) - XGBoost (ham) | -0.0010 [-0.0023, +0.0006] | hayır |
| Random Forest (balanced, sigmoid kalibre) - XGBoost (ham) | -0.0007 [-0.0020, +0.0006] | hayır |

> Yorum: Aralık 0'ı içeriyorsa iki model arasındaki fark istatistiksel olarak ayırt edilemez. Bu nedenle model seçimi yalnızca AUC'ye değil, kalibrasyona ve yorumlanabilirliğe de dayanır.
