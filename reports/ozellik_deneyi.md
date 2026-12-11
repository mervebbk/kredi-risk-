# Ek Özellik Ablasyonu (eğitim verisi, eşleştirilmiş 5 katlı CV)

Her satır, temel 6 özelliğe aday özelliklerin eklenmesiyle elde edilen sonuçtur. Fark sütunları aynı katmanlarda temel modele göre alınmıştır. Test verisi kullanılmamıştır.

| Özellik kümesi | ROC-AUC | PR-AUC | Brier | ΔROC-AUC (ort.) | Δ std | ΔAUC > 0 olan katman |
|---|---|---|---|---|---|---|
| Mevcut 6 özellik (temel) | 0.7693 | 0.5509 | 0.1358 | - | - | - |
| + tam_odeme_ay (PAY<=-1 sayisi) | 0.7701 | 0.5500 | 0.1360 | +0.0008 | 0.0006 | 5/5 |
| + asgari_odeme_ay (PAY==0 sayisi) | 0.7702 | 0.5495 | 0.1359 | +0.0009 | 0.0010 | 4/5 |
| + gecikme_siddeti (toplam gecikme ayi) | 0.7691 | 0.5504 | 0.1359 | -0.0002 | 0.0006 | 2/5 |
| + son3_gecikme (son 3 ayda gecikme) | 0.7691 | 0.5494 | 0.1359 | -0.0002 | 0.0004 | 2/5 |
| + odeme_limit_orani (ort. odeme / limit) | 0.7694 | 0.5496 | 0.1359 | +0.0001 | 0.0004 | 2/5 |
| + fatura_trendi ((son-ilk ekstre) / limit) | 0.7723 | 0.5525 | 0.1357 | +0.0030 | 0.0018 | 5/5 |
| + fatura_trendi + gecikme_siddeti + odeme_limit_orani | 0.7723 | 0.5535 | 0.1355 | +0.0029 | 0.0013 | 5/5 |

**Yorum:** Kazanımlar çok küçüktür (en fazla yaklaşık +0.003 ROC-AUC). Fatura trendi tüm katmanlarda tutarlı (+0.003) fayda sağlar; tam/asgari ödeme sayıları yaklaşık +0.001 ile pratikte ihmal edilebilir, gecikme şiddeti, son 3 ay gecikmesi ve ödeme/limit oranı ise katkı vermez. Mevcut gecikme özellikleri bu bilgiyi zaten büyük ölçüde taşımaktadır.
