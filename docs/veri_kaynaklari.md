# Veri Kaynakları ve Lisanslar

## 1. Model eğitim verisi

| Alan | Bilgi |
|---|---|
| Ad | Default of Credit Card Clients |
| Kaynak | UCI Machine Learning Repository, veri seti no 350 |
| Bağlantı | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| DOI | https://doi.org/10.24432/C55S3H |
| Oluşturan | I-Cheng Yeh |
| Kapsam | Tayvan, Nisan-Eylül 2005 aylık ödeme kayıtları |
| Boyut | 30.000 kayıt, 23 açıklayıcı değişken, ikili hedef (bir sonraki ay temerrüt) |
| Lisans | CC BY 4.0 (atıf zorunlu) |

**Atıf:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

**Sınırlılık:** Veri Tayvan kredi kartı müşterilerine aittir ve 2005 dönemini kapsar. Türkiye'deki
bireysel kredi kararlarını doğrudan temsil etmez. Türkiye uyarlaması oransal özelliklerle
(limit kullanım oranı, ödeme oranı, gecikme sayısı) ve aşağıdaki kamuya açık kaynaklarla yapılmıştır.

## 2. Türkiye'ye özgü kamuya açık kaynaklar

| Kaynak | Kullanım | Durum |
|---|---|---|
| Findeks kredi notu bantları (0-1900) | `data/external/findeks_bantlari.csv` | Eklendi; bant aralıkları Findeks'in resmi sayfasıyla (findeks.com/urunler/findeks-kredi-notu) doğrulandı (12 Aralık 2026). Bant başına "risk düzeyi" etiketleri bizim özetimizdir |
| TCMB EVDS faiz istatistikleri | Ortalama kredi faizi (API anahtarı gerekir) | Yapılacak, seri kodu doğrulanmalı |
| BDDK kararları (bddk.org.tr) | Yasal sınırlar (kart limiti / gelir vb.) | Yapılacak, resmi siteden teyit edilmeli |
| BDDK vade kademeleri | `data/external/bddk_vade_kurallari.csv` | BDDK resmi sitesindeki 13.02.2025 tarihli, 11152 sayılı Kurul Kararı ile doğrulandı (12 Aralık 2026). Karar metninde yürürlük tarihi yok. 2026 için daha yeni bir değişiklik bulunamadı, ancak BDDK'nın tüm karar listesi okunamadı |
| Banka kriterleri ve referans faiz | `data/external/banka_kriterleri.csv` | 13 banka eklendi; resmi site veya ikincil kaynak, her satırda URL ve tarih |

## 3. Sentetik / örnek veri

`data/external/ornek_profiller.csv` içindeki kişiler **sentetiktir**, gerçek kişileri
temsil etmez. Uygulamanın Türkiye senaryolarında nasıl davrandığını göstermek içindir.

## 4. Ham veri kuralı

Ham veri değiştirilmez. İşlenmiş veriler `data/processed/` altına yazılır.

## 5. Banka modülünün sınırları

- Bankaların onay kriterleri ve risk iştahı kamuya açık değildir. Modül onay tahmini değil, **ön değerlendirmedir**.
- Bankaların çoğu asgari gelir ve borç/gelir eşiği yayımlamaz. Yalnızca yaş (18), belgelenmiş gelir, azami vade ve
  (Akbank için) %50 taksit/gelir sınırı kaynaklıdır. Diğer bankalarda %50 referans değer kullanılır ve bu bir varsayımdır.
- Referans faizler ikincil bir siteden alınmıştır (11 Aralık 2026'da 50.000 TL / 24 ay tablosuyla yenilendi; QNB, TEB ve Odeabank değişti, VakıfBank, Akbank ve Garanti BBVA sayfada karşılaştırılabilir ürünle bulunamadığı için eski değer/boşluk kaldı), aylık varsayılmıştır ve günlük değişir.
- Yapı Kredi için kaynak sayfada kural metni okunamadı, Garanti BBVA için faiz alınamadı; eksik faiz yerine diğer bankaların ortancası kullanılır ve ekranda belirtilir.
- Şekerbank, Fibabanka, Anadolubank, Alternatif Bank ve katılım bankaları henüz eklenmedi.

## 6. Otomatik doğrulama

`python src/veri_dogrulama.py` ham verinin SHA-256 özetini, boyutunu ve temerrüt oranını; dış CSV'lerin kaynak URL,
tarih ve tutarlılığını kontrol eder. Aynı kontroller uygulamanın "Veri kaynakları" sekmesinde de görünür.
Faiz tarihi 30 günden eskiyse uyarı verir.
