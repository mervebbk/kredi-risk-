# Dış Veriler

- `findeks_bantlari.csv`: Findeks risk grupları (0-1900). Aralıklar Findeks'in resmi ürün sayfasından (12.12.2026); `risk_duzeyi` etiketleri bizim özetimiz.
- `bddk_vade_kurallari.csv`: Tutara göre azami tüketici kredisi vadesi (125.000 TL'ye kadar 36, 250.000 TL'ye kadar 24, üstü 12 ay). Kaynak: BDDK Kurul Kararı 13.02.2025, sayı 11152 (bddk.org.tr, 12.12.2026'da doğrulandı).
- `banka_kriterleri.csv`: 13 banka için kamuya açık şartlar ve referans faiz. Her satırda kaynak URL ve erişim tarihi var.
  - `kaynak_durumu`: `resmi_site` (bankanın kendi sayfası), `ikincil_site` (karşılaştırma sitesi), `bulunamadi`.
  - Boş hücre = kaynakta yayımlanmamış. Bankalar asgari gelir ve borç/gelir eşiği yayımlamıyor (yalnızca Akbank %50 taksit/gelir sınırı belirtiyor).
  - `referans_faiz_yuzde`: karşılaştırma sitesindeki 50.000 TL / 24 ay tablosu. Ay/yıl belirtilmiyor, **aylık varsayıldı**. Günlük değişir; sunumdan önce güncelleyin.
- `ornek_profiller.csv`: SENTETİK Türk örnek profilleri (gerçek kişi değildir).
