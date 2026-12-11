# Dış Veriler

- `findeks_bantlari.csv`: Findeks risk grupları (ikincil kaynaktan; Findeks'in resmi sayfasıyla doğrulanmalı).
- `bddk_vade_kurallari.csv`: Tutara göre azami ihtiyaç kredisi vadesi (125.000 TL'ye kadar 36, 250.000 TL'ye kadar 24, üstü 12 ay). Ziraat, İş Bankası ve Garanti BBVA sayfalarından alındı; BDDK metniyle teyit edilmeli.
- `banka_kriterleri.csv`: 13 banka için kamuya açık şartlar ve referans faiz. Her satırda kaynak URL ve erişim tarihi var.
  - `kaynak_durumu`: `resmi_site` (bankanın kendi sayfası), `ikincil_site` (karşılaştırma sitesi), `bulunamadi`.
  - Boş hücre = kaynakta yayımlanmamış. Bankalar asgari gelir ve borç/gelir eşiği yayımlamıyor (yalnızca Akbank %50 taksit/gelir sınırı belirtiyor).
  - `referans_faiz_yuzde`: karşılaştırma sitesindeki 50.000 TL / 24 ay tablosu. Ay/yıl belirtilmiyor, **aylık varsayıldı**. Günlük değişir; sunumdan önce güncelleyin.
- `ornek_profiller.csv`: SENTETİK Türk örnek profilleri (gerçek kişi değildir).
