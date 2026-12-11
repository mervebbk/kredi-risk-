"""Onay takvimi: "Gecikmesiz ilerlersem kaç ay sonra Onayla bölgesine girerim?"

Mevcut öneri modülü (oneri.py) yalnızca BUGÜN değiştirilebilecek iki alana bakar. Gecikme geçmişi bugün
değiştirilemez ama zamanla eskir: model son 6 ayın gecikmesini görür. Bu modül, kullanıcının her ay
düzenli ödediği ve her ay kart borcundan `aylik_borc_azaltma` TL düştüğü bir geleceği ay ay simüle eder.

Varsayımlar (ekranda da gösterilir):
- Yeni harcama yapılmaz ve hiçbir ay gecikme olmaz.
- Mevcut gecikmeler en yakın aylarda yaşanmıştır (en kötümser varsayım: en geç eskiyen gecikmeler).
  g gecikmeli ay varsa, m gecikmesiz ay sonra 6 aylık pencerede min(g, 6 - m) gecikmeli ay kalır.
- Pencerede gecikme kaldığı sürece en uzun gecikme değişmez, son ay gecikmesi ilk ayda sıfırlanır.
- Kart borcu limitin %5'inin altına indirilmez: eğitim verisinde kullanımı sıfıra yakın kartlar (çoğunlukla atıl
  kartlar) ayrı bir davranış gösterir ve borcu tamamen bitirmek riski yapay olarak artırabilir.
- Model Tayvan verisiyle eğitildiği için sonuç bir tahmindir, bankanın kararı değildir.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from decision_support import karar_ver
from features import kullanici_ozellikleri

PENCERE = 6
ASGARI_KULLANIM = 0.05


def onay_takvimi(model, kart_limiti: float, ort_borc: float, ort_odeme: float, gecikme_sayisi: int,
                 en_uzun_gecikme: int, yas: int, aylik_borc_azaltma: float, esik_onay: float, esik_red: float,
                 ay_sayisi: int = 12, duzelt: Callable[[float], float] | None = None,
                 son_ay_gecikme: int = 0) -> pd.DataFrame:
    """Ay 0 (bugün) ile `ay_sayisi` arasındaki her ay için risk ve karar tablosu döndürür."""
    satirlar = []
    for ay in range(ay_sayisi + 1):
        borc = max(ASGARI_KULLANIM * kart_limiti, ort_borc - aylik_borc_azaltma * ay) if ay else ort_borc
        # Ay 0 kullanıcının girdiği gerçek durumdur; ödeme tutarını sabit tutup borç düştükçe oran artar.
        kalan_gecikme = int(gecikme_sayisi) if ay == 0 else max(0, min(int(gecikme_sayisi), PENCERE - ay))
        en_uzun = int(en_uzun_gecikme) if kalan_gecikme > 0 else 0
        son_ay = int(son_ay_gecikme) if ay == 0 else 0
        girdi = kullanici_ozellikleri(kart_limiti, borc, ort_odeme + (aylik_borc_azaltma if ay else 0),
                                      kalan_gecikme, en_uzun, son_ay, yas)
        risk = float(model.predict_proba(girdi)[0, 1])
        if duzelt is not None:
            risk = float(duzelt(risk))
        satirlar.append({"ay": ay, "borc_tl": borc, "limit_kullanimi": float(girdi["limit_kullanim_orani"].iloc[0]),
                         "gecikme_sayisi": kalan_gecikme, "risk": risk, "karar": karar_ver(risk, esik_onay, esik_red)})
    return pd.DataFrame(satirlar)


def ilk_onay_ayi(takvim: pd.DataFrame) -> int | None:
    """Karar ilk kez 'Onayla' olan ay (zaten onaylıysa 0); hiç olmazsa None."""
    uygun = takvim.loc[takvim["karar"] == "Onayla", "ay"]
    return int(uygun.iloc[0]) if len(uygun) else None


def bekleme_karsilastirmasi(bugun, sonra) -> pd.DataFrame:
    """Bankaların `degerlendir` sonuçlarını (bugün ve bekledikten sonra) yan yana koyar.

    Tablo, "şimdi mi başvurayım, beklemeli miyim?" sorusu içindir. Gelir, taksit yükü ve istenen kredi
    aynı kabul edilir; yalnızca model riski (dolayısıyla karar) takvime göre değişir.
    """
    sonra_by = {r.banka: r for r in sonra}
    satirlar = []
    for r in bugun:
        s = sonra_by[r.banka]
        satirlar.append({"Banka": r.banka, "Bugün": r.ihtimal, "Bekledikten sonra": s.ihtimal,
                         "İyileşti": s.ihtimal != r.ihtimal and _SIRA[s.ihtimal] < _SIRA[r.ihtimal],
                         "Aylık taksit (TL)": s.taksit_tl})
    return pd.DataFrame(satirlar)


_SIRA = {"Yüksek": 0, "Orta": 1, "Düşük": 2, "Uygun değil": 3}
