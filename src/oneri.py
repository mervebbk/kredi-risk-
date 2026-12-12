"""Kısıtlı karşı-olgusal öneri: "Nasıl onay alırım?"

Kullanıcının kısa vadede gerçekten değiştirebileceği iki alan üzerinde arama yapılır:
- kart limit kullanım oranı (borcu azaltarak düşürülebilir)
- ödeme oranı (ekstreden daha fazla ödeyerek yükseltilebilir)

Gecikme geçmişi (gecikme sayısı, en uzun gecikme, son ay gecikmesi) ve yaş sabit tutulur; bunlar bugün değiştirilemez.
Arama, hedef karar bölgesine ulaşan en küçük değişiklikleri bulur ve TL karşılığıyla sunar.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

DEGISTIRILEBILIR = ("limit_kullanim_orani", "odeme_orani")


@dataclass
class Yol:
    ad: str                      # "Sadece borcu azalt" gibi kısa başlık
    yeni_limit_orani: float
    yeni_odeme_orani: float
    yeni_risk: float             # 0-1
    borc_azaltma_tl: float       # kart borcundan düşülmesi gereken tutar (aylık ekstre ortalaması)
    ek_odeme_tl: float           # ekstreden her ay fazladan ödenmesi gereken tutar

    def ozet(self) -> str:
        parcalar = []
        if self.borc_azaltma_tl > 0:
            parcalar.append(f"kart borcunuzu yaklaşık {_tl(self.borc_azaltma_tl)} azaltın "
                            f"(limit kullanımı %{self.yeni_limit_orani * 100:.0f})")
        if self.ek_odeme_tl > 0:
            parcalar.append(f"ekstreden ödediğiniz payı %{self.yeni_odeme_orani * 100:.0f}'e çıkarın "
                            f"(aylık yaklaşık {_tl(self.ek_odeme_tl)} daha fazla ödeyin)")
        metin = " ve ".join(parcalar)
        return metin[:1].upper() + metin[1:] + f". Tahmini yeni risk: %{self.yeni_risk * 100:.1f}."


def _tl(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".") + " TL"


def _risk(model, satirlar: pd.DataFrame, duzelt: Callable[[float], float] | None) -> np.ndarray:
    p = model.predict_proba(satirlar)[:, 1]
    return p if duzelt is None else np.array([duzelt(float(x)) for x in p])


def onay_yollari(model, girdi: pd.DataFrame, hedef_esik: float, kart_limiti: float, ort_borc: float,
                 duzelt: Callable[[float], float] | None = None, adim: int = 20) -> list[Yol]:
    """Riski `hedef_esik` altına indiren en az çabalı yolları döndürür (boşsa: bu iki alanla mümkün değil).

    hedef_esik: ulaşılmak istenen üst sınır (ör. onay eşiği 0.21; Reddet için önce manuel inceleme eşiği 0.50).
    kart_limiti, ort_borc: TL karşılıklarını hesaplamak için.
    duzelt: uygulamadaki taban oranı düzeltmesi gibi olasılık dönüşümü (verilmezse model olasılığı kullanılır).
    """
    l0 = float(girdi["limit_kullanim_orani"].iloc[0])
    o0 = float(girdi["odeme_orani"].iloc[0])
    if _risk(model, girdi, duzelt)[0] < hedef_esik:
        return []

    limitler = np.linspace(l0, 0.0, adim + 1)           # kullanım sadece azalabilir
    odemeler = np.linspace(o0, 1.0, adim + 1)           # ödeme oranı sadece artabilir
    L, O = np.meshgrid(limitler, odemeler, indexing="ij")
    ag = pd.concat([girdi] * L.size, ignore_index=True).astype(float)
    ag["limit_kullanim_orani"] = L.ravel()
    ag["odeme_orani"] = O.ravel()
    p = _risk(model, ag, duzelt).reshape(L.shape)
    uygun = p < hedef_esik

    def yol(ad, i, j):
        yeni_l, yeni_o = float(limitler[i]), float(odemeler[j])
        borc_azalt = max(0.0, (l0 - yeni_l) * kart_limiti)
        # yeni borç üzerinden ödeme: ödeme oranı artışının TL karşılığı (azalan borca göre)
        yeni_borc = max(0.0, ort_borc - borc_azalt)
        mevcut_odeme = o0 * ort_borc
        gereken_odeme = yeni_o * yeni_borc
        return Yol(ad, yeni_l, yeni_o, float(p[i, j]), borc_azalt, max(0.0, gereken_odeme - mevcut_odeme) if yeni_o > o0 else 0.0)

    yollar: list[Yol] = []
    # 1) Yalnızca borcu azalt (ödeme oranı sabit: j = 0)
    i_uygun = np.where(uygun[:, 0])[0]
    if len(i_uygun):
        yollar.append(yol("Sadece borcu azalt", int(i_uygun.min()), 0))
    # 2) Yalnızca ödeme oranını artır (limit kullanımı sabit: i = 0)
    j_uygun = np.where(uygun[0, :])[0]
    if len(j_uygun):
        yollar.append(yol("Sadece daha fazla öde", 0, int(j_uygun.min())))
    # 3) Dengeli: iki alandaki göreli çabanın toplamı en küçük olan
    cabalar = (np.abs(l0 - L) / max(l0, 1e-9)) + (np.abs(O - o0) / max(1 - o0, 1e-9))
    cabalar = np.where(uygun, cabalar, np.inf)
    if np.isfinite(cabalar).any():
        i, j = np.unravel_index(np.argmin(cabalar), cabalar.shape)
        if i > 0 and j > 0:
            yollar.append(yol("Dengeli yol (ikisi birlikte)", int(i), int(j)))
    return yollar


def hedef_bolge_esigi(karar: str, esik_onay: float, esik_red: float) -> tuple[str, float] | None:
    """Mevcut karara göre bir üst hedef: Reddet -> Manuel İnceleme (p < esik_red), Manuel İnceleme -> Onayla."""
    if karar == "Reddet":
        return "Manuel İnceleme", esik_red
    if karar == "Manuel İnceleme":
        return "Onayla", esik_onay
    return None
