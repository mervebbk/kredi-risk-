"""Model açıklamasını sade Türkçe cümlelere çevirir (SHAP veya medyan referanslı etkiden)."""
from __future__ import annotations

import pandas as pd

# özellik -> (kullanıcıya gösterilen ad, değeri yazıya döken fonksiyon)
_ETIKET = {
    "limit_kullanim_orani": ("kart limit kullanımınız", lambda v: f"%{v * 100:.0f}"),
    "odeme_orani": ("ekstre borcunuzdan ödediğiniz pay", lambda v: f"%{v * 100:.0f}"),
    "gecikme_sayisi": ("ödemenin geciktiği ay sayısı", lambda v: f"{int(v)} ay"),
    "en_uzun_gecikme": ("en uzun gecikme süresi", lambda v: f"{int(v)} ay"),
    "son_ay_gecikme": ("son ayki gecikme", lambda v: f"{int(v)} ay"),
    "AGE": ("yaşınız", lambda v: f"{int(v)}"),
}
_ESIK_PUAN = 0.5  # bu kadar yüzde puandan küçük etkiler "etkisiz" sayılır


def _ifade(ad: str, girdi: pd.DataFrame) -> str:
    etiket, bicim = _ETIKET[ad]
    return f"{etiket} ({bicim(float(girdi[ad].iloc[0]))})"


def aciklama_metni(etki: pd.Series, girdi: pd.DataFrame, ilk: int = 2) -> str:
    """etki: özellik -> olasılığa katkı (0-1 ölçeğinde; pozitif = riski artırır). girdi: tek satırlık model girdisi."""
    puan = (etki * 100).sort_values()
    artiran = [a for a, v in puan[::-1].items() if v >= _ESIK_PUAN][:ilk]
    azaltan = [a for a, v in puan.items() if v <= -_ESIK_PUAN][:ilk]
    satirlar = []
    if artiran:
        satirlar.append("**Riskinizi en çok artıran:** " + "; ".join(
            f"{_ifade(a, girdi)} (yaklaşık +{puan[a]:.1f} puan)" for a in artiran))
    if azaltan:
        satirlar.append("**Riskinizi en çok azaltan:** " + "; ".join(
            f"{_ifade(a, girdi)} (yaklaşık {puan[a]:.1f} puan)" for a in azaltan))
    if not satirlar:
        return "Hiçbir bilgi sizin riskinizi tipik bir müşteriden belirgin biçimde ayırmıyor."
    return "\n\n".join(satirlar)
