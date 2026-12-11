"""Veri kaynaklarının otomatik doğrulaması.

Amaç: hocanın "veri nereden geldi?" sorusuna her çalıştırmada kanıtlanabilir cevap vermek.
Her kontrol (ad, durum, ayrıntı) döndürür. Durum: "ok", "uyari" (dikkat) veya "hata" (veri bozuk).

Komut satırı:  python src/veri_dogrulama.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from datetime import date

import pandas as pd

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAM = os.path.join(KOK, "data", "raw", "UCI_Credit_Card.csv")
DIS = os.path.join(KOK, "data", "external")

UCI_SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"
UCI_SATIR, UCI_SUTUN = 30000, 25
UCI_TEMERRUT = 0.2212
HEDEF = "default.payment.next.month"
KAYNAK_DURUMLARI = {"resmi_site", "ikincil_site", "bulunamadi"}
ESKI_GUN = 30  # bu kadar günden eski faiz/erişim tarihi uyarı üretir


@dataclass
class Kontrol:
    ad: str
    durum: str      # "ok" | "uyari" | "hata"
    ayrinti: str


def _ok(ad, ayrinti): return Kontrol(ad, "ok", ayrinti)
def _uyari(ad, ayrinti): return Kontrol(ad, "uyari", ayrinti)
def _hata(ad, ayrinti): return Kontrol(ad, "hata", ayrinti)


def _tarih(x) -> date | None:
    try:
        return date.fromisoformat(str(x))
    except ValueError:
        return None


def uci_kontrol(yol: str = HAM) -> list[Kontrol]:
    ad = "UCI ham veri"
    if not os.path.exists(yol):
        return [_hata(ad, "data/raw/UCI_Credit_Card.csv bulunamadı (data/raw/README.md'deki adresten indirin).")]
    sonuc = []
    with open(yol, "rb") as f:
        ozet = hashlib.sha256(f.read()).hexdigest()
    sonuc.append(_ok(f"{ad}: değişmemiş", "SHA-256 kayıtlı değerle aynı.") if ozet == UCI_SHA256
                 else _uyari(f"{ad}: değişmiş olabilir", "SHA-256 kayıtlı değerle farklı; ham veri değiştirilmemeli."))
    df = pd.read_csv(yol)
    if df.shape == (UCI_SATIR, UCI_SUTUN):
        sonuc.append(_ok(f"{ad}: boyut", f"{UCI_SATIR:,} kayıt x {UCI_SUTUN} sütun (UCI no 350 ile aynı)."))
    else:
        sonuc.append(_hata(f"{ad}: boyut", f"Beklenen {UCI_SATIR}x{UCI_SUTUN}, bulunan {df.shape[0]}x{df.shape[1]}."))
    if HEDEF in df.columns and set(df[HEDEF].unique()) <= {0, 1}:
        oran = float(df[HEDEF].mean())
        durum = _ok if abs(oran - UCI_TEMERRUT) < 0.001 else _uyari
        sonuc.append(durum(f"{ad}: temerrüt oranı", f"%{oran * 100:.2f} (uygulamadaki taban oranı %22,1 ile tutarlı olmalı)."))
    else:
        sonuc.append(_hata(f"{ad}: hedef sütunu", f"'{HEDEF}' yok veya 0/1 dışında değer içeriyor."))
    return sonuc


def findeks_kontrol(dizin: str = DIS) -> list[Kontrol]:
    ad = "Findeks bantları"
    df = pd.read_csv(os.path.join(dizin, "findeks_bantlari.csv")).sort_values("min_not")
    sonuc = []
    bosluk = (df["min_not"].iloc[1:].to_numpy() != df["max_not"].iloc[:-1].to_numpy() + 1).any()
    kapsam = df["min_not"].iloc[0] == 0 and df["max_not"].iloc[-1] == 1900
    sonuc.append(_ok(f"{ad}: kapsam", "0-1900 arası boşluksuz ve çakışmasız (Findeks sayfasındaki aralıkla aynı).") if (kapsam and not bosluk)
                 else _hata(f"{ad}: kapsam", "Bantlar 0-1900 aralığını boşluksuz kapatmıyor."))
    eksik = df["kaynak"].isna().sum() + df["erisim_tarihi"].isna().sum()
    sonuc.append(_ok(f"{ad}: kaynak", "Her satırda URL ve erişim tarihi var.") if eksik == 0
                 else _hata(f"{ad}: kaynak", f"{eksik} hücrede kaynak/tarih eksik."))
    resmi = df["kaynak"].astype(str).str.contains("findeks.com").all()
    sonuc.append(_ok(f"{ad}: kaynak türü", "Bant aralıkları Findeks'in resmi ürün sayfasından alındı.") if resmi
                 else _uyari(f"{ad}: kaynak türü", "İkincil kaynak; Findeks'in resmi sayfasıyla doğrulanmalı."))
    return sonuc


def bddk_kontrol(dizin: str = DIS) -> list[Kontrol]:
    ad = "BDDK vade kuralları"
    df = pd.read_csv(os.path.join(dizin, "bddk_vade_kurallari.csv")).sort_values("tutar_alt_tl")
    sonuc = []
    bitisik = (df["tutar_alt_tl"].iloc[1:].to_numpy() == df["tutar_ust_tl"].iloc[:-1].to_numpy()).all()
    azalan = df["azami_vade_ay"].is_monotonic_decreasing
    sonuc.append(_ok(f"{ad}: tutarlılık", "Tutar kademeleri bitişik; tutar arttıkça vade azalıyor.") if (bitisik and azalan)
                 else _hata(f"{ad}: tutarlılık", "Kademeler çakışıyor/boşluk var ya da vade tutarla birlikte artıyor."))
    resmi = df["kaynak"].astype(str).str.contains("bddk.org.tr").all()
    sonuc.append(_ok(f"{ad}: kaynak türü", "Kademeler BDDK'nın 13.02.2025 tarihli 11152 sayılı kararından alındı (resmi).") if resmi
                 else _uyari(f"{ad}: teyit", "Bankaların sayfalarından alındı; BDDK'nın resmi karar metniyle teyit edilmeli."))
    return sonuc


def banka_kontrol(dizin: str = DIS, bugun: date | None = None) -> list[Kontrol]:
    ad = "Banka kriterleri"
    bugun = bugun or date.today()
    df = pd.read_csv(os.path.join(dizin, "banka_kriterleri.csv"))
    sonuc = []
    gecersiz = df[~df["kaynak_durumu"].isin(KAYNAK_DURUMLARI)]
    sonuc.append(_ok(f"{ad}: kaynak durumu", f"{len(df)} bankanın hepsinde geçerli.") if gecersiz.empty
                 else _hata(f"{ad}: kaynak durumu", f"Geçersiz değer: {', '.join(gecersiz['banka'])}."))
    url_eksik = df[(df["kaynak_durumu"] != "bulunamadi") & (df["kaynak_kural_url"].isna() | df["erisim_tarihi"].isna())]
    sonuc.append(_ok(f"{ad}: URL ve tarih", "Kaynağı bulunan her bankada kural URL'si ve erişim tarihi var.") if url_eksik.empty
                 else _hata(f"{ad}: URL ve tarih", f"Eksik: {', '.join(url_eksik['banka'])}."))
    sayim = df["kaynak_durumu"].value_counts()
    sonuc.append(_ok(f"{ad}: kaynak dağılımı",
                     f"{sayim.get('resmi_site', 0)} resmi, {sayim.get('ikincil_site', 0)} ikincil, "
                     f"{sayim.get('bulunamadi', 0)} bulunamadı."))
    tarihler = [_tarih(x) for x in df["faiz_tarihi"].dropna()]
    eski = [t for t in tarihler if t is None or (bugun - t).days > ESKI_GUN]
    sonuc.append(_ok(f"{ad}: faiz güncelliği", f"Tüm faiz tarihleri son {ESKI_GUN} gün içinde.") if not eski
                 else _uyari(f"{ad}: faiz güncelliği",
                             f"{len(eski)} faiz {ESKI_GUN} günden eski; faizler günlük değişir, sunumdan önce güncelleyin."))
    return sonuc


def sentetik_kontrol(dizin: str = DIS) -> list[Kontrol]:
    df = pd.read_csv(os.path.join(dizin, "ornek_profiller.csv"))
    ad = "Örnek profiller"
    if (df["veri_turu"] == "sentetik").all():
        return [_ok(f"{ad}: sentetik", f"{len(df)} profilin hepsi 'sentetik' olarak işaretli (gerçek kişi değil).")]
    return [_hata(f"{ad}: sentetik", "Sentetik olarak işaretlenmemiş satır var.")]


def tbb_kontrol(dizin: str = DIS) -> list[Kontrol]:
    ad = "TBB takip verisi"
    df = pd.read_csv(os.path.join(dizin, "tbb_takip.csv"))
    sonuc = []
    sonuc.append(_ok(f"{ad}: kaynak", "Her satırda kaynak URL'si var.") if df["kaynak"].notna().all()
                 else _hata(f"{ad}: kaynak", "Kaynak URL'si eksik satır var."))
    sonuc.append(_uyari(f"{ad}: kaynak türü", "Haber sitesi aktarımı (ikincil); yalnızca bağlam için, model bu veriyle eğitilmedi."))
    return sonuc


def tum_kontroller(bugun: date | None = None) -> list[Kontrol]:
    return [*uci_kontrol(), *findeks_kontrol(), *bddk_kontrol(), *banka_kontrol(bugun=bugun),
            *sentetik_kontrol(), *tbb_kontrol()]


if __name__ == "__main__":
    isaret = {"ok": "[OK]   ", "uyari": "[UYARI]", "hata": "[HATA] "}
    kontroller = tum_kontroller()
    for k in kontroller:
        print(f"{isaret[k.durum]} {k.ad}: {k.ayrinti}")
    sys.exit(1 if any(k.durum == "hata" for k in kontroller) else 0)
