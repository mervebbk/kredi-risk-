import os
import sys

import joblib
import streamlit as st

# src/ klasöründeki ortak kodu kullan (eğitim ve tahmin aynı özellikleri üretir)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pandas as pd  # noqa: E402

import analiz  # noqa: E402
import bank_matching  # noqa: E402
import xai  # noqa: E402
from decision_support import (EGITIM_TEMERRUT_ORANI, MODEL_YOLU, karar_ver, meta_yukle,  # noqa: E402
                              taban_orani_duzelt)
from features import kullanici_ozellikleri, oransal_ozellikler  # noqa: E402

st.set_page_config(page_title="Kredi Riski Tahmin Sistemi", page_icon="🏦", layout="wide")


@st.cache_resource
def yukle():
    return joblib.load(MODEL_YOLU), meta_yukle()


model, meta = yukle()
ESIK_ONAY = meta["esik_onay"]
ESIK_RED = meta["esik_red"]

st.title("Açıklanabilir Yapay Zekâ Tabanlı Kredi Riski Tahmini")
st.caption(
    "Akademik amaçlı karar destek prototipi. Model, Tayvan kredi kartı verisiyle (UCI, 2005) eğitilmiştir; "
    "gerçek bir kredi başvurusu kararı değildir."
)


@st.cache_data
def test_hazirla():
    df = analiz.test_verisi()
    X = oransal_ozellikler(df)
    return df, X, model.predict_proba(X)[:, 1]


df_test, X_test, p_test = test_hazirla()
t1, t2, t3, t4, t5 = st.tabs(["Başvuru", "Toplu tahmin", "Maliyet analizi", "Adalet analizi", "Türkiye görünümü"])

with t1:
    profiller = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "external", "ornek_profiller.csv"))
    secim = st.selectbox("Örnek profil (sentetik)", ["Kendim gireceğim", *profiller["profil"]])
    o = None if secim == "Kendim gireceğim" else profiller[profiller["profil"] == secim].iloc[0]

    def v(sutun, varsayilan):
        return varsayilan if o is None else int(o[sutun])

    st.header("Kredi Kartı Bilgileriniz")
    sol, sag = st.columns(2)
    with sol:
        kart_limiti = st.number_input("Toplam kart limiti (TL)", min_value=1000, value=v("toplam_kart_limiti_tl", 50000), step=1000)
        ort_borc = st.number_input("Son 6 ayda ortalama aylık ekstre borcu (TL)", min_value=0, value=v("kart_borcu_tl", 15000), step=500)
        ort_odeme = st.number_input("Son 6 ayda ortalama aylık ödediğiniz tutar (TL)", min_value=0, value=v("aylik_odenen_tl", 5000), step=500)
        yas = st.number_input("Yaş", min_value=18, max_value=79, value=v("yas", 30))
    with sag:
        gecikme_sayisi = st.slider("Son 6 ayda kaç ay ödeme gecikti?", 0, 6, v("son_6_ay_gecikme_sayisi", 0))
        en_uzun = st.slider("En uzun gecikme (ay)", 0, 8, v("en_uzun_gecikme_ay", 0))
        son_ay = st.slider("Son ayda gecikme (ay, 0 = gecikme yok)", 0, 8, 0)

    st.header("Kredi Talebiniz")
    k1, k2 = st.columns(2)
    with k1:
        aylik_gelir = st.number_input("Aylık net gelir (TL)", min_value=0, value=v("aylik_gelir_tl", 40000), step=1000)
        istenen_tutar = st.number_input("İstediğiniz kredi tutarı (TL)", min_value=1000, value=50000, step=1000)
        vade = st.slider("İstediğiniz vade (ay)", 3, 36, 24)
    with k2:
        mevcut_borc = st.number_input("Mevcut aylık kredi/kart taksit ödemeleriniz (TL)", min_value=0, value=0, step=500)
        gelir_belgesi = st.checkbox("Gelirimi belgeleyebilirim (bordro, vergi levhası, emekli belgesi vb.)", value=True)
        findeks = st.number_input("Findeks kredi notunuz (bilmiyorsanız 0)", min_value=0, max_value=1900, value=v("findeks_notu", 0), step=10)

    en_uzun = max(en_uzun, son_ay)
    if gecikme_sayisi == 0 and en_uzun > 0:
        st.warning("Gecikme ay sayısı 0 iken en uzun gecikme 0'dan büyük olamaz; gecikme ay sayısı 1 kabul edildi.")
        gecikme_sayisi = 1

    if yas < 21:
        st.warning("Eğitim verisinde 21 yaş altı yok; bu yaş için tahmin güvenilir değildir.")

    with st.expander("Gelişmiş: hedef popülasyon temerrüt oranı (senaryo)"):
        st.caption(
            "Model Tayvan verisinde (%22,1 temerrüt) kalibre edilmiştir. Türkiye için gerçek bir temerrüt oranı "
            "bilmiyorsanız varsayılan değeri değiştirmeyin. Değiştirirseniz yalnızca olasılık sabit bir kaydırmayla "
            "uyarlanır (taban oranı düzeltmesi); özellik-temerrüt ilişkisinin aynı kaldığı varsayılır ve eşikler değişmez."
        )
        hedef_oran = st.number_input("Hedef popülasyon temerrüt oranı (%)", min_value=1.0, max_value=60.0,
                                     value=round(EGITIM_TEMERRUT_ORANI * 100, 1), step=0.5)

    if st.button("Riski Hesapla", type="primary"):
        girdi = kullanici_ozellikleri(kart_limiti, ort_borc, ort_odeme, gecikme_sayisi, en_uzun, son_ay, yas)
        risk = float(model.predict_proba(girdi)[0, 1])
        if abs(hedef_oran / 100 - EGITIM_TEMERRUT_ORANI) > 1e-9:
            risk = taban_orani_duzelt(risk, EGITIM_TEMERRUT_ORANI, hedef_oran / 100)
            st.info(f"Olasılık, hedef popülasyon temerrüt oranı %{hedef_oran:.1f} varsayımıyla uyarlandı (senaryo).")
        karar = karar_ver(risk, ESIK_ONAY, ESIK_RED)

        st.subheader("Tahmin Sonucu")
        st.metric("Temerrüt Risk Olasılığı", f"%{risk * 100:.1f}")
        if karar == "Onayla":
            st.success(f"Karar önerisi: {karar}")
        elif karar == "Manuel İnceleme":
            st.warning(f"Karar önerisi: {karar}")
        else:
            st.error(f"Karar önerisi: {karar}")

        st.caption(
            f"Karar bölgeleri: %{ESIK_ONAY * 100:.0f} altı Onayla, %{ESIK_ONAY * 100:.0f}-%{ESIK_RED * 100:.0f} "
            f"Manuel İnceleme, %{ESIK_RED * 100:.0f} ve üzeri Reddet."
        )
        with st.expander("Modele giren özellikler"):
            st.dataframe(girdi)

        st.subheader("Bu sonucu ne etkiledi?")
        st.caption("Pozitif değer: bu bilgi, tipik müşteriye göre riski artırıyor.")
        etki = analiz.aciklama(model, girdi, X_test)
        st.bar_chart(etki)
        for ad, fonk in (("SHAP", xai.shap_etkileri), ("LIME", xai.lime_etkileri)):
            st.subheader(f"{ad} açıklaması")
            try:
                st.bar_chart(fonk(model, girdi, X_test))
            except ImportError:
                st.info(f"{ad} için: pip install {ad.lower()}")
        st.subheader("Ne farklı olsaydı?")
        st.dataframe(analiz.senaryolar(model, girdi), hide_index=True)
        st.download_button(
            "Karar raporunu indir",
            f"Risk: %{risk * 100:.1f}\nKarar: {karar}\n\n{etki.round(3).to_string()}\n",
            "karar_raporu.txt", on_click="ignore")

        st.header("Banka Ön Uygunluk ve Maliyet Karşılaştırması")
        st.info(
            "Bankaların gerçek onay kriterleri ve risk iştahı gizlidir. Bu tablo bir onay tahmini değildir. Model riski "
            "bankadan bağımsızdır; bankalar yalnızca yayımladıkları şartlar (yaş, belge, vade, taksit/gelir sınırı) ve "
            "referans faiz bakımından ayrışır. Ayrıca model kredi kartı temerrüdü verisiyle eğitildiği için ihtiyaç "
            "kredisi sonucu yalnızca bir ön değerlendirmedir."
        )
        sonuclar = bank_matching.degerlendir(
            risk_olasiligi=risk,
            karar=karar,
            yas=int(yas),
            aylik_gelir=float(aylik_gelir),
            istenen_tutar=float(istenen_tutar),
            vade_ay=int(vade),
            mevcut_aylik_borc_odemesi=float(mevcut_borc),
            gelir_belgesi_var=gelir_belgesi,
            findeks_notu=int(findeks) if findeks > 0 else None,
        )
        tablo = pd.DataFrame([{
            "Banka": r.banka,
            "Ön uygunluk": r.ihtimal,
            "Aylık taksit (TL)": r.taksit_tl,
            "Toplam geri ödeme (TL)": r.toplam_geri_odeme_tl,
            "Vade (ay)": r.uygulanan_vade_ay,
            "Alabileceğiniz azami tutar (TL)": r.azami_tutar_tl,
            "Referans faiz (%)": r.faiz_yuzde,
            "Kaynak": r.kaynak_durumu,
        } for r in sonuclar])
        st.dataframe(tablo, width="stretch", hide_index=True)

        for r in sonuclar:
            if r.notlar:
                with st.expander(f"{r.banka}: notlar"):
                    for n in r.notlar:
                        st.write("- " + n)

        st.caption(
            "Referans faizler ikincil bir karşılaştırma sitesinden alınmış, tarihli (Kasım-Aralık 2026) ve günlük değişen "
            "değerlerdir; aylık oldukları varsayılmıştır. Masraf, vergi ve sigorta dahil değildir. "
            "Azami tutar yalnızca taksit/gelir sınırına göre hesaplanır; bankanın vereceği limit farklı olabilir."
        )


with t2:
    st.write("UCI veri seti sütunlarını içeren bir CSV yükleyin.")
    dosya = st.file_uploader("CSV dosyası", type="csv")
    if dosya:
        toplu = pd.read_csv(dosya)
        try:
            toplu["Risk"] = model.predict_proba(oransal_ozellikler(toplu))[:, 1]
        except KeyError as hata:
            st.error(f"Eksik sütun: {hata}")
        else:
            toplu["Karar"] = [karar_ver(p, ESIK_ONAY, ESIK_RED) for p in toplu["Risk"]]
            st.dataframe(toplu)
            st.download_button("Sonuçları indir", toplu.to_csv(index=False), "sonuclar.csv")

with t3:
    oran = st.slider("Yanlış onay, yanlış redden kaç kat pahalı?", 1, 10, 5)
    y = df_test[analiz.HEDEF].to_numpy()
    maliyet = pd.Series({e / 100: oran * ((p_test < e / 100) & (y == 1)).sum()
                         + ((p_test >= e / 100) & (y == 0)).sum() for e in range(5, 81)})
    st.line_chart(maliyet)
    st.write(f"Test verisinde en düşük maliyetli eşik: **{maliyet.idxmin():.2f}**")
    st.caption("Keşif amaçlıdır; uygulamanın eşiği eğitim verisinde seçilmiştir.")

with t4:
    esik = st.slider("Karar eşiği", 0.05, 0.80, float(ESIK_ONAY), 0.01)
    tablo_adalet, ozet = analiz.adalet(df_test, p_test, esik)
    st.dataframe(ozet, hide_index=True)
    st.dataframe(tablo_adalet, hide_index=True)
    st.caption("Modelin girdileri arasında yaş vardır; cinsiyet, eğitim ve medeni durum yoktur.")

with t5:
    tbb = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "external", "tbb_takip.csv"))
    st.subheader("Yasal takibe giren kişi sayısı (aylık)")
    st.line_chart(tbb.set_index("donem")[["kredi_karti_takip_kisi", "bireysel_kredi_takip_kisi"]])
    st.caption("TBB Risk Merkezi verileri, haber sitesi (alomaliye.com) aktarımıyla. Yalnızca bağlam içindir; "
               "model bu verilerle eğitilmemiştir ve tahmini değiştirmez.")
