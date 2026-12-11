import os
import sys

import joblib
import streamlit as st

# src/ klasöründeki ortak kodu kullan (eğitim ve tahmin aynı özellikleri üretir)
KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(KOK, "src"))
import pandas as pd  # noqa: E402

import analiz  # noqa: E402
import bank_matching  # noqa: E402
import xai  # noqa: E402
from decision_support import (EGITIM_TEMERRUT_ORANI, MODEL_YOLU, karar_ver, meta_yukle,  # noqa: E402
                              taban_orani_duzelt)
from features import OZELLIK_SIRASI, kullanici_ozellikleri, oransal_ozellikler  # noqa: E402
from metin import aciklama_metni  # noqa: E402
from oneri import hedef_bolge_esigi, onay_yollari  # noqa: E402
from takvim import bekleme_karsilastirmasi, ilk_onay_ayi, onay_takvimi  # noqa: E402
from veri_dogrulama import tum_kontroller  # noqa: E402

st.set_page_config(page_title="Kredi Riski Tahmin Sistemi", page_icon="🏦", layout="wide")

st.markdown("""
<style>
.hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: .6rem;
       background: linear-gradient(120deg, rgba(47,109,181,.22), rgba(47,109,181,.05));
       border: 1px solid rgba(47,109,181,.35);}
.hero h1 {margin: 0; font-size: 1.7rem; line-height: 1.25;}
.hero p {margin: .35rem 0 0 0; opacity: .8; font-size: .92rem;}
.karar {padding: 1rem 1.3rem; border-radius: 12px; border-left: 8px solid var(--c); background: var(--bg);}
.karar .b {font-size: .85rem; opacity: .75; margin: 0;}
.karar .r {font-size: 2.3rem; font-weight: 700; margin: .1rem 0; line-height: 1.1;}
.karar .k {font-size: 1.15rem; font-weight: 600; margin: 0;}
.gauge {position: relative; height: 14px; border-radius: 8px; overflow: hidden; display: flex; margin: 1.1rem 0 .2rem 0;}
.gauge .seg {height: 100%;}
.gauge-wrap {position: relative;}
.gauge-wrap .marker {position: absolute; top: -5px; width: 4px; height: 24px; background: currentColor; border-radius: 2px;}
.gauge-etiket {display: flex; font-size: .75rem; opacity: .7; margin-top: .25rem;}
.gauge-etiket span {white-space: nowrap; overflow: visible;}
.yol {padding: .8rem 1rem; border-radius: 10px; border: 1px solid rgba(128,128,128,.35); margin-bottom: .6rem;}
.yol b {font-size: .95rem;}
</style>
<div class="hero">
  <h1>🏦 Açıklanabilir Yapay Zekâ Tabanlı Kredi Riski Tahmini</h1>
  <p>Akademik karar destek prototipi. Model, Tayvan kredi kartı verisiyle (UCI, 2005) eğitilmiştir; gerçek bir kredi başvurusu kararı değildir.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def yukle():
    return joblib.load(MODEL_YOLU), meta_yukle()


model, meta = yukle()
ESIK_ONAY = meta["esik_onay"]
ESIK_RED = meta["esik_red"]


@st.cache_data
def test_hazirla():
    df = analiz.test_verisi()
    X = oransal_ozellikler(df)
    return df, X, model.predict_proba(X)[:, 1]


df_test, X_test, p_test = test_hazirla()


def _girdi_yap(degerler) -> pd.DataFrame:
    return pd.DataFrame([list(degerler)], columns=OZELLIK_SIRASI)


@st.cache_data(show_spinner="Açıklama hesaplanıyor...")
def shap_hesapla(degerler: tuple):
    return xai.shap_etkileri(model, _girdi_yap(degerler), X_test)


@st.cache_data(show_spinner="LIME açıklaması hesaplanıyor...")
def lime_hesapla(degerler: tuple):
    return xai.lime_etkileri(model, _girdi_yap(degerler), X_test)


RENK = {"Onayla": ("#2E9E5B", "rgba(46,158,91,.14)"),
        "Manuel İnceleme": ("#E0A100", "rgba(224,161,0,.16)"),
        "Reddet": ("#D64545", "rgba(214,69,69,.14)")}
KARAR_ACIKLAMA = {"Onayla": "Risk düşük; otomatik onay bölgesinde.",
                  "Manuel İnceleme": "Risk orta düzeyde; bir uzman değerlendirmeli.",
                  "Reddet": "Risk yüksek; reddedilme bölgesinde."}


def risk_karti(risk: float, karar: str):
    renk, zemin = RENK[karar]
    st.markdown(
        f'<div class="karar" style="--c:{renk};--bg:{zemin}">'
        f'<p class="b">Temerrüt risk olasılığı</p><p class="r">%{risk * 100:.1f}</p>'
        f'<p class="k">Karar önerisi: {karar}</p>'
        f'<p class="b">{KARAR_ACIKLAMA[karar]}</p></div>', unsafe_allow_html=True)
    onay, red = ESIK_ONAY * 100, ESIK_RED * 100
    konum = min(max(risk * 100, 0.5), 99.5)
    st.markdown(
        '<div class="gauge-wrap">'
        f'<div class="gauge"><div class="seg" style="width:{onay}%;background:#2E9E5B"></div>'
        f'<div class="seg" style="width:{red - onay}%;background:#E0A100"></div>'
        f'<div class="seg" style="width:{100 - red}%;background:#D64545"></div></div>'
        f'<div class="marker" style="left:calc({konum}% - 2px)"></div>'
        f'<div class="gauge-etiket"><span style="width:{onay}%">Onayla (&lt; %{onay:.0f})</span>'
        f'<span style="width:{red - onay}%">Manuel İnceleme (%{onay:.0f}-%{red:.0f})</span>'
        f'<span style="width:{100 - red}%;text-align:right">Reddet (≥ %{red:.0f})</span></div></div>',
        unsafe_allow_html=True)


t1, t2, t3, t4, t5, t6, t7, t8 = st.tabs(
    ["📝 Başvuru", "🏛️ Banka karşılaştırması", "📂 Toplu tahmin", "🔍 Model hakkında",
     "💰 Maliyet analizi", "⚖️ Adalet analizi", "🇹🇷 Türkiye görünümü", "📚 Veri kaynakları"])

# ------------------------------------------------------------------ Başvuru
with t1:
    profiller = pd.read_csv(os.path.join(KOK, "data", "external", "ornek_profiller.csv"))
    secim = st.selectbox("Örnek profil (sentetik)", ["Kendim gireceğim", *profiller["profil"]])
    o = None if secim == "Kendim gireceğim" else profiller[profiller["profil"] == secim].iloc[0]

    def v(sutun, varsayilan):
        return varsayilan if o is None else int(o[sutun])

    st.subheader("Kredi kartı bilgileriniz")
    sol, sag = st.columns(2)
    with sol:
        kart_limiti = st.number_input("Toplam kart limiti (TL)", min_value=1000, value=v("toplam_kart_limiti_tl", 50000), step=1000, key=f"kl{secim}")
        ort_borc = st.number_input("Son 6 ayda ortalama aylık ekstre borcu (TL)", min_value=0, value=v("kart_borcu_tl", 15000), step=500, key=f"ob{secim}")
        ort_odeme = st.number_input("Son 6 ayda ortalama aylık ödediğiniz tutar (TL)", min_value=0, value=v("aylik_odenen_tl", 5000), step=500, key=f"oo{secim}")
        yas = st.number_input("Yaş", min_value=18, max_value=79, value=v("yas", 30), key=f"y{secim}")
    with sag:
        gecikme_sayisi = st.slider("Son 6 ayda kaç ay ödeme gecikti?", 0, 6, v("son_6_ay_gecikme_sayisi", 0), key=f"gs{secim}")
        en_uzun = st.slider("En uzun gecikme (ay)", 0, 8, v("en_uzun_gecikme_ay", 0), key=f"eu{secim}")
        son_ay = st.slider("Son ayda gecikme (ay, 0 = gecikme yok)", 0, 8, 0, key=f"sa{secim}")

    st.subheader("Kredi talebiniz")
    k1, k2 = st.columns(2)
    with k1:
        aylik_gelir = st.number_input("Aylık net gelir (TL)", min_value=0, value=v("aylik_gelir_tl", 40000), step=1000, key=f"ag{secim}")
        istenen_tutar = st.number_input("İstediğiniz kredi tutarı (TL)", min_value=1000, value=50000, step=1000)
        vade = st.slider("İstediğiniz vade (ay)", 3, 36, 24)
    with k2:
        mevcut_borc = st.number_input("Mevcut aylık kredi/kart taksit ödemeleriniz (TL)", min_value=0, value=0, step=500)
        gelir_belgesi = st.checkbox("Gelirimi belgeleyebilirim (bordro, vergi levhası, emekli belgesi vb.)", value=True)
        findeks = st.number_input("Findeks kredi notunuz (bilmiyorsanız 0)", min_value=0, max_value=1900, value=v("findeks_notu", 0), step=10, key=f"fi{secim}")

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
        ham_risk = float(model.predict_proba(girdi)[0, 1])
        uyarlandi = abs(hedef_oran - round(EGITIM_TEMERRUT_ORANI * 100, 1)) > 1e-9  # ekrandaki varsayılan değer değiştiyse
        risk = taban_orani_duzelt(ham_risk, EGITIM_TEMERRUT_ORANI, hedef_oran / 100) if uyarlandi else ham_risk
        st.session_state["s"] = dict(
            girdi=girdi, risk=risk, uyarlandi=uyarlandi, hedef_oran=hedef_oran, kart_limiti=kart_limiti,
            ort_borc=ort_borc, ort_odeme=ort_odeme, yas=yas, aylik_gelir=aylik_gelir, istenen_tutar=istenen_tutar, vade=vade,
            mevcut_borc=mevcut_borc, gelir_belgesi=gelir_belgesi, findeks=findeks)

    s = st.session_state.get("s")
    if s:
        girdi, risk = s["girdi"], s["risk"]
        karar = karar_ver(risk, ESIK_ONAY, ESIK_RED)
        duzelt = ((lambda p: taban_orani_duzelt(p, EGITIM_TEMERRUT_ORANI, s["hedef_oran"] / 100))
                  if s["uyarlandi"] else None)
        degerler = tuple(float(x) for x in girdi.iloc[0])

        st.divider()
        st.header("Sonuç")
        if s["uyarlandi"]:
            st.info(f"Olasılık, hedef popülasyon temerrüt oranı %{s['hedef_oran']:.1f} varsayımıyla uyarlandı (senaryo).")
        risk_karti(risk, karar)

        # --- Sade açıklama
        st.subheader("Bu sonucu ne etkiledi?")
        try:
            etki = shap_hesapla(degerler)
            kaynak = "SHAP"
        except ImportError:
            etki = analiz.aciklama(model, girdi, X_test)
            kaynak = "medyan referanslı etki"
        st.markdown(aciklama_metni(etki, girdi))
        st.caption(f"Etkiler tipik bir müşteriye göre hesaplanır ({kaynak}); puan, risk olasılığındaki yüzde puan farkıdır.")

        # --- Nasıl onay alırım?
        st.subheader("Nasıl daha iyi bir karar alırım?")
        hedef = hedef_bolge_esigi(karar, ESIK_ONAY, ESIK_RED)
        if hedef is None:
            st.success("Mevcut bilgilerinizle zaten **Onayla** bölgesindesiniz. Limit kullanımınızı ve ödeme alışkanlığınızı korumanız yeterli.")
        else:
            hedef_ad, hedef_esik = hedef
            yollar = onay_yollari(model, girdi, hedef_esik, s["kart_limiti"], s["ort_borc"], duzelt)
            if yollar:
                st.caption(f"Hedef bölge: **{hedef_ad}**. Yalnızca kısa sürede değiştirebileceğiniz iki alan "
                           "(kart borcu ve ödeme oranı) üzerinde arama yapılır; gecikme geçmişi ve yaş sabit tutulur.")
                for y in yollar:
                    st.markdown(f'<div class="yol"><b>{y.ad}</b><br>{y.ozet()}</div>', unsafe_allow_html=True)
            else:
                st.warning(
                    f"Yalnızca kart borcunu azaltarak ve ödeme oranını artırarak **{hedef_ad}** bölgesine geçmek mümkün görünmüyor. "
                    "Bunun nedeni büyük olasılıkla gecikme geçmişidir; o bugün değiştirilemez, ancak gecikmesiz geçen her yeni ay "
                    "riskinizi zamanla düşürür.")
            st.caption("Bu öneriler modelin tahminine dayanan senaryolardır; bir bankanın onay vereceğini garanti etmez.")

            # --- Onay takvimi
            with st.expander("📅 Onay takvimi: gecikmesiz ilerlersem kaç ayda Onayla bölgesine girerim?"):
                max_azaltma = max(500, int(s["ort_borc"]))
                aylik_azaltma = st.slider("Her ay kart borcundan düşeceğim tutar (TL)", 0, max_azaltma,
                                          min(3000, max_azaltma), 500)
                takvim = onay_takvimi(model, s["kart_limiti"], s["ort_borc"], s["ort_odeme"],
                                      int(girdi["gecikme_sayisi"].iloc[0]), int(girdi["en_uzun_gecikme"].iloc[0]),
                                      s["yas"], aylik_azaltma, ESIK_ONAY, ESIK_RED, duzelt=duzelt,
                                      son_ay_gecikme=int(girdi["son_ay_gecikme"].iloc[0]))
                ay = ilk_onay_ayi(takvim)
                if ay is None:
                    st.warning("12 ay içinde bu planla Onayla bölgesine ulaşılamıyor; borç azaltma tutarını artırmayı deneyin.")
                else:
                    st.success(f"Bu planla yaklaşık **{ay}. ayda** Onayla bölgesine girersiniz (tahmin).")
                    if ay > 0:
                        satir = takvim[takvim["ay"] == ay].iloc[0]
                        ortak = dict(yas=int(s["yas"]), aylik_gelir=float(s["aylik_gelir"]),
                                     istenen_tutar=float(s["istenen_tutar"]), vade_ay=int(s["vade"]),
                                     mevcut_aylik_borc_odemesi=float(s["mevcut_borc"]),
                                     gelir_belgesi_var=s["gelir_belgesi"],
                                     findeks_notu=int(s["findeks"]) if s["findeks"] > 0 else None)
                        bugun_b = bank_matching.degerlendir(risk_olasiligi=risk, karar=karar, **ortak)
                        sonra_b = bank_matching.degerlendir(risk_olasiligi=float(satir["risk"]), karar=satir["karar"], **ortak)
                        st.markdown(f"**Şimdi mi başvurayım, {ay} ay mı bekleyeyim?** Aynı kredi talebiyle bankalara göre ön uygunluk:")
                        st.dataframe(bekleme_karsilastirmasi(bugun_b, sonra_b), hide_index=True)
                        st.caption("Gelir, taksit yükü ve talep aynı kabul edilir; yalnızca model riski değişir. Bekleme "
                                   "süresince faizlerin değişebileceğini unutmayın.")
                st.line_chart(takvim.set_index("ay")[["risk"]].assign(onay_esigi=ESIK_ONAY))
                gosterim = takvim.assign(risk=(takvim["risk"] * 100).round(1), borc_tl=takvim["borc_tl"].round(0),
                                         limit_kullanimi=(takvim["limit_kullanimi"] * 100).round(0))
                st.dataframe(gosterim.rename(columns={"ay": "Ay", "borc_tl": "Kart borcu (TL)", "limit_kullanimi": "Limit kullanımı (%)",
                                                      "gecikme_sayisi": "Pencerede gecikmeli ay", "risk": "Risk (%)", "karar": "Karar"}),
                             hide_index=True)
                st.caption("Varsayımlar: yeni harcama ve yeni gecikme yok; mevcut gecikmelerin en yakın aylarda olduğu "
                           "(en kötümser durum) kabul edilir ve 6 aylık pencereden çıktıkça etkisi kalkar; kart borcu limitin "
                           "%5'inin altına indirilmez. Bir bankanın onay vereceğini garanti etmez.")

        # --- Kendin dene
        with st.expander("🎚️ Kendin dene: borç ve ödeme değişirse risk nasıl değişir?"):
            l0 = float(girdi["limit_kullanim_orani"].iloc[0])
            o0 = float(girdi["odeme_orani"].iloc[0])
            ws1, ws2 = st.columns(2)
            yeni_l = ws1.slider("Limit kullanım oranı (%)", 0, 200, int(round(l0 * 100)), key=f"wl{hash(degerler)}") / 100
            yeni_o = ws2.slider("Ödeme oranı (%)", 0, 100, int(round(o0 * 100)), key=f"wo{hash(degerler)}") / 100
            yeni = girdi.assign(limit_kullanim_orani=yeni_l, odeme_orani=yeni_o)
            yeni_risk = float(model.predict_proba(yeni)[0, 1])
            if duzelt:
                yeni_risk = duzelt(yeni_risk)
            c1, c2 = st.columns(2)
            c1.metric("Yeni risk", f"%{yeni_risk * 100:.1f}", f"{(yeni_risk - risk) * 100:+.1f} puan", delta_color="inverse")
            c2.metric("Yeni karar", karar_ver(yeni_risk, ESIK_ONAY, ESIK_RED))

        with st.expander("Ne farklı olsaydı? (sabit senaryolar)"):
            st.dataframe(analiz.senaryolar(model, girdi), hide_index=True)

        with st.expander("🔬 Teknik detay: SHAP, LIME ve medyan referanslı etki"):
            st.caption("Pozitif değer: bu bilgi, tipik müşteriye göre riski artırıyor.")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown("**SHAP**")
                try:
                    st.bar_chart(shap_hesapla(degerler))
                except ImportError:
                    st.info("SHAP için: pip install shap")
            with g2:
                st.markdown("**LIME**")
                try:
                    st.bar_chart(lime_hesapla(degerler))
                except ImportError:
                    st.info("LIME için: pip install lime")
            with g3:
                st.markdown("**Medyan referanslı etki**")
                st.bar_chart(analiz.aciklama(model, girdi, X_test))
            st.markdown("**Modele giren özellikler**")
            st.dataframe(girdi, hide_index=True)

        rapor = (f"Risk: %{risk * 100:.1f}\nKarar: {karar}\n\n{aciklama_metni(etki, girdi).replace('**', '')}\n")
        st.download_button("Karar raporunu indir", rapor, "karar_raporu.txt", on_click="ignore")

# ------------------------------------------------------------------ Banka
with t2:
    s = st.session_state.get("s")
    if not s:
        st.info("Önce **Başvuru** sekmesinde bilgilerinizi girip *Riski Hesapla* düğmesine basın.")
    else:
        risk = s["risk"]
        karar = karar_ver(risk, ESIK_ONAY, ESIK_RED)
        st.subheader("Banka ön uygunluk ve maliyet karşılaştırması")
        st.info(
            "Bankaların gerçek onay kriterleri ve risk iştahı gizlidir. Bu tablo bir onay tahmini değildir. Model riski "
            "bankadan bağımsızdır; bankalar yalnızca yayımladıkları şartlar (yaş, belge, vade, taksit/gelir sınırı) ve "
            "referans faiz bakımından ayrışır. Ayrıca model kredi kartı temerrüdü verisiyle eğitildiği için ihtiyaç "
            "kredisi sonucu yalnızca bir ön değerlendirmedir."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk", f"%{risk * 100:.1f}")
        m2.metric("Karar önerisi", karar)
        m3.metric("İstenen kredi", f"{s['istenen_tutar']:,.0f} TL".replace(",", "."), f"{s['vade']} ay", delta_color="off")
        sonuclar = bank_matching.degerlendir(
            risk_olasiligi=risk,
            karar=karar,
            yas=int(s["yas"]),
            aylik_gelir=float(s["aylik_gelir"]),
            istenen_tutar=float(s["istenen_tutar"]),
            vade_ay=int(s["vade"]),
            mevcut_aylik_borc_odemesi=float(s["mevcut_borc"]),
            gelir_belgesi_var=s["gelir_belgesi"],
            findeks_notu=int(s["findeks"]) if s["findeks"] > 0 else None,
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

# ------------------------------------------------------------------ Toplu tahmin
with t3:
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

# ------------------------------------------------------------------ Model hakkında
with t4:
    st.subheader("Model nasıl çalışıyor?")
    st.write(
        "Model, kart limitinizin ne kadarını kullandığınız, ekstre borcunuzdan ne kadarını ödediğiniz ve ne kadar geciktiğiniz gibi "
        "**davranışlara** bakar. Tutarlar yerine oranlar kullanıldığı için para birimine bağımlı değildir. "
        f"Seçilen model: `{meta['model']}`.")
    tm = meta["test_metrikleri"]
    a, b, c, d, e = st.columns(5)
    a.metric("ROC-AUC", tm["roc_auc"])
    b.metric("PR-AUC", tm["pr_auc"])
    c.metric("KS", tm["ks"])
    d.metric("Gini", tm["gini"])
    e.metric("Brier", tm["brier"])
    st.caption("Metrikler 6.000 kişilik test kümesinde, eşik ve model seçiminden bağımsız olarak bir kez hesaplanmıştır.")

    st.subheader("Hangi bilgi genel olarak en çok etkili?")
    shap_png = os.path.join(KOK, "reports", "global_shap.png")
    cal_png = os.path.join(KOK, "reports", "kalibrasyon.png")
    if os.path.exists(shap_png):
        st.image(shap_png)
        st.caption("Gecikme geçmişi riskin en güçlü göstergesidir; limit kullanımı ve ödeme oranı daha küçük, yaş en küçük etkiye sahiptir.")
    else:
        st.info("Grafik yok. Üretmek için: `python src/model_gorselleri.py`")

    st.subheader("Olasılıklar ne kadar güvenilir? (kalibrasyon)")
    k1, k2 = st.columns([1, 1])
    with k1:
        if os.path.exists(cal_png):
            st.image(cal_png)
    with k2:
        st.write("Modelin verdiği olasılık gerçek temerrüt oranına yakınsa eğri köşegene yakın olur. "
                 "Eğri köşegenin hafif altında kaldığında model riski gerçeğinden biraz yüksek (temkinli) tahmin eder.")
        bolge = pd.DataFrame(meta["test_karar_bolgeleri"]).T
        bolge.index.name = "Karar bölgesi"
        bolge = bolge.rename(columns={"pay": "Müşteri payı", "temerrut_orani": "Gerçek temerrüt oranı"})
        st.dataframe(bolge.style.format("{:.1%}"))
        st.caption(f"Eşikler: Onayla < {ESIK_ONAY:.2f}, Reddet ≥ {ESIK_RED:.2f}. Eşik, eğitim verisinde 5 katlı çapraz doğrulamayla ve "
                   f"{meta['maliyetler']['yanlis_onay']}:{meta['maliyetler']['yanlis_ret']} maliyet varsayımıyla seçilmiştir.")

    st.warning("Sınırlılık: Veri 2005 Tayvan kredi kartı müşterilerine aittir. Türkiye'deki ihtiyaç kredisi için doğrulanmış bir risk tahmini değildir; "
               "ayrıntı için `docs/model_notlari.md`.")

# ------------------------------------------------------------------ Maliyet
with t5:
    oran = st.slider("Yanlış onay, yanlış redden kaç kat pahalı?", 1, 10, 5)
    y = df_test[analiz.HEDEF].to_numpy()
    maliyet = pd.Series({e / 100: oran * ((p_test < e / 100) & (y == 1)).sum()
                         + ((p_test >= e / 100) & (y == 0)).sum() for e in range(5, 81)})
    st.line_chart(maliyet)
    st.write(f"Test verisinde en düşük maliyetli eşik: **{maliyet.idxmin():.2f}**")
    st.caption("Keşif amaçlıdır; uygulamanın eşiği eğitim verisinde seçilmiştir.")

# ------------------------------------------------------------------ Adalet
with t6:
    esik = st.slider("Karar eşiği", 0.05, 0.80, float(ESIK_ONAY), 0.01)
    tablo_adalet, ozet = analiz.adalet(df_test, p_test, esik)
    st.info(ozet)
    st.dataframe(tablo_adalet, hide_index=True)
    st.caption("Modelin girdileri arasında yaş vardır; cinsiyet, eğitim ve medeni durum yoktur.")

# ------------------------------------------------------------------ Türkiye
with t7:
    tbb = pd.read_csv(os.path.join(KOK, "data", "external", "tbb_takip.csv"))
    st.subheader("Yasal takibe giren kişi sayısı (aylık)")
    st.line_chart(tbb.set_index("donem")[["kredi_karti_takip_kisi", "bireysel_kredi_takip_kisi"]])
    st.caption("TBB Risk Merkezi verileri, haber sitesi (alomaliye.com) aktarımıyla. Yalnızca bağlam içindir; "
               "model bu verilerle eğitilmemiştir ve tahmini değiştirmez.")

# ------------------------------------------------------------------ Veri kaynakları
with t8:
    st.subheader("Veri kaynakları ve otomatik doğrulama")
    st.markdown(
        "**Model eğitim verisi:** Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository, "
        "[doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Tayvan, 2005; lisans CC BY 4.0. "
        "Türkiye verisi değildir; Türkiye bağlamı oransal özellikler ve kamuya açık kaynaklarla kurulmuştur.")
    kontroller = tum_kontroller()
    simge = {"ok": "✅", "uyari": "⚠️", "hata": "❌"}
    st.dataframe(pd.DataFrame([{"Durum": simge[k.durum], "Kontrol": k.ad, "Ayrıntı": k.ayrinti} for k in kontroller]),
                 hide_index=True)
    st.caption("Kontroller uygulama her açıldığında çalışır. ⚠️ = kullanılabilir ama doğrulanması gereken kaynak "
               "(ikincil site, eski tarih vb.). Ayrıntı: docs/veri_kaynaklari.md")
