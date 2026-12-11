import os
import sys
import unittest

import joblib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from decision_support import MODEL_YOLU, meta_yukle  # noqa: E402
from takvim import ASGARI_KULLANIM, ilk_onay_ayi, onay_takvimi  # noqa: E402

MODEL = joblib.load(MODEL_YOLU)
META = meta_yukle()


def takvim(borc=95000, odeme=9000, gecikme=2, en_uzun=1, ek=3000, limit=120000, ay=12):
    return onay_takvimi(MODEL, limit, borc, odeme, gecikme, en_uzun, 32, ek,
                        META["esik_onay"], META["esik_red"], ay_sayisi=ay)


class TakvimTest(unittest.TestCase):
    def test_satir_sayisi_ve_ay_0(self):
        t = takvim(ay=6)
        self.assertEqual(list(t["ay"]), list(range(7)))
        self.assertEqual(t.loc[0, "borc_tl"], 95000)
        self.assertEqual(t.loc[0, "gecikme_sayisi"], 2)

    def test_gecikme_zamanla_eskir(self):
        t = takvim(gecikme=4, en_uzun=3)
        # g=4 gecikmeli ay: m gecikmesiz ay sonra min(4, 6 - m) kalır -> ay 2'de 4, ay 5'te 1, ay 6'da 0
        self.assertEqual(t.loc[2, "gecikme_sayisi"], 4)
        self.assertEqual(t.loc[5, "gecikme_sayisi"], 1)
        self.assertEqual(t.loc[6, "gecikme_sayisi"], 0)

    def test_gecikme_gecmisi_gecince_risk_duser(self):
        t = takvim(gecikme=4, en_uzun=3, borc=40000, odeme=3000, limit=60000)
        self.assertLess(t.loc[6, "risk"], t.loc[0, "risk"])

    def test_borc_asgari_kullanimin_altina_inmez(self):
        t = takvim(borc=12000, odeme=3000, gecikme=0, en_uzun=0, limit=30000, ek=3000)
        self.assertTrue((t["limit_kullanimi"] >= ASGARI_KULLANIM - 1e-9).all())

    def test_ilk_onay_ayi(self):
        t = takvim()
        ay = ilk_onay_ayi(t)
        self.assertIsNotNone(ay)
        self.assertEqual(t.loc[ay, "karar"], "Onayla")
        self.assertTrue((t.loc[:ay - 1, "karar"] != "Onayla").all())

    def test_hic_onay_yoksa_none(self):
        t = takvim(gecikme=6, en_uzun=8, ek=0, ay=2)
        self.assertIsNone(ilk_onay_ayi(t))



class BeklemeTest(unittest.TestCase):
    def test_bekleyince_ihtimal_iyilesir(self):
        import bank_matching
        ortak = dict(yas=32, aylik_gelir=45000, istenen_tutar=50000, vade_ay=24)
        bugun = bank_matching.degerlendir(0.26, "Manuel İnceleme", **ortak)
        sonra = bank_matching.degerlendir(0.12, "Onayla", **ortak)
        from takvim import bekleme_karsilastirmasi
        t = bekleme_karsilastirmasi(bugun, sonra)
        self.assertEqual(len(t), len(bugun))
        self.assertTrue(t["İyileşti"].any())
        self.assertTrue((t.loc[t["İyileşti"], "Bekledikten sonra"] == "Yüksek").all())


if __name__ == "__main__":
    unittest.main()
