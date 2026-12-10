import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from decision_support import EGITIM_TEMERRUT_ORANI, karar_ver, taban_orani_duzelt  # noqa: E402
from features import kullanici_ozellikleri  # noqa: E402


class TemelTest(unittest.TestCase):
    def test_karar_sinirlari(self):
        self.assertEqual(karar_ver(0.20, 0.21, 0.5), "Onayla")
        self.assertEqual(karar_ver(0.21, 0.21, 0.5), "Manuel İnceleme")
        self.assertEqual(karar_ver(0.50, 0.21, 0.5), "Reddet")

    def test_oranlar(self):
        x = kullanici_ozellikleri(1000, 500, 900, 0, 0, 0, 30).iloc[0]
        self.assertEqual(x["limit_kullanim_orani"], 0.5)
        self.assertEqual(x["odeme_orani"], 1.0)

    def test_taban_orani_duzeltme(self):
        # ayni oran -> degisim yok
        self.assertAlmostEqual(taban_orani_duzelt(0.3), 0.3)
        # hedef oran dusukse olasilik azalir, yuksekse artar
        self.assertLess(taban_orani_duzelt(0.3, hedef_oran=0.10), 0.3)
        self.assertGreater(taban_orani_duzelt(0.3, hedef_oran=0.40), 0.3)
        # hedef = kaynak oran, p = kaynak oran ise p = hedef oran cikmali
        self.assertAlmostEqual(taban_orani_duzelt(EGITIM_TEMERRUT_ORANI, hedef_oran=0.10), 0.10)
        with self.assertRaises(ValueError):
            taban_orani_duzelt(0.3, hedef_oran=1.5)


if __name__ == "__main__":
    unittest.main()
