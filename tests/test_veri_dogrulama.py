import os
import shutil
import sys
import tempfile
import unittest
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import veri_dogrulama as vd  # noqa: E402


def durumlar(kontroller):
    return {k.durum for k in kontroller}


class VeriDogrulamaTest(unittest.TestCase):
    def test_repodaki_veri_hata_icermez(self):
        hatalar = [k for k in vd.tum_kontroller(bugun=date(2026, 12, 12)) if k.durum == "hata"]
        self.assertEqual(hatalar, [], [f"{k.ad}: {k.ayrinti}" for k in hatalar])

    def test_eski_faiz_uyari_verir(self):
        sonuc = vd.banka_kontrol(bugun=date(2027, 6, 1))
        self.assertIn("uyari", durumlar([k for k in sonuc if "güncelliği" in k.ad]))

    def test_bozuk_findeks_bandi_hata_verir(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in os.listdir(vd.DIS):
                shutil.copy(os.path.join(vd.DIS, f), tmp)
            yol = os.path.join(tmp, "findeks_bantlari.csv")
            icerik = open(yol, encoding="utf-8").read().replace(",969,", ",900,", 1)
            open(yol, "w", encoding="utf-8").write(icerik)
            sonuc = vd.findeks_kontrol(tmp)
            self.assertIn("hata", durumlar(sonuc))

    def test_degismis_ham_veri_uyari_verir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yol = os.path.join(tmp, "UCI_Credit_Card.csv")
            shutil.copy(vd.HAM, yol)
            with open(yol, "a", encoding="utf-8") as f:
                f.write("30001,1000,1,1,1,30,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n")
            sonuc = vd.uci_kontrol(yol)
            self.assertIn("uyari", durumlar(sonuc))
            self.assertIn("hata", durumlar(sonuc))  # boyut artık 30001


if __name__ == "__main__":
    unittest.main()
