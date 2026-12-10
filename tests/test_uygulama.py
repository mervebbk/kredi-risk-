"""Streamlit uygulamasının hatasız açıldığını ve hesaplama sonucunu gösterdiğini doğrular."""
import os
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit kurulu değilse atla
    AppTest = None

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "app.py")


@unittest.skipIf(AppTest is None, "streamlit kurulu değil")
class UygulamaTest(unittest.TestCase):
    def test_acilis_ve_hesaplama(self):
        at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual(len(at.exception), 0)
        for profil in ("Ozel sektor calisani", "Yeni mezun"):
            at.selectbox[0].select(profil).run()
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0, profil)
            metin = " ".join(m.value for m in at.markdown)
            self.assertIn("Karar önerisi", metin)
            self.assertIn("en çok", metin)  # sade Türkçe açıklama üretildi

    def test_orta_riskli_profilde_onay_yolu_gosterilir(self):
        at = AppTest.from_file(APP, default_timeout=180).run()
        at.selectbox[0].select("Ozel sektor calisani").run()
        at.button[0].click().run()
        self.assertIn('class="yol"', " ".join(m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
