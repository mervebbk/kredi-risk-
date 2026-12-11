"""Streamlit uygulamasının hatasız açıldığını ve hesaplama sonucunu gösterdiğini doğrular."""
import os
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit kurulu değilse atla
    AppTest = None

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "app.py")


def _tum_metin(at) -> str:
    kutular = [*at.success, *at.warning, *at.error, *at.info]
    return " ".join([*(m.value for m in at.markdown), *(k.value for k in kutular)])


@unittest.skipIf(AppTest is None, "streamlit kurulu değil")
class UygulamaTest(unittest.TestCase):
    def test_acilis_ve_hesaplama(self):
        at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
        for profil in ("Ozel sektor calisani", "Yeni mezun"):
            at.selectbox[0].select(profil).run()
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
            metin = _tum_metin(at)
            self.assertIn("Karar önerisi", metin)
            self.assertTrue("Riskinizi en çok" in metin or "Hiçbir bilgi sizin riskinizi" in metin)

    def test_orta_riskli_profilde_onay_yolu_gosterilir(self):
        at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
        at.selectbox[0].select("Ozel sektor calisani").run()
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
        self.assertIn('class="yol"', _tum_metin(at))
        self.assertTrue(len(at.download_button) > 0)
        self.assertIn("Onay takvimi", " ".join(e.label for e in at.expander))

    def test_veri_kaynaklari_sekmesi(self):
        at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
        self.assertIn("doi:10.24432/C55S3H", _tum_metin(at))


if __name__ == "__main__":
    unittest.main()
