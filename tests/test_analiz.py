import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import analiz  # noqa: E402


class AdaletTest(unittest.TestCase):
    def test_herkes_onaylanirsa(self):
        df = analiz.test_verisi()
        tablo, ozet = analiz.adalet(df, np.full(len(df), 0.01), 0.21)
        self.assertTrue((tablo["onay_orani"] == 1).all())
        self.assertIn("0.0 puan", ozet)


if __name__ == "__main__":
    unittest.main()
