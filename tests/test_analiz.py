import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import analiz  # noqa: E402


class AdaletTest(unittest.TestCase):
    def test_herkes_onaylanirsa(self):
        df = analiz.test_verisi()
        tablo, ozet = analiz.adalet(df, np.zeros(len(df)), 0.21)
        self.assertTrue((tablo["Onay oranı"] == 1).all())
        self.assertTrue((ozet["FPR farkı"] == 0).all())


if __name__ == "__main__":
    unittest.main()
