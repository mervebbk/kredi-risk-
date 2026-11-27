# -*- coding: utf-8 -*-
"""
Açıklama ve karar katmanı için otomatik testler (15 test).

Çalıştırma (proje ana klasöründen):
    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_gen import generate  # noqa: E402
from explain import (counterfactuals, decide, expected_loss, explanation_rows, narrative,  # noqa: E402
                     shapley_sampling, LGD_TEMINATLI, LGD_TEMINATSIZ)
from features import FEATURES, FEATURE_BY_NAME, FEATURE_NAMES, fmt_value, model_matrix, monthly_installment  # noqa: E402
from train import build_models  # noqa: E402

YUKSEK = dict(yas=29, aylik_gelir=28000, kredi_tutari=260000, vade_ay=36, calisma_yili=2,
              kredi_gecmisi_yil=3, mevcut_borc=70000, gecikme_sayisi=2, kart_kullanim_orani=80, teminat_var=0)
DUSUK = dict(yas=42, aylik_gelir=85000, kredi_tutari=150000, vade_ay=36, calisma_yili=14,
             kredi_gecmisi_yil=12, mevcut_borc=20000, gecikme_sayisi=0, kart_kullanim_orani=15, teminat_var=1)


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Testler hızlı olsun diye küçük bir veriyle sadece Lojistik Regresyon eğitilir.
        df = generate(n=2000, seed=1)
        cls.model = build_models()["lr"].fit(df[FEATURE_NAMES], df["temerrut"])
        cls.predict = staticmethod(lambda d: cls.model.predict_proba(d[FEATURE_NAMES])[:, 1])
        cls.background = df[FEATURE_NAMES].sample(100, random_state=0).reset_index(drop=True)

    # ---------------- Shapley ----------------
    def test_01_shapley_toplam_esitligi(self):
        """sum(phi) = tahmin - referans risk (Shapley'nin temel özelliği)."""
        phi, base, fx = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=200, seed=0)
        self.assertAlmostEqual(float(phi.sum()), fx - base, places=8)

    def test_02_shapley_tekrarlanabilir(self):
        """Aynı girdi ve tohum -> aynı açıklama."""
        a = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=100, seed=0)[0]
        b = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=100, seed=0)[0]
        np.testing.assert_allclose(a, b)

    def test_03_shapley_boyut(self):
        phi, base, fx = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=50, seed=0)
        self.assertEqual(len(phi), len(FEATURE_NAMES))
        self.assertTrue(0.0 <= base <= 1.0 and 0.0 <= fx <= 1.0)

    def test_04_gecikme_riski_artirir(self):
        """Yüksek riskli başvuruda 2 gecikme riski artırmalı (pozitif katkı)."""
        phi, _, _ = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=200, seed=0)
        self.assertGreater(phi[FEATURE_NAMES.index("gecikme_sayisi")], 0)

    def test_05_aciklama_satirlari_sirali(self):
        phi, _, _ = shapley_sampling(self.predict, YUKSEK, self.background, n_samples=50, seed=0)
        rows = explanation_rows(YUKSEK, phi)
        mutlak = [abs(r["phi_pp"]) for r in rows]
        self.assertEqual(mutlak, sorted(mutlak, reverse=True))
        self.assertAlmostEqual(sum(r["phi_pp"] for r in rows), float(phi.sum()) * 100, places=6)

    # ---------------- Karşı-olgusal ----------------
    def test_06_karsi_olgusal_sadece_degistirilebilir(self):
        """Yaş, gelir, gecikme gibi değiştirilemez özellikler asla önerilmez."""
        cf = counterfactuals(self.predict, YUKSEK, target=0.20)
        for o in cf["oneriler"]:
            for c in o["degisiklikler"]:
                self.assertTrue(FEATURE_BY_NAME[c["name"]]["actionable"], c["name"])

    def test_07_karsi_olgusal_hedefe_iner(self):
        cf = counterfactuals(self.predict, YUKSEK, target=0.20)
        for o in cf["oneriler"]:
            self.assertLess(o["yeni_risk"], 0.20)

    def test_08_karsi_olgusal_yon_ve_sinirlar(self):
        """Öneriler doğru yönde ve izin verilen aralıkta olmalı."""
        cf = counterfactuals(self.predict, YUKSEK, target=0.20)
        for o in cf["oneriler"]:
            for c in o["degisiklikler"]:
                f = FEATURE_BY_NAME[c["name"]]
                if f["direction"] == "down":
                    self.assertLess(c["to"], c["from"])
                else:
                    self.assertGreater(c["to"], c["from"])
                self.assertTrue(f["min"] <= c["to"] <= f["max"])
                if f.get("cf_floor_ratio"):
                    self.assertGreaterEqual(c["to"], c["from"] * f["cf_floor_ratio"] - f["step"])

    def test_09_zaten_hedefte(self):
        """Risk zaten hedefin altındaysa öneri üretilmez."""
        cf = counterfactuals(self.predict, DUSUK, target=0.99)
        self.assertTrue(cf["zaten_hedefte"])
        self.assertEqual(cf["oneriler"], [])

    # ---------------- Karar destek ----------------
    def test_10_karar_bantlari(self):
        self.assertEqual(decide(0.10, 0.20, 0.45)["band"], "dusuk")
        self.assertEqual(decide(0.30, 0.20, 0.45)["band"], "orta")
        self.assertEqual(decide(0.60, 0.20, 0.45)["band"], "yuksek")

    def test_11_karar_sinir_degerleri(self):
        """Eşiğe tam eşit risk bir üst banda düşer."""
        self.assertEqual(decide(0.20, 0.20, 0.45)["band"], "orta")
        self.assertEqual(decide(0.45, 0.20, 0.45)["band"], "yuksek")

    def test_12_beklenen_kayip(self):
        el = expected_loss(0.5, DUSUK)  # teminatlı
        self.assertEqual(el["lgd"], LGD_TEMINATLI)
        self.assertAlmostEqual(el["el"], 0.5 * LGD_TEMINATLI * DUSUK["kredi_tutari"])
        self.assertEqual(expected_loss(0.5, YUKSEK)["lgd"], LGD_TEMINATSIZ)

    def test_13_gerekce_metni(self):
        rows = [dict(label="Son 24 ayda gecikme", display="2 adet", phi_pp=12.0),
                dict(label="Mevcut toplam borç", display="20.000 TL", phi_pp=-3.0)]
        s = narrative(0.6, 0.25, rows, decide(0.6, 0.20, 0.45))
        self.assertIn("%60,0", s)
        self.assertIn("artıranlar", s)
        self.assertIn("azaltanlar", s)

    # ---------------- Özellikler ----------------
    def test_14_model_matrisi_ve_taksit(self):
        X = pd.DataFrame([YUKSEK, DUSUK])[FEATURE_NAMES]
        self.assertEqual(model_matrix(X).shape, (2, 12))
        # 12 ay, aylık %2,5 faiz: 100.000 TL -> yaklaşık 9.749 TL taksit
        self.assertAlmostEqual(float(monthly_installment(100000, 12)), 9748.71, places=1)

    def test_15_deger_bicimleme(self):
        self.assertEqual(fmt_value("aylik_gelir", 45000), "45.000 TL")
        self.assertEqual(fmt_value("kart_kullanim_orani", 35), "%35")
        self.assertEqual(fmt_value("teminat_var", 1), "Var")
        self.assertEqual(fmt_value("vade_ay", 36), "36 ay")


if __name__ == "__main__":
    unittest.main()
