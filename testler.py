"""Birim testleri: .venv/bin/python -m unittest testler -v"""
import sys
import unittest

sys.path.insert(0, "kod")
import numpy as np
import pandas as pd

import deney
import veri
from onisleme import (YazimNormallestirici, bolutle, fiil_olumsuz, katla, kucult,
                      noktalamasiz, olumsuzluk_isaretle, olumsuzluk_sil)


class OnIsleme(unittest.TestCase):
    def test_turkce_kucuk_harf(self):
        self.assertEqual(kucult("ILIK İYİ"), "ılık iyi")
        self.assertEqual(katla("çğıöşü"), "cgiosu")

    def test_olumsuz_eylemler(self):
        for k in ["beğenmedim", "begenmedim", "çalışmıyor", "almayın", "olmaz",
                  "gelmemiş", "önermem", "kullanılmayacak"]:
            self.assertIsNotNone(fiil_olumsuz(k), k)

    def test_olumlu_ve_istisnalar(self):
        for k in ["beğendim", "tamam", "malzeme", "inanılmaz", "vazgeçilmez", "firmadan",
                  "yemek", "almak", "muhtemelen", "mükemmel", "düşünmeden"]:
            self.assertIsNone(fiil_olumsuz(k), k)

    def test_isaretleme(self):
        self.assertEqual(olumsuzluk_isaretle(bolutle("güzel değil")), ["güzel_NEG", "değil"])
        self.assertEqual(olumsuzluk_isaretle(bolutle("tavsiye etmiyorum")),
                         ["tavsiye_NEG", "etmiyorum", "et_NEG"])

    def test_isaret_noktalamayi_asmaz(self):
        self.assertEqual(noktalamasiz(olumsuzluk_isaretle(bolutle("güzel, değil"))),
                         ["güzel", "değil"])

    def test_silme(self):
        b = bolutle("hiç güzel değil almayın")
        self.assertEqual(olumsuzluk_sil(b), ["güzel", "almayın"])
        self.assertEqual(olumsuzluk_sil(b, True), ["güzel"])

    def test_normalizasyon(self):
        n = YazimNormallestirici().fit([["ürün", "çok", "kullanışlı", "yapıyor"]] * 9)
        self.assertEqual(n.transform([["urun", "çoook", "kulanışlı"]]),
                         [["ürün", "çok", "kullanışlı"]])
        # olumsuz biçim olumluya çevrilmemeli
        self.assertEqual(n.transform([["yapmıyor"]]), [["yapmıyor"]])


class Veri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.adim = veri.hazirla()

    def test_tekrar_yok(self):
        self.assertTrue(self.df.anahtar.is_unique)

    def test_gruplar_bolunmez(self):
        self.assertEqual(self.df.groupby("grup").kume.nunique().max(), 1)

    def test_kumeler_arasi_benzerlik(self):
        S, k = veri.benzerlik(self.df.anahtar), self.df.kume.to_numpy()
        self.assertLess(S[np.ix_(k == "test", k != "test")].max(), 0.85)

    def test_bolme_tekrarlanabilir(self):
        self.assertTrue((veri.bol(self.df) == self.df.kume).all())


class Istatistik(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(deney.holm([.01, .04, .03]), [.03, .06, .06])

    def test_mcnemar(self):
        a, b, p = deney.mcnemar([1] * 6, [1] * 6, [0] * 6)
        self.assertEqual((a, b), (6, 0))
        self.assertAlmostEqual(p, 2 / 64)

    def test_gurultu(self):
        r = np.random.default_rng(0)
        self.assertEqual(deney.gurultu(["güzel", "!"], 1, "aksan", r), ["guzel", "!"])
        self.assertEqual(deney.gurultu(["güzel"], 0, "harf", r), ["güzel"])


if __name__ == "__main__":
    unittest.main()
