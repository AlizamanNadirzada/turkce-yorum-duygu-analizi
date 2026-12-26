"""Deney koşulları, model seçimi, çapraz doğrulama, istatistik ve gürültü testi."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from onisleme import (YazimNormallestirici, katla, noktalamasiz, olumsuzluk_isaretle,
                      olumsuzluk_sil)

TOHUM = 42
C_IZGARA = [0.1, 0.3, 1, 3, 10, 30]

# ad: (olumsuzluk işlemi, yazım normalizasyonu, temsil)
ANA = {
    "Temel": (None, False, "kelime1"),
    "K1 olumsuzluk": ("isaretle", False, "kelime1"),
    "K2 yazım": (None, True, "kelime1"),
    "K3 ikisi": ("isaretle", True, "kelime1"),
}
EK = {
    "A1 değil/yok silinmiş": ("sil", False, "kelime1"),
    "A2 tüm olumsuzluk silinmiş": ("sil_fiil", False, "kelime1"),
    "Kelime 1-2 gram": (None, False, "kelime2"),
    "Kelime 1-2 gram + ikisi": ("isaretle", True, "kelime2"),
    "Karakter 2-5 gram": (None, False, "karakter"),
    "Karakter 2-5 gram + ikisi": ("isaretle", True, "karakter"),
}
KOSULLAR = {**ANA, **EK}


class Hat:
    """Ön işleme + TF-IDF + lojistik regresyon. Öğrenen her parça fit içinde kurulur."""

    def __init__(self, kosul, C=1.0):
        self.olumsuz, self.yazim, self.temsil = KOSULLAR[kosul]
        self.C = C

    def _isle(self, birimler):
        if self.yazim:
            birimler = self.norm_.transform(birimler)
        islem = {None: lambda b: b, "isaretle": olumsuzluk_isaretle,
                 "sil": olumsuzluk_sil,
                 "sil_fiil": lambda b: olumsuzluk_sil(b, True)}[self.olumsuz]
        return [" ".join(noktalamasiz(islem(b))) for b in birimler]

    def hazirla(self, birimler):
        if self.yazim:
            self.norm_ = YazimNormallestirici().fit(birimler)
        return self._isle(birimler)

    def model(self, C):
        ortak = dict(lowercase=False, sublinear_tf=True)
        if self.temsil == "karakter":
            v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, **ortak)
        else:
            n = int(self.temsil[-1])
            v = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, n), **ortak)
        return make_pipeline(v, LogisticRegression(C=C, max_iter=2000))

    def fit(self, birimler, y):
        self.model_ = self.model(self.C).fit(self.hazirla(birimler), y)
        return self

    def predict(self, birimler):
        return self.model_.predict(self._isle(birimler))


def macro_f1(y, t):
    return f1_score(y, t, average="macro")


def c_sec(kosul, egitim, dogrulama):
    """C'yi doğrulama kümesinde seçer (eşitlikte küçük C)."""
    puan = {C: macro_f1(dogrulama.etiket, Hat(kosul, C).fit(egitim.birim, egitim.etiket)
                        .predict(dogrulama.birim)) for C in C_IZGARA}
    return max(puan, key=lambda C: (puan[C], -C)), puan


def _bir_tekrar(df, kosullar, k, ic_k, t):
    puan, tahmin = [], []
    y, grup = df.etiket.to_numpy(), df.grup.to_numpy()
    dis = StratifiedGroupKFold(k, shuffle=True, random_state=TOHUM + t)
    for kat, (e, s) in enumerate(dis.split(df, y, grup)):
        ic = list(StratifiedGroupKFold(ic_k, shuffle=True, random_state=TOHUM)
                  .split(e, y[e], grup[e]))
        for ad in kosullar:
            hat = Hat(ad)
            xe = np.array(hat.hazirla(df.birim.iloc[e]), dtype=object)
            xs = hat._isle(df.birim.iloc[s])
            ort = dict.fromkeys(C_IZGARA, 0.0)
            for a, b in ic:   # TF-IDF C'ye bağlı değildir; iç kat başına bir kez kurulur
                v = hat.model(1)[0]
                va, vb = v.fit_transform(xe[a]), v.transform(xe[b])
                for C in C_IZGARA:
                    lr = hat.model(C)[1].fit(va, y[e][a])
                    ort[C] += macro_f1(y[e][b], lr.predict(vb)) / len(ic)
            C = max(ort, key=lambda c: (ort[c], -c))
            p = hat.model(C).fit(xe, y[e]).predict(xs)
            puan.append((t, kat, ad, C, macro_f1(y[s], p), accuracy_score(y[s], p)))
            tahmin += [(t, ad, i, v) for i, v in zip(df.index[s], p)]
    return puan, tahmin


def capraz_dogrulama(df, kosullar=tuple(KOSULLAR), k=5, tekrar=10, ic_k=3, isci=8):
    """Tekrarlı, gruplu, iç içe ÇD (tekrarlar paralel). Her dış katta C iç katlarda
    seçilir. Döndürür: (kat puanları, kat dışı tahminler)."""
    r = Parallel(n_jobs=isci)(delayed(_bir_tekrar)(df, kosullar, k, ic_k, t)
                              for t in range(tekrar))
    return (pd.DataFrame([x for a, _ in r for x in a],
                         columns=["tekrar", "kat", "kosul", "C", "macro_f1", "accuracy"]),
            pd.DataFrame([x for _, b in r for x in b],
                         columns=["tekrar", "kosul", "kayit", "tahmin"]))


# --- İstatistik -----------------------------------------------------------------
def duzeltilmis_t(fark, k=5):
    """Nadeau–Bengio düzeltilmiş eşli t-testi (tekrarlı ÇD katları bağımsız değildir)."""
    fark = np.asarray(fark)
    n = len(fark)
    sh = np.sqrt((1 / n + 1 / (k - 1)) * fark.var(ddof=1))
    t = fark.mean() / sh if sh else 0.0
    yari = stats.t.ppf(.975, n - 1) * sh
    return fark.mean(), fark.mean() - yari, fark.mean() + yari, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float)
    sira, m, son = np.argsort(p), len(p), 0.0
    cikti = np.empty(m)
    for r, i in enumerate(sira):
        son = max(son, min(1, (m - r) * p[i]))
        cikti[i] = son
    return cikti


def mcnemar(y, a, b):
    """Kesin McNemar: (yalnız a doğru, yalnız b doğru, p)."""
    y, a, b = map(np.asarray, (y, a, b))
    n1, n2 = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    return n1, n2, stats.binomtest(n1, n1 + n2).pvalue if n1 + n2 else 1.0


def onyukleme(y, a, b=None, n=5000):
    """macro-F1 (b verilirse b-a farkı) için %95 önyükleme güven aralığı."""
    y, a = np.asarray(y), np.asarray(a)
    b = None if b is None else np.asarray(b)
    rng = np.random.default_rng(TOHUM)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(macro_f1(y[i], a[i]) if b is None
                 else macro_f1(y[i], b[i]) - macro_f1(y[i], a[i]))
    return np.percentile(d, [2.5, 97.5])


# --- Yapay yazım gürültüsü --------------------------------------------------------
def gurultu(birimler, oran, tur, rng):
    """tur='aksan': sözcüğü ASCII'ye indirger; tur='harf': rastgele bir harfi siler
    ya da komşusuyla yer değiştirir. Etiket ve eğitim verisi değişmez."""
    cikti = []
    for b in birimler:
        if b.isalpha() and rng.random() < oran:
            if tur == "aksan":
                b = katla(b)
            elif len(b) >= 4:
                i = rng.integers(1, len(b) - 1)
                b = (b[:i] + b[i + 1:] if rng.random() < .5
                     else b[:i] + b[i + 1] + b[i] + b[i + 2:])
        cikti.append(b)
    return cikti


# --- Tekrarların etkisi -------------------------------------------------------------
def tekrar_etkisi(ham, temiz, kosul="Temel", C=30, n=50):
    """Temizlenmemiş veride rastgele %80/%20 bölme ile temizlenmiş, gruplu bölmeyi
    karşılaştırır. Bölmeler tabakalıdır; her satır bir tohumdur."""
    from sklearn.model_selection import train_test_split
    sat = []
    yg = temiz.etiket.to_numpy()
    for s in range(n):
        e, t = train_test_split(ham, test_size=.2, stratify=ham.etiket, random_state=s)
        p = Hat(kosul, C).fit(e.birim, e.etiket).predict(t.birim)
        ortak = t.metin.isin(set(e.metin)).to_numpy()
        a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=s)
                    .split(temiz, yg, temiz.grup))
        q = Hat(kosul, C).fit(temiz.birim.iloc[a], yg[a]).predict(temiz.birim.iloc[b])
        sat.append((s, macro_f1(t.etiket, p), int(ortak.sum()), macro_f1(yg[b], q)))
    return pd.DataFrame(sat, columns=["tohum", "ham_f1", "testte_egitim_kopyasi", "temiz_f1"])
