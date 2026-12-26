"""Veri yükleme, temizleme, yakın tekrar grupları ve sızıntısız bölme."""
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from onisleme import bolutle, katla, kucult

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "Turkish-Online-Customer-Reviews-Dataset-master" / "sample2000binary.csv"


def yukle(yol=VERI):
    with open(yol, encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f, delimiter=";"))
    df = pd.DataFrame(satirlar)
    return pd.DataFrame({"metin": df["Text"].str.strip(),
                         "etiket": (df["Label"] == "True").astype(int)})


def _anahtar(metin):
    """Tekrar karşılaştırması: harf boyu, noktalama, boşluk ve aksan farkı yok sayılır."""
    return " ".join(re.findall(r"\w+", katla(kucult(metin))))


def temizle(df):
    """Döndürür: (temiz veri, adım tablosu). Etiketi çelişen metinler tümüyle atılır."""
    adimlar = [("Ham veri", len(df))]
    df = df.assign(anahtar=df["metin"].map(_anahtar))
    df = df[df["anahtar"] != ""]
    adimlar.append(("Boş / yalnız simgeden oluşan kayıtların çıkarılması", len(df)))
    df = df[df.groupby("anahtar")["etiket"].transform("nunique") == 1]
    adimlar.append(("Aynı metne farklı etiket verilen kayıtların çıkarılması", len(df)))
    df = df.drop_duplicates("anahtar").reset_index(drop=True)
    adimlar.append(("Tekrar eden yorumların teke indirilmesi", len(df)))
    return df, pd.DataFrame(adimlar, columns=["Adım", "Kalan kayıt"])


def benzerlik(anahtarlar):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3)).fit_transform(anahtarlar)
    return (v @ v.T).toarray()


def yakin_gruplar(df, esik=0.85):
    """Karakter 3-gram kosinüsü >= esik olan yorumlar aynı gruba girer (bağlı bileşen)."""
    ebeveyn = list(range(len(df)))

    def bul(i):
        while ebeveyn[i] != i:
            i = ebeveyn[i]
        return i

    for i, j in np.argwhere(np.triu(benzerlik(df["anahtar"]), 1) >= esik):
        ebeveyn[bul(j)] = bul(i)
    return np.array([bul(i) for i in range(len(df))])


def bol(df, tohum=42):
    """~%70 eğitim, %15 doğrulama, %15 test; sınıf dengeli, gruplar bölünmez.
    20 eşit katmanın 3'ü test, 3'ü doğrulama, 14'ü eğitim olur."""
    kat = np.empty(len(df), int)
    k = StratifiedGroupKFold(20, shuffle=True, random_state=tohum)
    for no, (_, idx) in enumerate(k.split(df, df["etiket"], df["grup"])):
        kat[idx] = no
    return np.select([kat < 3, kat < 6], ["test", "dogrulama"], "egitim")


def hazirla():
    df, adimlar = temizle(yukle())
    df["grup"] = yakin_gruplar(df)
    df["kume"] = bol(df)
    df["birim"] = df["metin"].map(bolutle)
    return df, adimlar
