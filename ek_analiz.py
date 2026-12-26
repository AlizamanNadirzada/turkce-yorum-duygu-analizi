"""Makaledeki ek betimsel tablolar. Notebook'tan SONRA çalıştırılır:
.venv/bin/python ek_analiz.py  ->  sonuclar/ek_*.csv"""
import sys
from collections import Counter

sys.path.insert(0, "kod")
import pandas as pd

import deney
import onisleme as o
import veri

df, _ = veri.hazirla()
gelistirme, test = df[df.kume != "test"], df[df.kume == "test"]

# 1) Olumsuz kökler ve değil/yok öncesi sözcükler: kaç olumsuz / olumlu yorumda geçiyor
kok, onceki = {0: Counter(), 1: Counter()}, {0: Counter(), 1: Counter()}
for b, e in zip(df.birim, df.etiket):
    kok[e].update({o.fiil_olumsuz(w) for w in b} - {None})
    onceki[e].update({f"{o.katla(b[i - 1])} {o.katla(w)}" for i, w in enumerate(b)
                      if i and o.sozcuksel_olumsuz(w)})
for ad, s in [("ek_olumsuz_kokler", kok), ("ek_degil_yok", onceki)]:
    t = pd.DataFrame({"olumsuz": s[0], "olumlu": s[1]}).fillna(0).astype(int)
    t["toplam"] = t.sum(axis=1)
    t.sort_values(["toplam", "olumsuz"], ascending=False).head(30).to_csv(
        f"sonuclar/{ad}.csv", index_label="bicim")

# 2) Test kümesinde sözlük dışı sözcük oranı (sözlük: eğitim + doğrulama)
norm = o.YazimNormallestirici().fit(gelistirme.birim)
sat = []
for ad, f in [("ham", list), ("normalize", norm.transform)]:
    sozluk = {w for b in f(gelistirme.birim) for w in b}
    w = [x for b in f(test.birim) for x in o.noktalamasiz(b)]
    sat.append((ad, len(w), sum(x not in sozluk for x in w) / len(w)))
pd.DataFrame(sat, columns=["metin", "test_sozcuk", "sozluk_disi_oran"]).to_csv(
    "sonuclar/ek_sozluk_disi.csv", index=False)

# 3) Uzunluğa göre yorum sayısı ve olumsuzluk oranı
df["olumsuzluk"] = df.birim.map(o.olumsuzluk_var)
df["uzunluk"] = pd.cut(df.birim.map(lambda b: len(o.noktalamasiz(b))),
                       [0, 5, 10, 20, 40, 999], labels=["1-5", "6-10", "11-20", "21-40", "41+"])
df.groupby(["uzunluk", "etiket"], observed=True).olumsuzluk.agg(["size", "mean"]).to_csv(
    "sonuclar/ek_uzunluk.csv")

# 4) Çapraz doğrulama katlarında farkın yönü
g = pd.read_csv("sonuclar/cd_kat_puanlari.csv").pivot(
    index=["tekrar", "kat"], columns="kosul", values="macro_f1")
pd.DataFrame([(k, int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()),
               int((d.groupby("tekrar").mean() > 0).sum()))
              for k in list(deney.ANA)[1:] for d in [g[k] - g["Temel"]]],
             columns=["kosul", "kat_artis", "kat_esit", "kat_azalis", "tekrar_artis"]
             ).to_csv("sonuclar/ek_kat_yonleri.csv", index=False)
